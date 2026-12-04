"""Independent frozen base + shared/private LoRA; PyTorch 1.x/2.x compatible."""
import math
import torch
from torch import nn


class LowRank(nn.Module):
    def __init__(self, din, dout, rank, device, dtype):
        super().__init__()
        if rank < 1:
            raise ValueError('rank must be positive')
        self.down = nn.Linear(din, rank, bias=False).to(device=device, dtype=dtype)
        self.up = nn.Linear(rank, dout, bias=False).to(device=device, dtype=dtype)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)
        # alpha=rank: effective LoRA scale is 1, independent of rank.

    def forward(self, x):
        return self.up(self.down(x))


class SharedPrivateLinear(nn.Module):
    def __init__(self, base, shared_rank=8, private_rank=8,
                 use_shared=True, reuse_history=True, qv_only=False):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError('Expected plain nn.Linear, disable original LoRA first')
        self.base = base
        self.base.requires_grad_(False)
        self.in_features, self.out_features = base.in_features, base.out_features
        self.private_rank = private_rank
        self.reuse_history = reuse_history
        self.qv_only = qv_only
        if qv_only and base.out_features % 3:
            raise ValueError('QKV output must be divisible by 3')
        self.delta_out = base.out_features // 3 * 2 if qv_only else base.out_features
        self.shared = self._new(shared_rank) if use_shared else None
        self.private = nn.ModuleList()
        self.logits = nn.ParameterList()
        self.active_task = -1
        self.route_weights = None

    def _new(self, rank):
        return LowRank(self.in_features, self.delta_out, rank,
                       self.base.weight.device, self.base.weight.dtype)

    def add_task(self):
        for p in self.private.parameters():
            p.requires_grad_(False)
        for p in self.logits:
            p.requires_grad_(False)
        t = len(self.private)
        self.private.append(self._new(self.private_rank))
        z = self.base.weight.new_zeros(t + 1)
        if t:
            z[-1] = math.log(t)  # new=0.5; old=0.5/t
        self.logits.append(nn.Parameter(z, requires_grad=False))
        self.active_task = t
        if self.shared is not None:
            self.shared.requires_grad_(True)

    def weights(self):
        if self.active_task < 0:
            raise RuntimeError('Call add_task/select_task before forward')
        return self.logits[self.active_task].softmax(dim=0)

    def forward(self, x):
        y = self.base(x)
        if self.active_task < 0:
            return y
        if self.route_weights is None:
            raise RuntimeError('Policy must set dynamic mixture weights before forward')
        w = self.route_weights
        delta = sum(w[:, i].reshape(-1, *([1] * (x.ndim - 1))) * p(x)
                    for i, p in enumerate(self.private))
        if self.shared is not None:
            delta = delta + self.shared(x)
        if self.qv_only:
            q, v = delta.chunk(2, dim=-1)
            delta = torch.cat((q, torch.zeros_like(q), v), dim=-1)
        return y + delta


import robomimic.utils.tensor_utils as TensorUtils
import torch
import torch.nn as nn
import warnings
from typing import Any, Union, List
from pkg_resources import packaging
from PIL import Image
from torchvision.transforms import Compose, Resize, CenterCrop, ToTensor, Normalize
try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC

from einops import rearrange, repeat
from torch import amp

from libero.lifelong.models.modules.rgb_modules import *
from libero.lifelong.models.modules.language_modules import *
from libero.lifelong.models.modules.transformer_modules import *
from libero.lifelong.models.modules.adapter import *
from libero.lifelong.models.base_policy import BasePolicy
from libero.lifelong.models.bc_foundation_tail_policy import BCFoundationTailPolicy
from libero.lifelong.models.policy_head import *
from libero.lifelong.models.bc_transformer_policy import ExtraModalityTokens

import time


def reshape_transform(tensor, h, w):
    B, _, E = tensor.shape
    result = tensor[:, 1 : 1 + h * w, :].reshape(B, h, w, E)
    return result.permute(0, 3, 1, 2)

def _convert_image_to_rgb(image):
    return image.convert("RGB")

class BCFoundationSPAdaptPolicy(BCFoundationTailPolicy):
    """
    Input: (o_{t-H}, ... , o_t)
    Output: a_t or distribution of a_t
    """

    def __init__(self, cfg, shape_meta):
        super().__init__(cfg, shape_meta)
        policy_cfg = cfg.policy
        policy_cfg.use_lora = "None"
        self.policy_cfg = policy_cfg
        img_encoder_kwargs = policy_cfg.image_encoder.network_kwargs
        img_encoder_kwargs.lora_cfg = policy_cfg.image_encoder.adapter
        text_encoder_kwargs = policy_cfg.language_encoder.network_kwargs
        text_encoder_kwargs.lora_cfg = policy_cfg.language_encoder.adapter
        self.embed_size = policy_cfg.embed_size
        self.has_pretrained = policy_cfg.has_pretrained

        ### 1. encode image
        self.image_encoders = {}
        
        for name in shape_meta["all_shapes"].keys():
            if "rgb" in name or "depth" in name:
                self.image_encoders[name] = {
                    "input_shape": shape_meta["all_shapes"][name],
                }
        self.num_of_image = len(self.image_encoders.keys())

        self.image_encoder_spatial = eval(policy_cfg.image_encoder.network)(**img_encoder_kwargs)
        self.image_embed_dim = self.image_encoder_spatial.model.embed_dim
        
        ### 2. encode language
        self.language_encoder_spatial = eval(policy_cfg.language_encoder.network)(**text_encoder_kwargs)
        self.language_embed_dim = self.language_encoder_spatial.model.config.hidden_size
        self.frozen_language_emb = None

        ### 5. encode extra information (e.g. gripper, joint_state)
        self.extra_encoder = ExtraModalityTokens(
            use_joint=cfg.data.use_joint,
            use_gripper=cfg.data.use_gripper,
            use_ee=cfg.data.use_ee,
            extra_num_layers=policy_cfg.extra_num_layers,
            extra_hidden_size=policy_cfg.extra_hidden_size,
            extra_embedding_size=self.embed_size,
        )
        self.joint_states_dim = 7
        self.gripper_states_dim = 2
        self.ee_dim = 3
        
        ### 6. FiLM
        if self.embed_size == self.image_embed_dim:
            pass
        else:
            self.img_down_mlp = nn.Linear(self.image_embed_dim, self.embed_size)
        
        self.num_of_extra = self.extra_encoder.num_extra
        
        self.num_of_modality = self.num_of_image + self.num_of_extra
        self.fusion_module = nn.Sequential(nn.Linear(self.language_embed_dim, policy_cfg.film_hidden_size),
                                            nn.GELU('tanh'),
                                            nn.Linear(policy_cfg.film_hidden_size, self.embed_size * 2),
                                            )
        
        ### 7. define temporal transformer
        policy_cfg.temporal_position_encoding.network_kwargs.input_size = self.embed_size
        self.temporal_transformer_position_encoding_fn = eval(
            policy_cfg.temporal_position_encoding.network
        )(**policy_cfg.temporal_position_encoding.network_kwargs)

        self.temporal_transformer = TransformerDecoder(
            input_size=self.embed_size,
            num_layers=policy_cfg.transformer_num_layers,
            num_heads=policy_cfg.transformer_num_heads,
            head_output_size=policy_cfg.transformer_head_output_size,
            mlp_hidden_size=policy_cfg.transformer_mlp_hidden_size,
            dropout=policy_cfg.transformer_dropout,
            use_lora=policy_cfg.use_lora,
            fullft=policy_cfg.fullft,
            lora_cfg=policy_cfg.adapter,
        )

        policy_head_kwargs = policy_cfg.policy_head.network_kwargs
        policy_head_kwargs.input_size = self.embed_size
        policy_head_kwargs.output_size = shape_meta["ac_dim"]

        self.policy_head = eval(policy_cfg.policy_head.network)(
            **policy_cfg.policy_head.loss_kwargs,
            **policy_cfg.policy_head.network_kwargs
        )
        self.latent_queue = []
        self.max_seq_len = policy_cfg.transformer_max_seq_len

        ### 8. reshape transform for attention visualization
        self.reshape_transform = lambda x: reshape_transform(
            x, self.image_encoder_spatial[0].h, self.image_encoder_spatial[1].w
        )
        
    def spatial_encode(self, data, layer_feature_list=None):
        if self.use_s_lora_image:
            for i, layer in enumerate(self.image_encoder_spatial.model.blocks):
                if isinstance(layer.attn.qkv, MoELoRAqkv):
                    self.image_encoder_spatial.model.blocks[i].attn.qkv.set_use_lora(True)
        if self.use_s_lora_text:
            for i, layer in enumerate(self.language_encoder_spatial.model.encoder.layers):
                if isinstance(layer.self_attn.q_proj, MoELoRA):
                    self.language_encoder_spatial.model.encoder.layers[i].self_attn.q_proj.set_use_lora(True)
                if isinstance(layer.self_attn.q_proj, MoELoRA):
                    self.language_encoder_spatial.model.encoder.layers[i].self_attn.v_proj.set_use_lora(True)
        # 1. encode image
        img_encoded_list = {}
        for img_name in self.image_encoders.keys():
            img = data["obs"][img_name] # (B, T, C, H, W)
            B, T = img.shape[:2]
            if layer_feature_list is not None:
                img_encoded = TensorUtils.time_distributed(
                            layer_feature_list[img_name], 
                            self.image_encoder_spatial.second_forward_lora, 
                            layer_index=self.s_lora_image_layer_list[0])
            else:
                img_encoded = TensorUtils.time_distributed(
                            img, self.image_encoder_spatial.forward)
            if self.embed_size == self.image_embed_dim:
                pass
            else:
                img_encoded = self.img_down_mlp(img_encoded)
            img_encoded_list[img_name] = img_encoded
        # 2. encode task_emb
        text_tokenzied = data["task_emb"]
        text_encoded = self.language_encoder_spatial(text_tokenzied)  # (B, E_clip)
    
        # 3. encode extra
        extra = self.extra_encoder(data["obs"])  # (B, T, num_extra, E)
        output = extra

        for img_name in self.image_encoders.keys():
            output = torch.cat([output, img_encoded_list[img_name].unsqueeze(dim=-2)], dim=-2)  # (B, T, num_modality, E)

        # 4. film
        beta, gamma = torch.split(self.fusion_module(text_encoded).reshape(B, self.embed_size * 2), [self.embed_size, self.embed_size], -1)
        beta_all = beta.view(B, 1, 1, self.embed_size).expand(-1, T, self.num_of_modality, -1)
        gamma_all = gamma.view(B, 1, 1, self.embed_size).expand(-1, T, self.num_of_modality, -1)

        output = (1 + gamma_all) * output + beta_all

        return output # (B, T, num_modality, E)
    
    def temporal_encode(self, x):
        pos_emb = self.temporal_transformer_position_encoding_fn(x)
        x = x + pos_emb.unsqueeze(1)  # (B, T, num_modality, E)
        sh = x.shape
        self.temporal_transformer.compute_mask(x.shape)

        x = TensorUtils.join_dimensions(x, 1, 2)  # (B, T*num_modality, E)
        x = self.temporal_transformer(x)
        x = x.reshape(*sh)
        return x[:, :, 0]  # (B, T, E)


    def init_adapters(self):
        # Called by SPAdapt after main loads pretrained backbone.
        self.requires_grad_(False)
        rank = int(self.policy_cfg.adapter.rank)
        shared_rank = int(getattr(self.policy_cfg, 'shared_rank', rank))
        self.use_s_lora_image = False
        self.use_s_lora_text = False
        self.pool_size = 0
        self._sp_layers = []
        for layer in self.temporal_transformer.layers:
            layer[1].qkv = SharedPrivateLinear(layer[1].qkv, shared_rank, rank, qv_only=True)
            self._sp_layers.append(layer[1].qkv)
            for j in (0, 3):
                layer[3].net[j] = SharedPrivateLinear(layer[3].net[j], shared_rank, rank)
                self._sp_layers.append(layer[3].net[j])
        # No similarity, task ID or historical coefficient table.
        self.moe_router = None
        self.reset()

    def add_new_and_freeze_previous(self, add_expert_num):
        if int(add_expert_num) != 1:
            raise ValueError('Set policy.ll_expert_per_task=1')
        for layer in self._sp_layers:
            layer.add_task()
        old = self.moe_router
        ref = next(self.parameters())
        self.pool_size += 1
        gate = nn.Linear(self.embed_size, self.pool_size).to(device=ref.device, dtype=ref.dtype)
        nn.init.zeros_(gate.weight)
        nn.init.zeros_(gate.bias)
        if old is not None:
            with torch.no_grad():
                gate.weight[:-1].copy_(old.weight)
                gate.bias[:-1].copy_(old.bias)
        self.moe_router = gate

    def infer_lora(self, query_in, mode='train'):
        if self.moe_router is None:
            raise RuntimeError('Add the first task before inference')
        if not torch.isfinite(query_in).all():
            raise FloatingPointError('Nonfinite router input')
        weights = self.moe_router(query_in.detach().float()).softmax(-1)
        if not torch.isfinite(weights).all():
            raise FloatingPointError('Nonfinite routing weights')
        branch = str(self.cfg.lifelong.branch).upper()
        if branch == 'B':
            weights = torch.zeros_like(weights)
            weights[:, -1] = 1.0
        elif branch != 'C':
            raise ValueError('branch must be B or C')
        for layer in self._sp_layers:
            layer.route_weights = weights
        indices = torch.arange(self.pool_size, device=weights.device).expand(weights.shape[0], -1)
        return indices, weights

    def forward(self, data):
        x = self.spatial_encode(data)
        query = x.mean(dim=(1, 2))
        indices, weights = self.infer_lora(query)
        temporal = self.temporal_encode(x)
        if not torch.isfinite(temporal).all():
            raise FloatingPointError('Nonfinite temporal output before GMM')
        return self.policy_head(temporal), query, indices, weights

    def compute_loss(self, data, reduction='mean'):
        data = self.preprocess_input(data, train_mode=True, augmentation=self.training)
        distribution, _, _, _ = self.forward(data)
        return self.policy_head.loss_fn(distribution, data['actions'], reduction)

    @torch.no_grad()
    def get_action(self, data):
        self.eval()
        with amp.autocast('cuda', enabled=False):
            data = self.preprocess_input(data, train_mode=False)
            self.latent_queue.append(self.spatial_encode(data))
            self.latent_queue = self.latent_queue[-self.max_seq_len:]
            x = torch.cat(self.latent_queue, dim=1)
            self.infer_lora(x.mean(dim=(1, 2)))
            distribution = self.policy_head(self.temporal_encode(x)[:, -1])
        action = distribution.sample().cpu()
        return action.reshape(action.shape[0], -1).numpy()

    def reset(self):
        self.latent_queue = []
        self.context_queue = []
        self.infer_flag = 0

    def recall_moe_attention(self, *args, **kwargs):
        raise RuntimeError('Coefficient replay is disabled for this baseline')
