"""Independent Shared Probe policy, using LIBERO foundation components."""
import math
import torch
import torch.nn as nn
from torch.nn import functional as F
from torch import amp
import robomimic.utils.tensor_utils as TensorUtils
from libero.lifelong.models.modules.rgb_modules import *
from libero.lifelong.models.modules.language_modules import *
from libero.lifelong.models.modules.transformer_modules import *
from libero.lifelong.models.base_policy import BasePolicy
from libero.lifelong.models.policy_head import *
from libero.lifelong.models.bc_transformer_policy import ExtraModalityTokens

class ProbeLinear(nn.Module):
    def __init__(self, base, rank, dropout, qkv=False):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f'Expected nn.Linear, got {type(base)}')
        self.base = base
        self.base.requires_grad_(False)
        self.rank, self.qkv = rank, qkv
        self.dropout = nn.Dropout(dropout)
        self.A_pool = nn.ParameterList()
        self.B_pool = nn.ParameterList()
        self.task = 0
        self.mode = 'original'
        self.shared = None
        self.private = {}
        if qkv and base.out_features % 3:
            raise ValueError('QKV output dimension not divisible by 3')
    @property
    def weight(self): return self.base.weight
    @property
    def bias(self): return self.base.bias
    @property
    def in_features(self): return self.base.in_features
    @property
    def out_features(self): return self.base.out_features
    def add(self):
        self.A_pool.requires_grad_(False); self.B_pool.requires_grad_(False)
        # Q and V each receive rank r; K remains unchanged.
        n = 2 if self.qkv else 1
        a = self.base.weight.new_empty(n, self.rank, self.in_features)
        b = self.base.weight.new_zeros(n, self.out_features // (3 if self.qkv else 1), self.rank)
        for x in a: nn.init.kaiming_uniform_(x, a=math.sqrt(5))
        self.A_pool.append(nn.Parameter(a)); self.B_pool.append(nn.Parameter(b))
    def factors(self, i, branch):
        return self.B_pool[i][branch].detach().float(), self.A_pool[i][branch].detach().float()
    def delta(self, x, i):
        a,b = self.A_pool[i],self.B_pool[i]
        x = self.dropout(x)
        q = F.linear(F.linear(x,a[0]),b[0])
        if not self.qkv: return q
        v = F.linear(F.linear(x,a[1]),b[1])
        return torch.cat((q,torch.zeros_like(q),v),-1)
    def fitted(self,x, pairs):
        ys = [F.linear(F.linear(x,a.to(device=x.device,dtype=x.dtype)),b.to(device=x.device,dtype=x.dtype)) for b,a in pairs]
        return torch.cat((ys[0],torch.zeros_like(ys[0]),ys[1]),-1) if self.qkv else ys[0]
    def forward(self,x):
        y = self.base(x)
        if self.mode == 'base': return y
        if self.mode == 'original': return y+self.delta(x,self.task)
        s = self.fitted(x,self.shared)
        if self.mode == 'shared': return y+s
        if self.mode == 'private': return y+self.delta(x,self.task)-s
        if self.mode == 'exact': return y+s+(self.delta(x,self.task)-s)
        if self.mode == 'compressed': return y+s+self.fitted(x,self.private[self.task])
        raise ValueError(self.mode)

def modules(policy):
    return [(n,m) for n,m in policy.named_modules() if isinstance(m,ProbeLinear)]

class BCFoundationSharedProbePolicy(BasePolicy):
    def __init__(self, cfg, shape_meta):
        super().__init__(cfg, shape_meta)
        policy_cfg = cfg.policy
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

        self.pool_size = 0
        self._probe_embeddings = {}
        self._probe_force = None
        self._probe_initialized = False
        self._pretrained_loaded = False
        self.requires_grad_(False)

    def spatial_encode(self, data):
        # 1. encode image
        img_encoded_list = {}
        for img_name in self.image_encoders.keys():
            img = data["obs"][img_name] # (B, T, C, H, W)
            B, T = img.shape[:2]
            img_encoded = TensorUtils.time_distributed(img, self.image_encoder_spatial.forward)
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

    def load_state_dict(self, state_dict, strict=True, **kwargs):
        result = super().load_state_dict(state_dict, strict=strict, **kwargs)
        if not self._probe_initialized:
            # A frozen randomly initialized policy is not a valid pretrained baseline.
            missing = set(result.missing_keys) & set(dict(self.named_parameters()))
            if missing:
                print('[probe] missing pretrained parameters:', sorted(missing), flush=True)
                raise RuntimeError('Pretrained backbone has missing parameter keys')
            self._pretrained_loaded = True
        return result

    def init_probe(self):
        if getattr(self,'_probe_initialized',False): return
        if self.has_pretrained and not self._pretrained_loaded:
            raise RuntimeError('Load the pretrained backbone before adding LoRA')
        self.requires_grad_(False)
        c=self.policy_cfg; r=int(c.adapter.rank); d=float(c.lora_dropout)
        def wrap(obj,key,rank=r,qkv=False):
            old=obj[key] if isinstance(key,int) else getattr(obj,key)
            new=ProbeLinear(old,rank,d,qkv)
            if isinstance(key,int): obj[key]=new
            else: setattr(obj,key,new)
        enabled=set(c.lora_modules)
        if not enabled or enabled-{'vision','language','state','fusion','temporal','head'}:
            raise ValueError(f'Invalid policy.lora_modules: {enabled}')
        if 'state' in enabled:
            for enc in self.extra_encoder.encoders:
                for j,m in enumerate(enc):
                    if isinstance(m,nn.Linear): wrap(enc,j)
        if 'fusion' in enabled:
            for j,m in enumerate(self.fusion_module):
                if isinstance(m,nn.Linear): wrap(self.fusion_module,j)
        if 'head' in enabled:
            for j,m in enumerate(self.policy_head.share):
                if isinstance(m,nn.Linear): wrap(self.policy_head.share,j)
            for key in ('mean_layer','logstd_layer','logits_layer'): wrap(self.policy_head,key)
        self.use_t_lora='temporal' in enabled
        self.use_s_lora_image='vision' in enabled
        self.use_s_lora_text='language' in enabled
        if self.use_t_lora:
            ids=range(len(self.temporal_transformer.layers)) if c.t_lora_layer_list=='all' else c.t_lora_layer_list
            for i in ids: wrap(self.temporal_transformer.layers[i][1],'qkv',r,True)
        if self.use_s_lora_image:
            ids=range(len(self.image_encoder_spatial.model.blocks)) if c.s_lora_image_layer_list=='all' else c.s_lora_image_layer_list
            self.s_lora_image_layer_list=list(ids)
            for i in ids: wrap(self.image_encoder_spatial.model.blocks[i].attn,'qkv',r//2,True)
        if self.use_s_lora_text:
            ids=range(len(self.language_encoder_spatial.model.encoder.layers)) if c.s_lora_text_layer_list=='all' else c.s_lora_text_layer_list
            self.s_lora_text_layer_list=list(ids)
            for i in ids:
                a=self.language_encoder_spatial.model.encoder.layers[i].self_attn
                wrap(a,'q_proj',r//2); wrap(a,'v_proj',r//2)
        self.pool_size=0; self._probe_embeddings={}; self._probe_force=None
        if not modules(self): raise RuntimeError('No LoRA modules installed')
        self._probe_initialized=True
        self.reset()
        print('[probe] wrapped modules:',len(modules(self)),flush=True)

    def add_expert(self,n=1):
        if n!=1: raise ValueError('probe requires one expert per task')
        for _,m in modules(self): m.add()
        self.pool_size+=1

    @staticmethod
    def _embedding_parts(value):
        if isinstance(value, dict):
            return {k: torch.as_tensor(v).detach().cpu() for k,v in value.items()}
        return {'tensor': torch.as_tensor(value).detach().cpu()}

    def register_task_embedding(self, task, value):
        self._probe_embeddings[task] = self._embedding_parts(value)

    def _probe_select(self, data):
        if self._probe_force is not None:
            task = self._probe_force
        else:
            parts = self._embedding_parts(data['task_emb'])
            matches = []
            for i, emb in self._probe_embeddings.items():
                if parts.keys() != emb.keys(): continue
                ok = True
                for k, x in parts.items():
                    x = x.reshape(x.shape[0], -1)
                    e = emb[k].reshape(1, -1).to(x.dtype)
                    if x.shape[1] != e.shape[1] or not torch.allclose(x,e.expand_as(x),rtol=1e-5,atol=1e-6):
                        ok = False; break
                if ok: matches.append(i)
            if len(matches) != 1:
                raise RuntimeError(f'Expected one homogeneous task embedding, got {matches}')
            task = matches[0]
        for _, m in modules(self): m.task = task
        return task

    def forward(self,data):
        self._probe_select(data)
        x=self.spatial_encode(data)
        x=self.temporal_encode(x)
        return self.policy_head(x)

    def get_action(self,data):
        self.eval()
        with torch.no_grad(), amp.autocast('cuda',dtype=torch.float16):
            data=self.preprocess_input(data,train_mode=False)
            self._probe_select(data)
            x=self.spatial_encode(data)
            self.latent_queue.append(x)
            if len(self.latent_queue)>self.max_seq_len: self.latent_queue.pop(0)
            x=self.temporal_encode(torch.cat(self.latent_queue,dim=1))
            dist=self.policy_head(x[:,-1])
            action=dist.sample().detach().cpu()
        return action.view(action.shape[0],-1).numpy()

    def reset(self):
        self.latent_queue = []

    def compute_loss(self, data, reduction="mean"):
        data = self.preprocess_input(data, train_mode=True, augmentation=self.training)
        return self.policy_head.loss_fn(self.forward(data), data["actions"], reduction)

    def train(self, mode=True):
        # Keep frozen backbone dropout/batchnorm disabled; only LoRA dropout trains.
        super().train(False)
        self.training = mode
        self.img_aug.train(mode)
        for _, module in modules(self):
            module.dropout.train(mode)
        return self
