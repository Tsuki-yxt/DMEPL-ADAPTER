import collections
import time
import os
import multiprocessing
import copy
import numpy as np
import robomimic.utils.tensor_utils as TensorUtils
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda import amp
from torch.utils.data import DataLoader, RandomSampler, Dataset
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from sklearn.cluster import KMeans

from libero.lifelong.algos.base import Sequential
from libero.lifelong.datasets import TruncatedSequenceDataset
from libero.lifelong.utils import *
from libero.lifelong.metric import *
from libero.lifelong.models import *
from libero.lifelong.models.modules.adapter import *

from torch.utils.tensorboard import SummaryWriter

class ISCIL(Sequential):
    """
    ISCiL continual imitation learning method
    """

    def __init__(self, n_tasks, cfg, **policy_kwargs):
        super().__init__(n_tasks=n_tasks, cfg=cfg, **policy_kwargs)
        
    def frozen_only_observe(self, data):
        data = self.map_tensor_to_device(data)
        with torch.no_grad():
            with amp.autocast('cuda', dtype=torch.float16):
                data = self.policy.preprocess_input(data, train_mode=True, augmentation=False)
                state = self.policy.forward(data, frozen_only=True)
        return state
    
    def start_task(self, task):
        """
        What the algorithm does at the beginning of learning each lifelong task.
        """
        self.current_task = task

        # initialize the optimizer and scheduler
        self.optimizer = eval(self.cfg.train.optimizer.name)(
            self.policy.parameters(), **self.cfg.train.optimizer.kwargs
        )
        
        self.scaler = amp.GradScaler()
        self.summary_writer = SummaryWriter(log_dir=self.experiment_dir+'/tblog/'+str(task))
        self.policy.set_task_id(task)
        total_params = sum(p.numel() for p in self.policy.parameters())
        trainable_params = sum(p.numel() for p in self.policy.parameters() if p.requires_grad)
        print(f"[info][ISCIL] Total policy params: {total_params:,} | "
              f"Trainable policy params: {trainable_params:,} | "
              f"Trainable ratio: {100.0 * trainable_params / max(total_params, 1):.2f}%", flush=True)

    @staticmethod
    def _cuda_sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def learn_one_task(self, dataset, task_id, benchmark, result_summary):
        """ISCiL task training, with timing compatible with main.py and metric.py.

        In particular, epoch 0 is a no-update loss pass; epochs 1..N perform
        actual optimizer updates. Rollout details are measured by metric.py.
        """
        learning_start = time.perf_counter()
        rank0 = (not self.cfg.use_ddp or int(os.environ.get("RANK", "0")) == 0)
        timing_summary = {
            "task_id": int(task_id),
            "task_setup_time": 0.0,
            "dataloader_setup_time": 0.0,
            "scheduler_setup_time": 0.0,
            "feature_extraction_time": 0.0,
            "prototype_clustering_time": 0.0,
            "adapter_initialization_time": 0.0,
            "epoch0_loss_evaluation_time": 0.0,
            "epoch0_loss_compute_time": 0.0,
            "epoch0_data_loading_time": 0.0,
            "pure_training_time": 0.0,
            "training_data_loading_time": 0.0,
            "training_epochs_total_time": 0.0,
            "periodic_rollout_time": 0.0,
            "best_checkpoint_save_time": 0.0,
            "best_checkpoint_load_time": 0.0,
            "final_checkpoint_save_time": 0.0,
            "end_task_time": 0.0,
            "task_learning_total_time": 0.0,
            "epochs": [],
            "periodic_rollouts": [],
        }
        t = time.perf_counter()
        self.start_task(task_id)
        timing_summary["task_setup_time"] = time.perf_counter() - t

        model_checkpoint_name = os.path.join(self.experiment_dir, f"task{task_id}_model.pth")
        multiprocessing.set_start_method("fork", force=True)
        t = time.perf_counter()
        if self.cfg.use_ddp:
            torch.distributed.barrier()
            train_dataloader = DataLoader(
                dataset, batch_size=self.cfg.train.batch_size,
                num_workers=self.cfg.train.num_workers, shuffle=False,
                sampler=DistributedSampler(dataset),
                persistent_workers=self.cfg.train.num_workers > 0,
            )
        else:
            train_dataloader = DataLoader(
                dataset, batch_size=self.cfg.train.batch_size,
                num_workers=self.cfg.train.num_workers,
                sampler=RandomSampler(dataset),
                persistent_workers=self.cfg.train.num_workers > 0,
            )
        timing_summary["dataloader_setup_time"] = time.perf_counter() - t

        t = time.perf_counter()
        self.scheduler = None
        try:
            if self.cfg.train.scheduler is not None:
                self.cfg.train.scheduler.kwargs['epochs'] = self.cfg.train.n_epochs
                self.scheduler = eval(self.cfg.train.scheduler.name)(
                    self.optimizer, steps_per_epoch=len(train_dataloader),
                    **self.cfg.train.scheduler.kwargs,
                )
        except Exception as exc:
            print(f"[warning][ISCIL] scheduler initialization failed: {exc}", flush=True)
        timing_summary["scheduler_setup_time"] = time.perf_counter() - t

        if rank0:
            successes, losses, epochs, peak_memories = [], [], [], []
            prev_success_rate = -1.0
            idx_at_best_succ = 0

        task = benchmark.get_task(task_id)
        task_emb = benchmark.get_task_emb(task_id)
        self._cuda_sync()

        # initialize prototype
        feature_extraction_start = time.perf_counter()
        state_list = []
        idx_list = []
        for (idx, data) in enumerate(train_dataloader):
            state, idx = self.frozen_only_observe(data)
            state_list.append(state)
            idx_list.append(idx)
    
        self._cuda_sync()
        timing_summary["feature_extraction_time"] = time.perf_counter() - feature_extraction_start
        clustering_start = time.perf_counter()
        novel_contexts = torch.cat(state_list, dim=0).cpu().numpy()
        idx_cat = torch.cat(idx_list, dim=0).int().cpu().numpy().flatten()
        prototype_bases = KMeans(n_clusters=self.cfg.policy.base_per_proto, n_init=10).fit(novel_contexts).cluster_centers_
        self.policy.multifacet_prototype[task_id] = torch.from_numpy(prototype_bases)
        self._cuda_sync()
        timing_summary["prototype_clustering_time"] = time.perf_counter() - clustering_start
        adapter_start = time.perf_counter()

        # initialize the adapter for novel context (except for the first task)
        if task_id > 0:
            # initialize the adapter for the new task
            idx_appears_most = np.bincount(idx_cat).argmax()
            for i, layer in enumerate(self.policy.image_encoder_spatial.model.blocks):
                if isinstance(layer.attn.qkv, L2MLoRAqkv):
                    layer.attn.qkv.A_q_pool.data[task_id] = layer.attn.qkv.A_q_pool.data[idx_appears_most]
                    layer.attn.qkv.A_v_pool.data[task_id] = layer.attn.qkv.A_v_pool.data[idx_appears_most]
                    layer.attn.qkv.B_q_pool.data[task_id] = layer.attn.qkv.B_q_pool.data[idx_appears_most]
                    layer.attn.qkv.B_v_pool.data[task_id] = layer.attn.qkv.B_v_pool.data[idx_appears_most]
                    layer.attn.qkv.freeze_expert_in_pool(task_id-1)
            for i, layer in enumerate(self.policy.language_encoder_spatial.model.encoder.layers):
                if isinstance(layer.self_attn.q_proj, L2MLoRA):
                    layer.self_attn.q_proj.A_pool.data[task_id] = layer.self_attn.q_proj.A_pool.data[idx_appears_most]
                    layer.self_attn.q_proj.B_pool.data[task_id] = layer.self_attn.q_proj.B_pool.data[idx_appears_most]
                    layer.self_attn.q_proj.freeze_expert_in_pool(task_id-1)
                if isinstance(layer.self_attn.v_proj, L2MLoRA):
                    layer.self_attn.v_proj.A_pool.data[task_id] = layer.self_attn.v_proj.A_pool.data[idx_appears_most]
                    layer.self_attn.v_proj.B_pool.data[task_id] = layer.self_attn.v_proj.B_pool.data[idx_appears_most]
                    layer.self_attn.v_proj.freeze_expert_in_pool(task_id-1)
            for i, layer in enumerate(self.policy.temporal_transformer.layers):
                if isinstance(layer[1].qkv, L2MLoRAqkv):
                    layer[1].qkv.A_q_pool.data[task_id] = layer[1].qkv.A_q_pool.data[idx_appears_most]
                    layer[1].qkv.A_v_pool.data[task_id] = layer[1].qkv.A_v_pool.data[idx_appears_most]
                    layer[1].qkv.B_q_pool.data[task_id] = layer[1].qkv.B_q_pool.data[idx_appears_most]
                    layer[1].qkv.B_v_pool.data[task_id] = layer[1].qkv.B_v_pool.data[idx_appears_most]
                    layer[1].qkv.freeze_expert_in_pool(task_id-1)
            if not self.policy.lora_only:
                for i, encoder in enumerate(self.policy.extra_encoder.encoders):
                    for j, linear in enumerate(encoder):
                        if isinstance(linear, L2MLinear):
                            linear.W_pool.data[task_id] = linear.W_pool.data[idx_appears_most]
                            linear.B_pool.data[task_id] = linear.B_pool.data[idx_appears_most]
                            linear.freeze_expert_in_pool(task_id-1)
                for i, linear in enumerate(self.policy.fusion_module):
                    if isinstance(linear, L2MLinear):
                        linear.W_pool.data[task_id] = linear.W_pool.data[idx_appears_most]
                        linear.B_pool.data[task_id] = linear.B_pool.data[idx_appears_most]
                        linear.freeze_expert_in_pool(task_id-1)
                for i, linear in enumerate(self.policy.policy_head.share):
                    if isinstance(linear, L2MLinear):
                        linear.W_pool.data[task_id] = linear.W_pool.data[idx_appears_most]
                        linear.B_pool.data[task_id] = linear.B_pool.data[idx_appears_most]
                        linear.freeze_expert_in_pool(task_id-1)
                if isinstance(self.policy.policy_head.mean_layer, L2MLinear):
                    self.policy.policy_head.mean_layer.W_pool.data[task_id] = \
                        self.policy.policy_head.mean_layer.W_pool.data[idx_appears_most]
                    self.policy.policy_head.mean_layer.B_pool.data[task_id] = \
                        self.policy.policy_head.mean_layer.B_pool.data[idx_appears_most]
                    self.policy.policy_head.mean_layer.freeze_expert_in_pool(task_id-1)
                if isinstance(self.policy.policy_head.logstd_layer, L2MLinear):
                    self.policy.policy_head.logstd_layer.W_pool.data[task_id] = \
                        self.policy.policy_head.logstd_layer.W_pool.data[idx_appears_most]
                    self.policy.policy_head.logstd_layer.B_pool.data[task_id] = \
                        self.policy.policy_head.logstd_layer.B_pool.data[idx_appears_most]
                    self.policy.policy_head.logstd_layer.freeze_expert_in_pool(task_id-1)
                if isinstance(self.policy.policy_head.logits_layer, L2MLinear):
                    self.policy.policy_head.logits_layer.W_pool.data[task_id] = \
                        self.policy.policy_head.logits_layer.W_pool.data[idx_appears_most]
                    self.policy.policy_head.logits_layer.B_pool.data[task_id] = \
                        self.policy.policy_head.logits_layer.B_pool.data[idx_appears_most]
                    self.policy.policy_head.logits_layer.freeze_expert_in_pool(task_id-1)
        else:
            if not self.policy.lora_only:
                for i, encoder in enumerate(self.policy.extra_encoder.encoders):
                    for j, linear in enumerate(encoder):
                        if isinstance(linear, L2MLinear):
                            linear.W_pool.data[task_id] = linear.weight.T
                            linear.B_pool.data[task_id] = linear.bias
                            linear.freeze_expert_in_pool(task_id-1)
                for i, linear in enumerate(self.policy.fusion_module):
                    if isinstance(linear, L2MLinear):
                        linear.W_pool.data[task_id] = linear.weight.T
                        linear.B_pool.data[task_id] = linear.bias
                        linear.freeze_expert_in_pool(task_id-1)
                for i, linear in enumerate(self.policy.policy_head.share):
                    if isinstance(linear, L2MLinear):
                        linear.W_pool.data[task_id] = linear.weight.T
                        linear.B_pool.data[task_id] = linear.bias
                        linear.freeze_expert_in_pool(task_id-1)
                if isinstance(self.policy.policy_head.mean_layer, L2MLinear):
                    self.policy.policy_head.mean_layer.W_pool.data[task_id] = \
                        self.policy.policy_head.mean_layer.weight.T
                    self.policy.policy_head.mean_layer.B_pool.data[task_id] = \
                        self.policy.policy_head.mean_layer.bias
                    self.policy.policy_head.mean_layer.freeze_expert_in_pool(task_id-1)
                if isinstance(self.policy.policy_head.logstd_layer, L2MLinear):
                    self.policy.policy_head.logstd_layer.W_pool.data[task_id] = \
                        self.policy.policy_head.logstd_layer.weight.T
                    self.policy.policy_head.logstd_layer.B_pool.data[task_id] = \
                        self.policy.policy_head.logstd_layer.bias
                    self.policy.policy_head.logstd_layer.freeze_expert_in_pool(task_id-1)
                if isinstance(self.policy.policy_head.logits_layer, L2MLinear):
                    self.policy.policy_head.logits_layer.W_pool.data[task_id] = \
                        self.policy.policy_head.logits_layer.weight.T
                    self.policy.policy_head.logits_layer.B_pool.data[task_id] = \
                        self.policy.policy_head.logits_layer.bias
        
        self._cuda_sync()
        timing_summary["adapter_initialization_time"] = time.perf_counter() - adapter_start
        total_params = sum(p.numel() for p in self.policy.parameters())
        trainable_params = sum(p.numel() for p in self.policy.parameters() if p.requires_grad)
        optimizer_params = sum(p.numel() for g in self.optimizer.param_groups for p in g["params"])
        timing_summary["parameter_statistics"] = {
            "total_policy_params": int(total_params),
            "trainable_policy_params": int(trainable_params),
            "frozen_policy_params": int(total_params - trainable_params),
            "trainable_ratio": float(trainable_params / max(total_params, 1)),
            "optimizer_group_param_elements": int(optimizer_params),
        }
        print(f"[params][task {task_id}][ISCIL] total={total_params:,} | "
              f"trainable={trainable_params:,} | frozen={total_params-trainable_params:,} | "
              f"ratio={100*trainable_params/max(total_params, 1):.2f}% | "
              f"optimizer_group_elements={optimizer_params:,}", flush=True)
        print(f"[timing][task {task_id}][iscil_init] "
              f"feature_extraction={timing_summary['feature_extraction_time']:.3f}s | "
              f"prototype_clustering={timing_summary['prototype_clustering_time']:.3f}s | "
              f"adapter_initialization={timing_summary['adapter_initialization_time']:.3f}s", flush=True)

        for epoch in range(self.cfg.train.n_epochs + 1):
            epoch_start = time.perf_counter()
            epoch_data_loading = 0.0
            epoch_compute = 0.0
            training_loss = 0.0
            if self.cfg.use_ddp:
                train_dataloader.sampler.set_epoch(epoch)
            if epoch > 0:
                self.policy.train()
            batch_wait_start = time.perf_counter()
            for idx, data in enumerate(train_dataloader):
                batch_ready = time.perf_counter()
                epoch_data_loading += batch_ready - batch_wait_start
                self._cuda_sync()
                compute_start = time.perf_counter()
                if epoch > 0:
                    # base.py observe() expects caller to zero gradients.
                    # Without this, gradients accumulate across batches unintentionally.
                    self.optimizer.zero_grad(set_to_none=True)
                    loss = self.observe(data)
                    if self.scheduler is not None:
                        self.scheduler.step()
                else:
                    loss = self.eval_observe(data)
                self._cuda_sync()
                epoch_compute += time.perf_counter() - compute_start
                training_loss += loss
                batch_wait_start = time.perf_counter()

            epoch_total = time.perf_counter() - epoch_start
            if epoch == 0:
                timing_summary["epoch0_loss_evaluation_time"] = epoch_total
                timing_summary["epoch0_loss_compute_time"] = epoch_compute
                timing_summary["epoch0_data_loading_time"] = epoch_data_loading
            else:
                timing_summary["pure_training_time"] += epoch_compute
                timing_summary["training_data_loading_time"] += epoch_data_loading
                timing_summary["training_epochs_total_time"] += epoch_total

            peak_memory = (torch.cuda.max_memory_allocated() / (1024.0 ** 3)) if torch.cuda.is_available() else 0.0
            if self.cfg.use_ddp:
                device = torch.device('cuda', torch.cuda.current_device())
                local_stats = torch.tensor(
                    [float(training_loss), float(len(train_dataloader)), float(peak_memory)],
                    device=device, dtype=torch.float64,
                )
                dist.all_reduce(local_stats, op=dist.ReduceOp.SUM)
                if rank0:
                    training_loss = (local_stats[0] / local_stats[1]).item()
                    peak_memory = (local_stats[2] / dist.get_world_size()).item()
            else:
                training_loss /= max(len(train_dataloader), 1)

            if rank0:
                print(f"[info] # Batch: {len(train_dataloader)} | Epoch: {epoch:3d} | "
                      f"train loss: {training_loss:.5f} | time: {epoch_total/60:.2f} min | "
                      f"Memory utilization: {peak_memory:.3f} GB", flush=True)
                print(f"[timing][task {task_id}][epoch {epoch}][loss_pass] "
                      f"total={epoch_total:.3f}s | data_loading={epoch_data_loading:.3f}s | "
                      f"training={epoch_compute:.3f}s | "
                      f"mode={'zero_shot_loss' if epoch == 0 else 'train'}", flush=True)
                self.summary_writer.add_scalar('train_loss', training_loss, epoch)

            epoch_record = {
                'epoch': int(epoch),
                'mode': 'zero_shot_loss' if epoch == 0 else 'train',
                'epoch_total_time': float(epoch_total),
                'data_loading_time': float(epoch_data_loading),
                'training_time': float(epoch_compute),
                'rollout_time': 0.0,
                'checkpoint_save_time': 0.0,
            }
            if epoch % self.cfg.eval.eval_every == 0 and rank0 and not self.cfg.debug_no_eval:
                task_str = f"k{task_id}_e{epoch // self.cfg.eval.eval_every}"
                sim_states = result_summary[task_str] if self.cfg.eval.save_sim_states else None
                rollout_start = time.perf_counter()
                success_rate = evaluate_one_task_success(
                    cfg=self.cfg, algo=self, task=task, task_emb=task_emb,
                    task_id=task_id, sim_states=sim_states, task_str="",
                )
                rollout_time = time.perf_counter() - rollout_start
                timing_summary['periodic_rollout_time'] += rollout_time
                epoch_record['rollout_time'] = rollout_time
                timing_summary['periodic_rollouts'].append({
                    'epoch': int(epoch), 'rollout_total_time': float(rollout_time),
                    'success_rate': float(success_rate),
                    'detail': copy.deepcopy(getattr(self, '_last_rollout_timing', None)),
                })
                epochs.append(epoch)
                peak_memories.append(peak_memory)
                losses.append(training_loss)
                successes.append(success_rate)
                self.summary_writer.add_scalar('success_rate', success_rate, epoch)

                # Epoch 0 has not trained any parameters: do not select as the
                # final task checkpoint. Save the first trained epoch regardless
                # of whether its success rate exceeds the zero-shot score.
                checkpoint_time = 0.0
                if epoch > 0 and (prev_success_rate < 0 or success_rate >= prev_success_rate):
                    save_start = time.perf_counter()
                    torch_save_model(self.policy, model_checkpoint_name, cfg=self.cfg, learnable_only=True)
                    checkpoint_time = time.perf_counter() - save_start
                    timing_summary['best_checkpoint_save_time'] += checkpoint_time
                    epoch_record['checkpoint_save_time'] = checkpoint_time
                    if success_rate > prev_success_rate:
                        prev_success_rate = success_rate
                        idx_at_best_succ = len(successes) - 1

                # Forward-transfer/AUC uses the best-so-far curve across all
                # evaluation points, including epoch 0.
                ci = confidence_interval(success_rate, self.cfg.eval.n_eval)
                best_so_far = np.maximum.accumulate(np.asarray(successes, dtype=float))
                print(f"[info] Epoch: {epoch:3d} | succ: {success_rate:.2f} ± {ci:.2f} | "
                      f"best trained succ: {prev_success_rate:.2f} | "
                      f"succ. AoC {best_so_far.mean():.4f} | time: {rollout_time/60:.2f} min", flush=True)
                print(f"[timing][task {task_id}][epoch {epoch}][periodic_rollout] "
                      f"rollout={rollout_time:.3f}s | best_checkpoint_save={checkpoint_time:.3f}s", flush=True)
            timing_summary['epochs'].append(epoch_record)
            if self.cfg.use_ddp:
                torch.distributed.barrier()

        # Guarantee that a trained-task checkpoint exists in the normal setting.
        if rank0 and not os.path.exists(model_checkpoint_name):
            save_start = time.perf_counter()
            torch_save_model(self.policy, model_checkpoint_name, cfg=self.cfg, learnable_only=True)
            timing_summary['final_checkpoint_save_time'] += time.perf_counter() - save_start
            print(f"[warning][ISCIL] No best checkpoint selected; saved last model for task {task_id}", flush=True)
        if self.cfg.use_ddp:
            torch.distributed.barrier()
        if not self.cfg.debug_no_eval:
            load_start = time.perf_counter()
            self.policy.load_state_dict(torch_load_model(model_checkpoint_name)[0], strict=False)
            timing_summary['best_checkpoint_load_time'] = time.perf_counter() - load_start

        end_start = time.perf_counter()
        self.end_task(dataset, task_id, benchmark)
        timing_summary['end_task_time'] = time.perf_counter() - end_start
        timing_summary['task_learning_total_time'] = time.perf_counter() - learning_start

        if rank0:
            result_summary.setdefault('timing', {}).setdefault('tasks', {})[str(task_id)] = timing_summary
            torch.save(timing_summary, os.path.join(self.experiment_dir, f'task{task_id}_training_timing.pt'))
            print(f"[timing][task {task_id}][training_summary] "
                  f"feature_extraction={timing_summary['feature_extraction_time']:.3f}s | "
                  f"prototype_clustering={timing_summary['prototype_clustering_time']:.3f}s | "
                  f"adapter_initialization={timing_summary['adapter_initialization_time']:.3f}s | "
                  f"pure_training={timing_summary['pure_training_time']:.3f}s | "
                  f"training_data_loading={timing_summary['training_data_loading_time']:.3f}s | "
                  f"epoch0_loss_evaluation={timing_summary['epoch0_loss_evaluation_time']:.3f}s | "
                  f"periodic_rollout={timing_summary['periodic_rollout_time']:.3f}s | "
                  f"checkpoint_io={timing_summary['best_checkpoint_save_time'] + timing_summary['best_checkpoint_load_time'] + timing_summary['final_checkpoint_save_time']:.3f}s | "
                  f"task_learning_total={timing_summary['task_learning_total_time']:.3f}s", flush=True)

            if not self.cfg.debug_no_eval and successes:
                auc_checkpoint_name = os.path.join(self.experiment_dir, f'task{task_id}_auc.log')
                torch.save({
                    'epochs': np.asarray(epochs),
                    'success': np.asarray(successes),
                    'loss': np.asarray(losses),
                    'peak_memories': np.asarray(peak_memories),
                    'timing': timing_summary,
                }, auc_checkpoint_name)
                # Preserve a best-so-far area-under-curve definition. Unlike
                # original code, it remains defined if all scores are 0.
                raw_success = np.asarray(successes, dtype=float)
                raw_loss = np.asarray(losses, dtype=float)
                best_indices = np.maximum.accumulate(
                    np.asarray([int(np.argmax(raw_success[:k + 1]))
                                for k in range(len(raw_success))], dtype=int)
                )
                return (float(np.maximum.accumulate(raw_success).mean()),
                        float(raw_loss[best_indices].mean()))
        return 0.0, 0.0
