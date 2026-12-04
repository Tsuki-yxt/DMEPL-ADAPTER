import random
import json
import hashlib
import os
import time

import numpy as np
import robomimic.utils.tensor_utils as TensorUtils
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import amp
from torch.utils.data import DataLoader, RandomSampler, Dataset
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
from torch.optim import AdamW
from sklearn.cluster import KMeans

from libero.lifelong.algos.base import Sequential
from libero.lifelong.datasets import TruncatedSequenceDataset
from libero.lifelong.metric import *
from libero.lifelong.models import *
from libero.lifelong.utils import *

from torch.utils.tensorboard import SummaryWriter

class CustomDDP(DDP):
    """
    The default DistributedDataParallel enforces access to class the module attributes via self.module. 
    This is impractical for our use case, as we need to access certain module access throughout. 
    We override the __getattr__ method to allow access to the module attributes directly.
    
    For example: 
    ```
        # default behaviour
        model = OnlineDecisionTransformerModel()
        model = DistributedDataParallel(model)
        model.module.some_attribute
        
        # custom behaviour using this class
        model = OnlineDecisionTransformerModel()
        model = CustomDDP(model)
        model.some_attribute
        
    ```        
    Shoudl not cause any inconsistencies: 
    https://discuss.pytorch.org/t/access-to-attributes-of-model-wrapped-in-ddp/130572
    
    """
    
    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.module, name)

def isolated_success(**kwargs):
    py, ns = random.getstate(), np.random.get_state()
    cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    try:
        control_seed(int(kwargs['cfg'].seed) + 90000 + int(kwargs['task_id']))
        return evaluate_one_task_success(**kwargs)
    finally:
        random.setstate(py)
        np.random.set_state(ns)
        torch.set_rng_state(cpu)
        torch.cuda.set_rng_state_all(gpu)

class SPAdapt(Sequential):
    def __init__(self, n_tasks, cfg, **policy_kwargs):
        super().__init__(n_tasks=n_tasks, cfg=cfg, **policy_kwargs)
        if self.cfg.use_ddp:
            raise NotImplementedError("First version supports single GPU only")

    def start_task(self, task):
        self.current_task = task
        self.scaler = amp.GradScaler(enabled=False)
        self.summary_writer = SummaryWriter(log_dir=self.experiment_dir+'/tblog/'+str(task))
    
    def end_task(self, dataset, task_id, benchmark, env=None):
        pass

    def observe(self, data):
        """
        How the algorithm learns on each data point.
        """
        data = self.map_tensor_to_device(data)
        self.optimizer.zero_grad()
        # torch.autograd.set_detect_anomaly(True)  # detect anomaly       
        with amp.autocast('cuda', enabled=False):
            bc_loss = self.policy.compute_loss(data)
        if not torch.isfinite(bc_loss):
            raise FloatingPointError('Nonfinite BC loss before backward')
        # with torch.autograd.detect_anomaly():
        self.scaler.scale(self.loss_scale * bc_loss).backward()
        if self.cfg.train.grad_clip is not None:
            self.scaler.unscale_(self.optimizer)
            grad_norm = nn.utils.clip_grad_norm_(
                self.policy.parameters(), self.cfg.train.grad_clip
            )
            # print(f'[info] Gradient norm: {grad_norm}')
            # for name, tensor in self.policy.named_parameters():
            #     if tensor.grad is not None:
            #         tensor_grad_norm = torch.norm(tensor.grad)
            #         print(f'[info] {name} grad norm: {tensor_grad_norm}')
        for name, parameter in self.policy.named_parameters():
            if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
                raise FloatingPointError('Nonfinite gradient: ' + name)
        self.scaler.step(self.optimizer)
        self.scaler.update()
        for name, parameter in self.policy.named_parameters():
            if parameter.requires_grad and not torch.isfinite(parameter).all():
                raise FloatingPointError('Nonfinite parameter after optimizer: ' + name)
        return bc_loss.item()
    
    def eval_observe(self, data):
        data = self.map_tensor_to_device(data)
        with torch.no_grad():
            with amp.autocast('cuda', enabled=False):
                bc_loss = self.policy.compute_loss(data)
        return bc_loss.item()
    
    def learn_one_task(self, dataset, task_id, benchmark, result_summary):

        if not getattr(self, '_sp_initialized', False):
            self.policy.init_adapters()
            if task_id:
                fork_path = self.cfg.lifelong.fork_checkpoint
                if not fork_path:
                    raise ValueError('start_task>0 requires fork_checkpoint')
                for _ in range(task_id):
                    self.policy.add_new_and_freeze_previous(1)
                checkpoint = torch.load(fork_path, map_location=self.cfg.device)
                self.policy.load_state_dict(checkpoint['state_dict'], strict=True)
                digest = hashlib.sha256()
                with open(fork_path, 'rb') as stream:
                    for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                        digest.update(block)
                print('[fork]', fork_path, 'sha256=', digest.hexdigest(), flush=True)
            self._sp_initialized = True
        control_seed(int(self.cfg.seed) + 1009 * task_id)
        self.start_task(task_id)

        # recover the corresponding manipulation task ids
        gsz = self.cfg.data.task_group_size
        manip_task_ids = list(range(task_id * gsz, (task_id + 1) * gsz))

        model_checkpoint_name = os.path.join(
            self.experiment_dir, f"task{task_id}_model.pth"
        )
        multiprocessing.set_start_method("fork", force=True)
        if self.cfg.use_ddp:
            torch.distributed.barrier()
            train_dataloader = DataLoader(
                    dataset,
                    batch_size=self.cfg.train.batch_size,
                    num_workers=self.cfg.train.num_workers,
                    shuffle=False,
                    sampler=DistributedSampler(dataset),
                    persistent_workers=(self.cfg.train.num_workers > 0),
            )
        else:
            train_dataloader = DataLoader(
                    dataset,
                    batch_size=self.cfg.train.batch_size,
                    num_workers=self.cfg.train.num_workers,
                    sampler=RandomSampler(dataset),
                    persistent_workers=(self.cfg.train.num_workers > 0),
                )

        if not self.cfg.use_ddp or int(os.environ["RANK"]) == 0:
            successes = []
            training_losses = []
            epochs = []
            peak_memories = []
            
            # for evaluate how fast the agent learns on current task, this corresponds
            # to the area under success rate curve on the new task.
            cumulated_counter = 0.0
            idx_at_best_succ = 0

            prev_success_rate = -1.0
            # best_state_dict = self.policy.state_dict()  # currently save the best model

        task = benchmark.get_task(task_id)
        task_emb = benchmark.get_task_emb(task_id)

        self.policy.add_new_and_freeze_previous(self.cfg.policy.ll_expert_per_task)
        
        if self.cfg.lifelong.branch == 'B':
            self.policy.moe_router.requires_grad_(False)
        self.optimizer = eval(self.cfg.train.optimizer.name)(
                    [p for p in self.policy.parameters() if p.requires_grad],
                    **self.cfg.train.optimizer.kwargs,
                )

        self.scheduler = None
        if self.cfg.train.scheduler is not None:
            raise ValueError('Set train.scheduler=null for constant LR baseline')

        # start training
        for epoch in range(0, self.cfg.train.n_epochs + 1):

            t0 = time.time()

            if self.cfg.use_ddp:
                train_dataloader.sampler.set_epoch(epoch)

            if epoch > 0:  # update
                self.policy.train()
                training_loss_avg = 0.0
                for (idx, data) in enumerate(train_dataloader):
                    loss = self.observe(data)
                    training_loss_avg += loss
                    if self.scheduler is not None:
                        self.scheduler.step()
            else:  # just evaluate the zero-shot performance on 0-th epoch
                self.policy.eval()
                training_loss_avg = 0.0
                for (idx, data) in enumerate(train_dataloader):
                    loss = self.eval_observe(data)
                    training_loss_avg += loss
            t1 = time.time()

            if torch.cuda.is_available():
                MB = 1024.0 * 1024.0
                peak_memory = (torch.cuda.max_memory_allocated() / MB) / 1000 
            else:
                peak_memory = 0

            if self.cfg.use_ddp:
                training_loss_avg = torch.as_tensor(training_loss_avg, device=torch.device("cuda:"+os.environ["RANK"]))
                peak_memory = torch.as_tensor(peak_memory, device=torch.device("cuda:"+os.environ["RANK"]))
                dataloader_len = torch.as_tensor(len(train_dataloader), device=torch.device("cuda:"+os.environ["RANK"]))
                
                training_loss_gather_list = [torch.zeros_like(training_loss_avg) for _ in range(dist.get_world_size())] if int(os.environ["RANK"]) == 0 else None
                peak_memory_gather_list = [torch.zeros_like(peak_memory) for _ in range(dist.get_world_size())] if int(os.environ["RANK"]) == 0 else None
                dataloader_len_gather_list = [torch.zeros_like(dataloader_len) for _ in range(dist.get_world_size())] if int(os.environ["RANK"]) == 0 else None

                dist.gather(training_loss_avg, training_loss_gather_list, dst=0)
                dist.gather(peak_memory, peak_memory_gather_list, dst=0)
                dist.gather(dataloader_len, dataloader_len_gather_list, dst=0)
                
                if int(os.environ["RANK"]) == 0:
                    training_loss = sum(training_loss_gather_list).item() / sum(dataloader_len_gather_list).item()
                    peak_memory = sum(peak_memory_gather_list).item()
                    print(
                        f'[info] # Batch: {sum(dataloader_len_gather_list).item()} | Epoch: {epoch:3d} | '
                        f'train loss: {training_loss:5.2f} | '
                        f'time: {(t1-t0)/60:4.2f} | Memory utilization: %.3f GB' % peak_memory
                    )
            else:
                training_loss_avg /= len(train_dataloader)
                print(
                    f'[info] # Batch: {len(train_dataloader)} | Epoch: {epoch:3d} | '
                    f'train loss: {training_loss_avg:5.2f} | '
                    f'time: {(t1-t0)/60:4.2f} | Memory utilization: %.3f GB' % peak_memory
                )
            
            if (not self.cfg.use_ddp) or (int(os.environ["RANK"]) == 0):
                self.summary_writer.add_scalar("bc/train_loss", training_loss_avg, epoch)
                self.summary_writer.add_scalar("bc/peak_memory", peak_memory, epoch)
                
            if epoch % self.cfg.eval.eval_every == 0 and (not self.cfg.use_ddp or int(os.environ["RANK"]) == 0) and (not self.cfg.debug_no_eval):  # evaluate BC loss
                # every eval_every epoch, we evaluate the agent on the current task,
                # then we pick the best performant agent on the current task as
                # if it stops learning after that specific epoch. So the stopping
                # criterion for learning a new task is achieving the peak performance
                # on the new task. Future work can explore how to decide this stopping
                # epoch by also considering the agent's performance on old tasks.
                
                t0 = time.time()

                task_str = f"k{task_id}_e{epoch//self.cfg.eval.eval_every}"
                sim_states = (
                    result_summary[task_str] if self.cfg.eval.save_sim_states else None
                )
                
                success_rate = isolated_success(
                    cfg=self.cfg,
                    algo=self,
                    task=task,
                    task_emb=task_emb,
                    task_id=task_id,
                    sim_states=sim_states,
                    task_str="",
                )
                
                epochs.append(epoch)
                peak_memories.append(peak_memory)
                training_losses.append(training_loss_avg)
                successes.append(success_rate)
                with open(os.path.join(self.experiment_dir, f'task{task_id}_raw_curve.json'), 'w') as f:
                    json.dump({'epochs': epochs, 'success': successes, 'training_loss': training_losses, 'branch': self.cfg.lifelong.branch}, f, indent=2)
                
                self.summary_writer.add_scalar("success_rate", success_rate, epoch)

                if prev_success_rate < success_rate:
                    torch_save_model(self.policy, model_checkpoint_name, cfg=self.cfg, learnable_only=False)
                    prev_success_rate = success_rate
                    idx_at_best_succ = len(training_losses) - 1

                    cumulated_counter += 1.0
                    ci = confidence_interval(success_rate, self.cfg.eval.n_eval)
                    tmp_successes = np.array(successes)
                    tmp_successes[idx_at_best_succ:] = successes[idx_at_best_succ]
                
                t1 = time.time()
                print(
                    f"[info] Epoch: {epoch:3d} | succ: {success_rate:4.2f} ± {ci:4.2f} | best succ: {prev_success_rate} "
                    + f"| succ. AoC {tmp_successes.sum()/cumulated_counter:4.2f} | time: {(t1-t0)/60:4.2f}",
                    flush=True,
                )

            if self.cfg.use_ddp:
                torch.distributed.barrier()
        
        # load the best performance agent on the current task
        if (not self.cfg.debug_no_eval):
            msg = self.policy.load_state_dict(torch_load_model(model_checkpoint_name)[0], strict=False)
            print(f'[info] {msg}')
        
        # end learning the current task, some algorithms need post-processing
        self.end_task(dataset, task_id, benchmark)

        torch_save_model(self.policy, model_checkpoint_name, cfg=self.cfg, learnable_only=False)
        
        if (not self.cfg.use_ddp or int(os.environ["RANK"]) == 0) and (not self.cfg.debug_no_eval):
            # return the metrics regarding forward transfer
            training_losses = np.array(training_losses)
            successes = np.array(successes)
            epochs = np.array(epochs)
            peak_memories = np.array(peak_memories)
            auc_checkpoint_name = os.path.join(
                self.experiment_dir, f"task{task_id}_auc.log"
            )
            torch.save(
                {   "epochs": epochs,
                    "success": successes,
                    "training_loss": training_losses,
                    "peak_memories": peak_memories,
                },
                auc_checkpoint_name,
            )

            # pretend that the agent stops learning once it reaches the peak performance
            training_losses[idx_at_best_succ:] = training_losses[idx_at_best_succ]
            successes[idx_at_best_succ:] = successes[idx_at_best_succ]
            return successes.sum() / cumulated_counter, training_losses.sum() / cumulated_counter
        else:
            return 0.0, 0.0
