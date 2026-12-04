"""PackNet adapted to the instrumented DMPEL Sequential base implementation.

Only PackNet-specific behavior lives here.  Shared epoch timing, per-task
summaries and final rollout statistics remain in base.py/main.py/metric.py.
"""

import copy
import math
import multiprocessing
import os
import time

import torch
import torch.nn as nn
from torch import amp
from torch.utils.data import DataLoader, RandomSampler

from libero.lifelong.algos.base import Sequential
from libero.lifelong.metric import evaluate_one_task_success, confidence_interval
from libero.lifelong.utils import torch_load_model, torch_save_model
from libero.lifelong.utils import safe_device


class _PackNetEvaluationView:
    """Use a masked copy for evaluation while forwarding metrics to the real algo.

    metric.py replaces its local `algo` with get_eval_algo(task_id).  Without
    forwarding, _last_rollout_timing and final loss statistics are stored only
    on the temporary object and main.py cannot read them.
    """

    def __init__(self, owner, policy):
        object.__setattr__(self, "_owner", owner)
        object.__setattr__(self, "policy", policy)

    def __getattr__(self, name):
        return getattr(self._owner, name)

    def __setattr__(self, name, value):
        if name.startswith("_last_"):
            setattr(self._owner, name, value)
        else:
            object.__setattr__(self, name, value)

    def eval(self):
        self.policy.eval()
        return self

    def reset(self):
        self.policy.reset()

    def get_eval_algo(self, task_id):
        # evaluate_loss() may request more than one task on the same view.
        return self._owner.get_eval_algo(task_id)


class PackNet(Sequential):
    """Magnitude pruning with task-specific weight ownership masks."""

    def __init__(self, n_tasks, cfg, **policy_kwargs):
        super().__init__(n_tasks=n_tasks, cfg=cfg, **policy_kwargs)
        self.previous_masks = {}
        for idx, module in enumerate(self.policy.modules()):
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                self.previous_masks[idx] = torch.zeros_like(
                    module.weight, dtype=torch.uint8, device=module.weight.device
                )
        self.current_masks = self.previous_masks
        self._packnet_post_timing = {}

    @staticmethod
    def _sync():
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def _rank0(self):
        return not self.cfg.use_ddp or int(os.environ.get("RANK", "0")) == 0

    def pruning_mask(self, weights, previous_mask, layer_idx):
        """Remove the smallest-magnitude fraction of current task's weights."""
        mask = previous_mask.to(weights.device)
        owned = mask.eq(self.current_task + 1)
        magnitudes = weights.detach()[owned].abs()
        available = magnitudes.numel()
        fraction = float(self.cfg.lifelong.prune_perc)
        if not 0.0 <= fraction <= 1.0:
            raise ValueError(f"prune_perc must be in [0,1], got {fraction}")
        n_prune = min(available, max(0, round(fraction * available)))

        if n_prune > 0:
            # Sort only candidate weights; exact count even for ties.
            candidate_indices = torch.nonzero(owned.reshape(-1), as_tuple=False).flatten()
            chosen = magnitudes.topk(k=n_prune, largest=False).indices
            mask.view(-1)[candidate_indices[chosen]] = 0

        print(
            f"[PackNet][prune] layer={layer_idx} removed={n_prune}/{available} "
            f"({100 * n_prune / available if available else 0.0:.2f}%) "
            f"total={weights.numel()}", flush=True,
        )
        return mask

    def prune(self):
        self._sync()
        started = time.perf_counter()
        self.current_masks = {}
        removed, candidates = 0, 0
        for idx, module in enumerate(self.policy.modules()):
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                previous = self.previous_masks[idx]
                owned_before = int(previous.eq(self.current_task + 1).sum().item())
                candidates += owned_before
                mask = self.pruning_mask(module.weight, previous, idx)
                owned_after = int(mask.eq(self.current_task + 1).sum().item())
                removed += owned_before - owned_after
                self.current_masks[idx] = mask
                with torch.no_grad():
                    module.weight.masked_fill_(mask.eq(0), 0.0)
        self.previous_masks = self.current_masks
        self._sync()
        elapsed = time.perf_counter() - started
        print(f"[timing][packnet][task {self.current_task}][prune] "
              f"time={elapsed:.3f}s | removed={removed}/{candidates}", flush=True)
        return elapsed

    def make_grads_zero(self):
        """Freeze weights owned by previous tasks and all normalization params."""
        for idx, module in enumerate(self.policy.modules()):
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                grad = module.weight.grad
                if grad is not None:
                    mask = self.current_masks[idx].to(grad.device)
                    grad.masked_fill_(mask.ne(self.current_task + 1), 0.0)
                if module.bias is not None and module.bias.grad is not None:
                    module.bias.grad.zero_()
            elif isinstance(module, (nn.modules.batchnorm._BatchNorm, nn.LayerNorm)):
                if getattr(module, "weight", None) is not None and module.weight.grad is not None:
                    module.weight.grad.zero_()
                if getattr(module, "bias", None) is not None and module.bias.grad is not None:
                    module.bias.grad.zero_()

    def start_task(self, task):
        super().start_task(task)
        for idx, module in enumerate(self.policy.modules()):
            if isinstance(module, (nn.Conv2d, nn.Linear)):
                mask = self.previous_masks[idx]
                # Mask may still be on CPU during construction; align with model.
                mask = mask.to(module.weight.device)
                mask[mask.eq(0)] = self.current_task + 1
                self.previous_masks[idx] = mask
            elif isinstance(module, (nn.modules.batchnorm._BatchNorm, nn.LayerNorm)):
                module.eval()
        self.current_masks = self.previous_masks
        total = sum(m.numel() for m in self.previous_masks.values())
        owned = sum(int(m.eq(self.current_task + 1).sum().item()) for m in self.previous_masks.values())
        print(f"[PackNet][task {task}] trainable_mask_weights={owned}/{total}", flush=True)

    def observe(self, data, accumulation_divisor=1, do_optimizer_step=True):
        """Compatible with base.py's micro-batch / accumulation calling API.

        base.learn_one_task() handles zero_grad and scheduler steps.  This
        routine keeps gradients across micro-batches until a real optimizer
        step, then applies task ownership masks after AMP unscaling.
        """
        if int(accumulation_divisor) < 1:
            raise ValueError("accumulation_divisor must be >= 1")
        for module in self.policy.modules():
            if isinstance(module, (nn.modules.batchnorm._BatchNorm, nn.LayerNorm)):
                module.eval()
        data = self.map_tensor_to_device(data)
        with amp.autocast('cuda', dtype=torch.float16):
            loss = self.policy.compute_loss(data)
        self.scaler.scale(self.loss_scale * loss / accumulation_divisor).backward()
        if do_optimizer_step:
            # AMP gradients must be unscaled before gradient clipping.
            self.scaler.unscale_(self.optimizer)
            self.make_grads_zero()
            if self.cfg.train.grad_clip is not None:
                nn.utils.clip_grad_norm_(self.policy.parameters(), self.cfg.train.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        return loss.item()

    def end_task(self, dataset, task_id, benchmark):
        """Prune and fine-tune, adding PackNet-only timing to base's summary."""
        self._sync()
        overall_start = time.perf_counter()
        post = {
            "pruning_time": 0.0,
            "post_prune_setup_time": 0.0,
            "post_prune_epoch0_time": 0.0,
            "post_prune_training_time": 0.0,
            "post_prune_data_loading_time": 0.0,
            "post_prune_rollout_time": 0.0,
            "post_prune_checkpoint_io_time": 0.0,
            "post_prune_total_time": 0.0,
            "post_prune_epochs": [],
        }
        post["pruning_time"] = self.prune()
        checkpoint_path = os.path.join(self.experiment_dir, f"task{task_id}_model.pth")

        # Preserve full weights and masks, including frozen/pretrained params.
        def save_packnet_checkpoint():
            self._sync()
            started = time.perf_counter()
            torch_save_model(self.policy, checkpoint_path, cfg=self.cfg,
                             previous_masks=self.previous_masks)
            self._sync()
            post["post_prune_checkpoint_io_time"] += time.perf_counter() - started

        # Save the immediately pruned model, including when fine-tuning is off.
        save_packnet_checkpoint()
        extra_epochs = int(self.cfg.lifelong.post_prune_epochs)
        if extra_epochs > 0:
            self._sync()
            setup_start = time.perf_counter()
            print(f"[PackNet] post-prune fine-tuning epochs={extra_epochs}", flush=True)
            self.optimizer = eval(self.cfg.train.optimizer.name)(
                self.policy.parameters(), **self.cfg.train.optimizer.kwargs
            )
            multiprocessing.set_start_method("fork", force=True)
            dataloader = DataLoader(
                dataset, batch_size=self.cfg.train.batch_size,
                num_workers=self.cfg.train.num_workers,
                sampler=RandomSampler(dataset),
                persistent_workers=(self.cfg.train.num_workers > 0),
            )
            steps = int(getattr(self.cfg.train, "gradient_accumulation_steps", 1))
            if steps < 1:
                raise ValueError("gradient_accumulation_steps must be >= 1")
            batches = len(dataloader)
            self.scheduler = None
            if self.cfg.train.scheduler is not None:
                # Match the actual number of optimizer updates per epoch.
                self.scheduler = eval(self.cfg.train.scheduler.name)(
                    self.optimizer,
                    steps_per_epoch=math.ceil(batches / steps),
                    **self.cfg.train.scheduler.kwargs,
                )
            self._sync()
            post["post_prune_setup_time"] = time.perf_counter() - setup_start
            best_success = -1.0
            eval_period = int(self.cfg.lifelong.post_eval_every)
            if eval_period < 1:
                raise ValueError("post_eval_every must be >= 1")
            task = benchmark.get_task(task_id)
            task_emb = benchmark.get_task_emb(task_id)
            self.optimizer.zero_grad(set_to_none=True)

            for epoch in range(extra_epochs + 1):
                self._sync()
                epoch_start = time.perf_counter()
                wait_time, compute_time = 0.0, 0.0
                data_loading_start = time.perf_counter()
                if epoch > 0:
                    self.policy.train()
                else:
                    self.policy.eval()
                loss_total = 0.0
                for idx, data in enumerate(dataloader):
                    ready = time.perf_counter()
                    wait_time += ready - data_loading_start
                    self._sync()
                    compute_start = time.perf_counter()
                    if epoch == 0:
                        loss = self.eval_observe(data)
                    else:
                        group_start = (idx // steps) * steps
                        divisor = min(steps, batches - group_start)
                        is_update = (idx + 1) % steps == 0 or idx + 1 == batches
                        loss = self.observe(data, accumulation_divisor=divisor,
                                            do_optimizer_step=is_update)
                        if is_update:
                            if self.scheduler is not None:
                                self.scheduler.step()
                            self.optimizer.zero_grad(set_to_none=True)
                    self._sync()
                    compute_time += time.perf_counter() - compute_start
                    loss_total += loss
                    data_loading_start = time.perf_counter()
                self._sync()
                epoch_elapsed = time.perf_counter() - epoch_start
                if epoch == 0:
                    post["post_prune_epoch0_time"] += epoch_elapsed
                else:
                    post["post_prune_training_time"] += compute_time
                    post["post_prune_data_loading_time"] += wait_time
                record = {
                    "epoch": epoch, "loss": loss_total / max(batches, 1),
                    "epoch_time": epoch_elapsed, "data_loading_time": wait_time,
                    "model_compute_time": compute_time, "rollout_time": 0.0,
                }
                print(f"[timing][packnet][task {task_id}][post_epoch {epoch}] "
                      f"total={epoch_elapsed:.3f}s | data_loading={wait_time:.3f}s | "
                      f"model_compute={compute_time:.3f}s | loss={record['loss']:.5f}", flush=True)

                if epoch % eval_period == 0 and self._rank0() and not self.cfg.debug_no_eval:
                    self._sync()
                    rollout_start = time.perf_counter()
                    # Mask the temporary evaluation copy with the correct task mask.
                    success = evaluate_one_task_success(
                        cfg=self.cfg, algo=self, task=task, task_emb=task_emb,
                        task_id=task_id, sim_states=None, task_str="",
                    )
                    rollout_elapsed = time.perf_counter() - rollout_start
                    post["post_prune_rollout_time"] += rollout_elapsed
                    record["rollout_time"] = rollout_elapsed
                    if success > best_success:
                        best_success = success
                        save_packnet_checkpoint()
                    ci = confidence_interval(success, self.cfg.eval.n_eval)
                    print(f"[PackNet][task {task_id}][post_epoch {epoch}] "
                          f"success={success:.4f} ± {ci:.4f} | "
                          f"best={best_success:.4f} | rollout={rollout_elapsed:.3f}s", flush=True)
                post["post_prune_epochs"].append(record)

            # When periodic evaluation is disabled, use the last trained model.
            if self.cfg.debug_no_eval:
                save_packnet_checkpoint()
            else:
                self._sync()
                started = time.perf_counter()
                self.policy.load_state_dict(torch_load_model(checkpoint_path)[0], strict=False)
                self._sync()
                post["post_prune_checkpoint_io_time"] += time.perf_counter() - started

        self._sync()
        post["post_prune_total_time"] = time.perf_counter() - overall_start
        self._packnet_post_timing = post
        print(f"[timing][packnet][task {task_id}][post_summary] "
              f"prune={post['pruning_time']:.3f}s | "
              f"post_train={post['post_prune_training_time']:.3f}s | "
              f"post_rollout={post['post_prune_rollout_time']:.3f}s | "
              f"post_checkpoint_io={post['post_prune_checkpoint_io_time']:.3f}s | "
              f"total={post['post_prune_total_time']:.3f}s", flush=True)

        # base.py writes this task's timing dict AFTER end_task returns.  Its
        # end_task_time includes the full pruning + post-finetune duration.
        # Add separate PackNet-specific fields without double-counting.
        self._packnet_end_task_breakdown = post

    def learn_one_task(self, dataset, task_id, benchmark, result_summary):
        """Delegate main training to instrumented base, then add PackNet stats."""
        result = super().learn_one_task(dataset, task_id, benchmark, result_summary)
        if self._rank0():
            timing = result_summary.get("timing", {}).get("tasks", {}).get(str(task_id))
            if timing is not None:
                timing["packnet"] = copy.deepcopy(self._packnet_end_task_breakdown)
                torch.save(timing, os.path.join(
                    self.experiment_dir, f"task{task_id}_training_timing.pt"))
        return result

    def get_eval_algo(self, task_id):
        """
        Build a task-masked evaluation model without deepcopy.

        This avoids deepcopy failures caused by non-leaf tensors
        cached inside the policy.
        """
        # 创建评估模型前的显存
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            mem_before = torch.cuda.memory_allocated() / 1024**3
            print(
                f"[PackNet] GPU allocated before eval model: "
                f"{mem_before:.3f} GiB",
                flush=True,
            )
        eval_algo = type(self)(self.n_tasks, self.cfg)

        eval_algo = eval_algo.to(self.cfg.device)
        # Copy trained weights without copying the policy object.
        eval_algo.policy.load_state_dict(
            self.policy.state_dict(),
            strict=True,
        )

        # Apply the task-specific PackNet weight masks.
        with torch.no_grad():
            for module_idx, module in enumerate(eval_algo.policy.modules()):
                if isinstance(module, (nn.Conv2d, nn.Linear)):
                    mask = self.previous_masks[module_idx].to(module.weight.device)

                    # Weights assigned to future tasks must not
                    # participate in evaluating an old task.
                    module.weight.masked_fill_(
                        (mask == 0) | (mask > task_id + 1),
                        0.0,
                    )
    
        eval_algo.eval()
        # 创建评估模型后的显存
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            mem_after = torch.cuda.memory_allocated() / 1024**3
            print(
                f"[PackNet] GPU allocated after eval model: "
                f"{mem_after:.3f} GiB | "
                f"increase: {mem_after - mem_before:.3f} GiB",
                flush=True,
            )

        return eval_algo
