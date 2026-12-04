import os
import time
import math
import multiprocessing

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import amp
from torch.utils.data import ConcatDataset, DataLoader, RandomSampler
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist

from libero.lifelong.algos.base import Sequential
from libero.lifelong.metric import *
from libero.lifelong.models import *
from libero.lifelong.utils import *


class Multitask(Sequential):
    """
    Multitask / Joint Training baseline.
    All task datasets are concatenated and jointly optimized.
    This is used as the approximate upper-bound baseline.
    """

    def __init__(self, n_tasks, cfg, **policy_kwargs):
        super().__init__(n_tasks=n_tasks, cfg=cfg, **policy_kwargs)

    def learn_all_tasks(self, datasets, benchmark, result_summary):

        # Overall timing
        learn_all_start = time.perf_counter()

        if torch.cuda.is_available():
            torch.cuda.synchronize()

        self.start_task(-1)

        # Joint dataset: D_joint = D_0 ∪ D_1 ∪ ... ∪ D_9
        concat_dataset = ConcatDataset(datasets)
        all_tasks = list(range(benchmark.n_tasks))

        print(
            f"[info][Joint] number of tasks = {benchmark.n_tasks}",
            flush=True,
        )
        print(
            f"[info][Joint] total sequences = {len(concat_dataset)}",
            flush=True,
        )

        # Final model checkpoint，learn on all tasks, only used in multitask learning
        model_checkpoint_name = os.path.join(
            self.experiment_dir,f"multitask_model.pth",
        )

        # ============================================================
        # Gradient accumulation
        # Example:
        # micro batch = 8
        # accumulation = 4
        # effective batch = 32
        # ============================================================
        grad_accum_steps = int(
            getattr(self.cfg.train, "gradient_accumulation_steps", 1)
        )
        grad_accum_steps = max(1, grad_accum_steps)

        print(
            f"[info][Joint] micro batch size = "
            f"{self.cfg.train.batch_size}",
            flush=True,
        )
        print(
            f"[info][Joint] gradient accumulation steps = "
            f"{grad_accum_steps}",
            flush=True,
        )
        print(
            f"[info][Joint] effective batch size = "
            f"{self.cfg.train.batch_size * grad_accum_steps}",
            flush=True,
        )

        # ============================================================
        # DataLoader
        # ============================================================
        multiprocessing.set_start_method("fork", force=True)

        persistent_workers = self.cfg.train.num_workers > 0

        if self.cfg.use_ddp:
            torch.distributed.barrier()
            train_dataloader = DataLoader(
                concat_dataset,
                batch_size=self.cfg.train.batch_size,
                num_workers=self.cfg.train.num_workers,
                shuffle=False,
                sampler=DistributedSampler(concat_dataset),
                persistent_workers=persistent_workers,
            )
        else:
            train_dataloader = DataLoader(
                concat_dataset,
                batch_size=self.cfg.train.batch_size,
                num_workers=self.cfg.train.num_workers,
                sampler=RandomSampler(concat_dataset),
                persistent_workers=persistent_workers,
            )

        # Scheduler steps once per optimizer update, not once per micro-batch.
        if self.cfg.train.scheduler is not None:
            self.cfg.train.scheduler.kwargs["epochs"] = self.cfg.train.n_epochs

            optimizer_steps_per_epoch = math.ceil(len(train_dataloader) / grad_accum_steps)

            self.scheduler = eval(self.cfg.train.scheduler.name)(
                self.optimizer,
                steps_per_epoch=optimizer_steps_per_epoch,
                **self.cfg.train.scheduler.kwargs,
            )

        # ============================================================
        # Timing containers
        # ============================================================
        pure_bc_training_sec = 0.0
        epoch0_loss_pass_sec = 0.0
        periodic_rollout_eval_sec = 0.0
        checkpoint_io_sec = 0.0

        # Joint / SeqFT do not have these DMPEL-specific stages.
        router_data_statistics_sec = 0.0
        coefficient_replay_sec = 0.0

        if not self.cfg.use_ddp or int(os.environ["RANK"]) == 0 :
            successes = []
            losses = []
            epochs = []
            peak_memories = []
            times = []

            cumulated_counter = 0.0
            idx_at_best_succ = 0
            prev_success_rate = -1.0

        # Start Joint Training
        training_start_time = time.perf_counter()

        for epoch in range(0,self.cfg.train.n_epochs + 1):

            epoch_start_time = time.perf_counter()

            if self.cfg.use_ddp:
                train_dataloader.sampler.set_epoch(epoch)

            # ========================================================
            # Epoch > 0:actual Joint BC training
            # cfg.pretrain=True keeps the original pretraining behavior where epoch 0 is also trained.
            # ========================================================
            if epoch > 0 or self.cfg.pretrain:
                self.policy.train()
                training_loss = 0.0
                #只在一个 epoch 开始时清零一次梯度，而不是每个 micro-batch 都清零。
                self.optimizer.zero_grad(set_to_none=True)
                num_batches = len(train_dataloader)
                remainder = num_batches % grad_accum_steps
                for idx, data in enumerate(train_dataloader):

                    # ------------------------------------------------
                    # Timer starts AFTER DataLoader produced the batch.
                    # Therefore pure_bc_training_sec does NOT include
                    # most DataLoader waiting time.
                    # ------------------------------------------------
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()

                    batch_compute_start = time.perf_counter()

                    data = self.map_tensor_to_device(data)

                    with amp.autocast("cuda",dtype=torch.float16):
                        loss = self.policy.compute_loss(data)

                    training_loss += loss.item()

                    # ------------------------------------------------
                    # Correct denominator for final incomplete
                    # accumulation group.
                    # ------------------------------------------------
                    if remainder != 0 and idx >= num_batches - remainder :
                        current_accum_divisor = remainder
                    else:
                        current_accum_divisor = grad_accum_steps

                    scaled_loss = self.loss_scale* loss/ current_accum_divisor

                    self.scaler.scale(scaled_loss).backward()

                    should_step = ((idx + 1) % grad_accum_steps == 0) or (idx + 1 == num_batches)

                    if should_step:
                        if self.cfg.train.grad_clip is not None:
                            self.scaler.unscale_(self.optimizer)
                            nn.utils.clip_grad_norm_(self.policy.parameters(),self.cfg.train.grad_clip)

                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                        self.optimizer.zero_grad(set_to_none=True)

                        # Scheduler follows real optimizer updates.
                        if self.scheduler is not None:
                            self.scheduler.step()

                    if torch.cuda.is_available():
                        torch.cuda.synchronize()

                    pure_bc_training_sec += time.perf_counter()- batch_compute_start  
                training_loss /= len(train_dataloader)

            # ========================================================
            # Epoch 0: zero-shot loss pass only
            # ========================================================
            else:
                self.policy.eval()
                training_loss = 0.0
                for idx, data in enumerate(train_dataloader):
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    batch_eval_start = time.perf_counter()
                    loss = self.eval_observe(data)
                    training_loss += loss
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()
                    epoch0_loss_pass_sec += time.perf_counter() - batch_eval_start
                    
                training_loss /= len(train_dataloader)

            # Peak GPU memory
            if torch.cuda.is_available():
                MB = 1024.0 * 1024.0
                peak_memory = (torch.cuda.max_memory_allocated()/ MB) / 1000.0
            else:
                peak_memory = 0.0
            # DDP statistics
            if self.cfg.use_ddp:
                training_loss_tensor = torch.as_tensor(
                    training_loss,
                    device=torch.device("cuda:" + os.environ["RANK"]))

                peak_memory_tensor = torch.as_tensor(peak_memory,
                    device=torch.device("cuda:" + os.environ["RANK"]),
                )

                training_loss_gather_list = (
                    [
                        torch.zeros_like(training_loss_tensor)
                        for _ in range(dist.get_world_size())
                    ]
                    if int(os.environ["RANK"]) == 0
                    else None
                )

                peak_memory_gather_list = (
                    [
                        torch.zeros_like(peak_memory_tensor)
                        for _ in range(dist.get_world_size())
                    ]
                    if int(os.environ["RANK"]) == 0
                    else None
                )

                dist.gather(training_loss_tensor,training_loss_gather_list,dst=0)

                dist.gather(peak_memory_tensor,peak_memory_gather_list,dst=0)

                if int(os.environ["RANK"]) == 0:

                    training_loss = (
                        sum(x.item() for x in training_loss_gather_list)/ len(training_loss_gather_list)
                    )

                    peak_memory = sum(
                        x.item() for x in peak_memory_gather_list
                    )

            # ========================================================
            # Epoch information
            # ========================================================
            epoch_wall_time = (time.perf_counter() - epoch_start_time)
            if not self.cfg.use_ddp or int(os.environ["RANK"]) == 0:
                print(
                    f"[info][Joint] "
                    f"# Batch: {len(train_dataloader)} | "
                    f"Epoch: {epoch:3d} | "
                    f"train loss: {training_loss:7.4f} | "
                    f"time: {epoch_wall_time / 60:.2f} min | "
                    f"Memory utilization: "
                    f"{peak_memory:.3f} GB",
                    flush=True,
                )

                self.summary_writer.add_scalar(
                    "train_loss",
                    training_loss,
                    epoch,
                )

                self.summary_writer.add_scalar(
                    "memory_utilization",
                    peak_memory,
                    epoch,
                )

                self.summary_writer.add_scalar(
                    "time",
                    epoch_wall_time / 60,
                    epoch,
                )

            # ========================================================
            # Every eval_every epochs:
            #
            # eval_in_train = false:
            #   only save checkpoint
            #
            # eval_in_train = true:
            #   save checkpoint + rollout all tasks
            # ========================================================
            if (
                epoch % self.cfg.eval.eval_every == 0
                and epoch > 0
                and (
                    not self.cfg.use_ddp
                    or int(os.environ["RANK"]) == 0
                )
            ):

                self.policy.eval()

                # ----------------------------------------------------
                # Save checkpoint
                # ----------------------------------------------------
                ckpt_start = time.perf_counter()

                model_checkpoint_name_ep = os.path.join(
                    self.experiment_dir,f"multitask_model_ep{epoch}.pth"
                )

                torch_save_model(self.policy,model_checkpoint_name_ep,cfg=self.cfg,learnable_only=True)

                checkpoint_io_sec += (time.perf_counter() - ckpt_start)

                losses.append(training_loss)
                epochs.append(epoch)
                peak_memories.append(peak_memory)

                # ----------------------------------------------------
                # Optional periodic rollout
                #
                # For our Joint baseline:
                # lifelong.eval_in_train=false
                #
                # Therefore this block is NOT executed.
                # ----------------------------------------------------
                if self.cfg.lifelong.eval_in_train:
                    rollout_start = time.perf_counter()
                    success_rates = (
                        evaluate_multitask_training_success(
                            self.cfg,self,benchmark,all_tasks,
                        )
                    )

                    periodic_rollout_eval_sec += (time.perf_counter() - rollout_start)

                    success_rate = np.mean(success_rates)

                    # Save best Joint model if periodic
                    # evaluation is enabled.
                    if success_rate > prev_success_rate:
                        best_ckpt_start = time.perf_counter()
                        torch_save_model(self.policy, model_checkpoint_name,cfg=self.cfg,learnable_only=True)

                        checkpoint_io_sec += (
                            time.perf_counter()
                            - best_ckpt_start
                        )

                        prev_success_rate = (
                            success_rate
                        )

                        idx_at_best_succ = (
                            len(losses) - 1
                        )

                else:
                    success_rate = 0.0

                successes.append(success_rate)
                cumulated_counter += 1.0

                if self.cfg.lifelong.eval_in_train:

                    ci = confidence_interval(
                        success_rate,
                        self.cfg.eval.n_eval,
                    )

                    print(
                        f"[info][Joint] "
                        f"Epoch: {epoch:3d} | "
                        f"succ: {success_rate:.2f} "
                        f"± {ci:.2f}",
                        flush=True,
                    )

            if self.cfg.use_ddp:
                torch.distributed.barrier()

        # ============================================================
        # End of joint optimization
        # ============================================================
        training_phase_end = time.perf_counter()

        # ------------------------------------------------------------
        # When periodic evaluation was enabled, load best policy.
        # Our normal Joint setting uses eval_in_train=false, so the
        # final epoch model remains active.
        # ------------------------------------------------------------
        if self.cfg.lifelong.eval_in_train:

            if os.path.exists(model_checkpoint_name):

                self.policy.load_state_dict(
                    torch_load_model(
                        model_checkpoint_name
                    )[0],
                    strict=False,
                )

        # ------------------------------------------------------------
        # Always save final Joint model
        # ------------------------------------------------------------
        if (
            not self.cfg.use_ddp
            or int(os.environ["RANK"]) == 0
        ):

            final_ckpt_start = time.perf_counter()

            torch_save_model(
                self.policy,
                model_checkpoint_name,
                cfg=self.cfg,
                learnable_only=True,
            )

            checkpoint_io_sec += (
                time.perf_counter()
                - final_ckpt_start
            )

        self.end_task(
            concat_dataset,
            -1,
            benchmark,
        )

        joint_training_wall_sec = (time.perf_counter()- training_start_time)

        # ============================================================
        # Final evaluation
        #
        # IMPORTANT:
        # Joint does NOT perform periodic rollout when
        # lifelong.eval_in_train=false.
        #
        # It performs ONE complete final evaluation here.
        # ============================================================
        final_eval_loss_sec = 0.0
        final_rollout_eval_sec = 0.0

        L = None
        S = None

        debug_no_eval = bool(
            getattr(
                self.cfg,
                "debug_no_eval",
                False,
            )
        )

        if (
            self.cfg.eval.eval
            and (
                not self.cfg.use_ddp
                or int(os.environ["RANK"]) == 0
            )
            and not debug_no_eval
        ):

            print(
                "\n"
                "============================================\n"
                " Joint Final Evaluation\n"
                "============================================",
                flush=True,
            )

            # --------------------------------------------------------
            # Final BC loss on all 10 task datasets
            # --------------------------------------------------------
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            final_loss_start = time.perf_counter()

            L = evaluate_loss(
                self.cfg,
                self,
                benchmark,
                datasets,
            )

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            final_eval_loss_sec = (
                time.perf_counter()
                - final_loss_start
            )

            print(
                f"[timing][Joint] final eval loss = "
                f"{final_eval_loss_sec / 60:.2f} min",
                flush=True,
            )

            # --------------------------------------------------------
            # Final rollout:
            #
            # task0: 20 rollouts
            # task1: 20 rollouts
            # ...
            # task9: 20 rollouts
            #
            # total = 10 × 20 = 200 rollouts
            # --------------------------------------------------------
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            final_rollout_start = time.perf_counter()

            S = evaluate_success(
                cfg=self.cfg,
                algo=self,
                benchmark=benchmark,
                task_ids=all_tasks,
                result_summary=(
                    result_summary
                    if self.cfg.eval.save_sim_states
                    else None
                ),
            )

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            final_rollout_eval_sec = (
                time.perf_counter()
                - final_rollout_start
            )

            print(
                f"[timing][Joint] final rollout = "
                f"{final_rollout_eval_sec / 60:.2f} min",
                flush=True,
            )

            # --------------------------------------------------------
            # Store final Joint result in LAST row.
            #
            # Joint has no sequential task boundaries, therefore the
            # last row is used as the final multitask result.
            # --------------------------------------------------------
            result_summary["L_conf_mat"][-1][
                : len(L)
            ] = L

            result_summary["S_conf_mat"][-1][
                : len(S)
            ] = S

            print(
                (
                    "[Joint final loss ] "
                    + " %4.2f |" * len(L)
                )
                % tuple(L),
                flush=True,
            )

            print(
                (
                    "[Joint final succ.] "
                    + " %4.2f |" * len(S)
                )
                % tuple(S),
                flush=True,
            )

            print(
                f"[Joint final avg success] "
                f"{np.mean(S):.4f}",
                flush=True,
            )

        # ============================================================
        # Timing summary
        # ============================================================
        learn_all_tasks_wall_sec = (
            time.perf_counter()
            - learn_all_start
        )

        # Everything in the training phase that is not explicitly
        # pure compute / epoch0 / periodic rollout / checkpoint IO.
        #
        # This includes:
        # - DataLoader waiting
        # - Python overhead
        # - logging
        # - synchronization
        # etc.
        misc_overhead_sec = max(
            0.0,
            joint_training_wall_sec
            - pure_bc_training_sec
            - epoch0_loss_pass_sec
            - periodic_rollout_eval_sec
            - checkpoint_io_sec,
        )

        if (
            not self.cfg.use_ddp
            or int(os.environ["RANK"]) == 0
        ):

            result_summary.setdefault(
                "timing",
                {},
            )

            joint_timing = {
                "pure_bc_training_sec":
                    float(pure_bc_training_sec),

                "epoch0_loss_pass_sec":
                    float(epoch0_loss_pass_sec),

                "periodic_rollout_eval_sec":
                    float(periodic_rollout_eval_sec),

                "router_data_statistics_sec":
                    float(router_data_statistics_sec),

                "coefficient_replay_sec":
                    float(coefficient_replay_sec),

                "checkpoint_io_sec":
                    float(checkpoint_io_sec),

                "misc_overhead_sec":
                    float(misc_overhead_sec),

                "final_eval_loss_sec":
                    float(final_eval_loss_sec),

                "final_rollout_eval_sec":
                    float(final_rollout_eval_sec),

                "joint_training_wall_sec":
                    float(joint_training_wall_sec),

                "learn_all_tasks_wall_sec":
                    float(learn_all_tasks_wall_sec),

                "effective_batch_size":
                    int(
                        self.cfg.train.batch_size
                        * grad_accum_steps
                    ),

                "micro_batch_size":
                    int(
                        self.cfg.train.batch_size
                    ),

                "gradient_accumulation_steps":
                    int(grad_accum_steps),

                "num_joint_tasks":
                    int(benchmark.n_tasks),

                "num_joint_sequences":
                    int(len(concat_dataset)),

                # These may be None if metric.py does not expose
                # detailed evaluation timings.
                "final_loss_evaluation_detail":
                    getattr(
                        self,
                        "_last_evaluate_loss_timing",
                        None,
                    ),

                "final_rollout_detail":
                    getattr(
                        self,
                        "_last_evaluate_success_timings",
                        None,
                    ),
            }

            result_summary["timing"]["joint"] = (
                joint_timing
            )

            # Same overall name used by the sequential pipeline,
            # useful for later result reading.
            result_summary["timing"][
                "all_tasks_total_time"
            ] = float(
                learn_all_tasks_wall_sec
            )

            print(
                "\n"
                "============================================\n"
                " Joint Timing Summary\n"
                "============================================",
                flush=True,
            )

            print(
                f"Pure BC training       : "
                f"{pure_bc_training_sec / 60:.2f} min"
            )

            print(
                f"Epoch-0 loss pass      : "
                f"{epoch0_loss_pass_sec / 60:.2f} min"
            )

            print(
                f"Periodic rollout eval  : "
                f"{periodic_rollout_eval_sec / 60:.2f} min"
            )

            print(
                f"Router data/statistics : "
                f"{router_data_statistics_sec / 60:.2f} min"
            )

            print(
                f"Coefficient replay     : "
                f"{coefficient_replay_sec / 60:.2f} min"
            )

            print(
                f"Checkpoint I/O         : "
                f"{checkpoint_io_sec / 60:.2f} min"
            )

            print(
                f"Misc overhead          : "
                f"{misc_overhead_sec / 60:.2f} min"
            )

            print(
                f"Final eval loss        : "
                f"{final_eval_loss_sec / 60:.2f} min"
            )

            print(
                f"Final rollout eval     : "
                f"{final_rollout_eval_sec / 60:.2f} min"
            )

            print(
                "--------------------------------------------"
            )

            print(
                f"Joint training wall    : "
                f"{joint_training_wall_sec / 60:.2f} min"
            )

            print(
                f"Full Joint wall-clock  : "
                f"{learn_all_tasks_wall_sec / 60:.2f} min"
            )

            print(
                "============================================\n",
                flush=True,
            )

            # --------------------------------------------------------
            # Save timing separately.
            # main.py will save complete result.pt after return.
            # --------------------------------------------------------
            torch.save(
                result_summary["timing"],
                os.path.join(
                    self.experiment_dir,
                    "timing_summary.pt",
                ),
            )

            # Also save an intermediate result so that timing/results
            # survive even if something happens after this method.
            torch.save(
                result_summary,
                os.path.join(
                    self.experiment_dir,
                    "result.pt",
                ),
            )

            # ========================================================
            # AUC log
            # ========================================================
            losses_np = np.asarray(
                losses,
                dtype=np.float32,
            )

            successes_np = np.asarray(
                successes,
                dtype=np.float32,
            )

            epochs_np = np.asarray(
                epochs,
                dtype=np.int32,
            )

            peak_memories_np = np.asarray(
                peak_memories,
                dtype=np.float32,
            )

            auc_checkpoint_name = os.path.join(
                self.experiment_dir,
                "multitask_auc.log",
            )

            torch.save(
                {
                    "epochs": epochs_np,
                    "success": successes_np,
                    "loss": losses_np,
                    "peak_memories":
                        peak_memories_np,
                    "times": times,
                },
                auc_checkpoint_name,
            )

            # ========================================================
            # Return values expected by main.py
            #
            # Joint does not have meaningful continual-learning FWT,
            # so S_fwd is 0 when eval_in_train=false.
            # ========================================================
            if len(losses_np) > 0:
                l_fwd = float(
                    np.mean(losses_np)
                )
            else:
                l_fwd = 0.0

            if (
                self.cfg.lifelong.eval_in_train
                and len(successes_np) > 0
            ):
                s_fwd = float(
                    np.mean(successes_np)
                )
            else:
                s_fwd = 0.0

            return s_fwd, l_fwd

        else:
            return 0.0, 0.0