import os
import time
import multiprocessing

import numpy as np
import robomimic.utils.tensor_utils as TensorUtils
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import amp
from torch.utils.data import DataLoader, RandomSampler
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist

from libero.lifelong.metric import *
from libero.lifelong.models import *
from libero.lifelong.utils import *

REGISTERED_ALGOS = {}

from torch.utils.tensorboard import SummaryWriter


def register_algo(policy_class):
    """Register a policy class with the registry."""
    policy_name = policy_class.__name__.lower()
    if policy_name in REGISTERED_ALGOS:
        raise ValueError("Cannot register duplicate policy ({})".format(policy_name))

    REGISTERED_ALGOS[policy_name] = policy_class


def get_algo_class(algo_name):
    """Get the policy class from the registry."""
    if algo_name.lower() not in REGISTERED_ALGOS:
        raise ValueError(
            "Policy class with name {} not found in registry".format(algo_name)
        )
    return REGISTERED_ALGOS[algo_name.lower()]


def get_algo_list():
    return REGISTERED_ALGOS


class AlgoMeta(type):
    """Metaclass for registering environments"""

    def __new__(meta, name, bases, class_dict):
        cls = super().__new__(meta, name, bases, class_dict)

        # List all algorithms that should not be registered here.
        _unregistered_algos = []

        if cls.__name__ not in _unregistered_algos:
            register_algo(cls)
        return cls


class Sequential(nn.Module, metaclass=AlgoMeta):
    """
    The sequential finetuning BC baseline, also the superclass of all lifelong
    learning algorithms.
    """

    def __init__(self, n_tasks, cfg):
        super().__init__()
        self.cfg = cfg
        self.loss_scale = cfg.train.loss_scale
        self.n_tasks = n_tasks
        if not hasattr(cfg, "experiment_dir"):
            create_experiment_dir(cfg)
            print(
                f"[info] Experiment directory not specified. Creating a default one: {cfg.experiment_dir}"
            )
        self.experiment_dir = cfg.experiment_dir
        self.algo = cfg.lifelong.algo

        self.policy = get_policy_class(cfg.policy.policy_type)(cfg, cfg.shape_meta)
        self.current_task = -1

    def end_task(self, dataset, task_id, benchmark, env=None):
        """
        What the algorithm does at the end of learning each lifelong task.
        """
        pass

    def start_task(self, task):
        """
        What the algorithm does at the beginning of learning each lifelong task.
        """
        self.current_task = task
        #---------------为无预训练准备------------------------------------------------------------------------------
        total_params = sum(p.numel() for p in self.policy.parameters())

        trainable_params = sum(p.numel() for p in self.policy.parameters() if p.requires_grad)
        print(f"[info] Total policy params     : {total_params:,}")

        print(f"[info] Trainable policy params : {trainable_params:,}")

        print(f"[info] Trainable ratio         : {100.0 * trainable_params / total_params:.2f}%")
        #---------------为无预训练准备------------------------------------------------------------------------------
        self.optimizer = eval(self.cfg.train.optimizer.name)(self.policy.parameters(),**self.cfg.train.optimizer.kwargs)

        self.scheduler = None
        
        self.scaler = amp.GradScaler()

        self.summary_writer = SummaryWriter(log_dir=self.experiment_dir+'/tblog/'+str(task))

    def map_tensor_to_device(self, data):
        """Move data to the device specified by self.cfg.device."""
        return TensorUtils.map_tensor(
            data, lambda x: safe_device(x, device=self.cfg.device)
        )

    # def observe(self, data):
    #     """
    #     How the algorithm learns on each data point.
    #     """
    #     data = self.map_tensor_to_device(data)
    #     self.optimizer.zero_grad()
    #     # torch.autograd.set_detect_anomaly(True)  # detect anomaly       
    #     with amp.autocast('cuda', dtype=torch.float16):
    #         loss = self.policy.compute_loss(data)
    #     # with torch.autograd.detect_anomaly():
    #     self.scaler.scale(self.loss_scale * loss).backward()
    #     if self.cfg.train.grad_clip is not None:
    #         self.scaler.unscale_(self.optimizer)
    #         grad_norm = nn.utils.clip_grad_norm_(
    #             self.policy.parameters(), self.cfg.train.grad_clip
    #         )
    #         # print(f'[info] Gradient norm: {grad_norm}')
    #         # for name, tensor in self.policy.named_parameters():
    #         #     if tensor.grad is not None:
    #         #         tensor_grad_norm = torch.norm(tensor.grad)
    #         #         print(f'[info] {name} grad norm: {tensor_grad_norm}')
    #     self.scaler.step(self.optimizer)
    #     self.scaler.update()
    #     return loss.item()

    def observe(self,data,accumulation_divisor=1,do_optimizer_step=True,):
        """
        Train on one micro-batch.
        accumulation_divisor:
            当前梯度累积组包含多少个 micro-batch。
            例如 micro=16, accumulation=2 时，一般为 2。
        do_optimizer_step:
            是否在当前 micro-batch 后真正更新参数。
        """
        data = self.map_tensor_to_device(data)

        with amp.autocast('cuda', dtype=torch.float16):
            loss = self.policy.compute_loss(data)

        # --------------------------------------------------------
        # 关键：
        # 两个 micro-batch 的 loss 都除以 2，
        # 最终累积梯度等价于 batch size = 32
        # --------------------------------------------------------

        scaled_loss = (self.loss_scale* loss/ accumulation_divisor)

        self.scaler.scale(scaled_loss).backward()

        # --------------------------------------------------------
        # 只有完成一次 gradient accumulation 后，
        # 才真正更新参数
        # --------------------------------------------------------

        if do_optimizer_step:
            if self.cfg.train.grad_clip is not None:
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(
                    self.policy.parameters(),self.cfg.train.grad_clip
                )

            self.scaler.step(self.optimizer)
            self.scaler.update()
        return loss.item()
    
    def eval_observe(self, data):
        data = self.map_tensor_to_device(data)
        with torch.no_grad():
            with amp.autocast('cuda', dtype=torch.float16):
                loss = self.policy.compute_loss(data)
        return loss.item()

    @staticmethod
    def _cuda_sync():
        """Synchronize CUDA before/after timed GPU regions."""
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    def learn_one_task(self, dataset, task_id, benchmark, result_summary):
        """
        Learn one Seq-FT task and record the same timing categories used by
        main.py / metric.py.

        Important timing definitions:
        - pure_training_time: model-side work for epochs 1..N only
          (device transfer + forward + backward + optimizer + scheduler).
        - training_data_loading_time: time waiting for DataLoader batches.
        - periodic_rollout_time: current-task rollouts at epoch 0/2/...;
          detailed rollout breakdown comes from metric.py.
        - final loss evaluation / final rollout are added later by main.py.
        """
        task_learning_start_time = time.perf_counter()

        timing_summary = {
            "task_id": int(task_id),
            "task_setup_time": 0.0,
            "dataloader_setup_time": 0.0,
            "scheduler_setup_time": 0.0,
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
            "epochs": [],
            "periodic_rollouts": [],
            "task_learning_total_time": 0.0,
        }

        # ---------------- task / optimizer setup ----------------
        task_setup_start_time = time.perf_counter()
        self.start_task(task_id)
        timing_summary["task_setup_time"] = (
            time.perf_counter() - task_setup_start_time
        )

        # recover the corresponding manipulation task ids
        gsz = self.cfg.data.task_group_size
        manip_task_ids = list(range(task_id * gsz, (task_id + 1) * gsz))

        model_checkpoint_name = os.path.join(
            self.experiment_dir, f"task{task_id}_model.pth"
        )

        # ---------------- DataLoader setup ----------------
        multiprocessing.set_start_method("fork", force=True)
        dataloader_setup_start_time = time.perf_counter()
        if self.cfg.use_ddp:
            torch.distributed.barrier()
            train_dataloader = DataLoader(
                dataset,
                batch_size=self.cfg.train.batch_size,
                num_workers=self.cfg.train.num_workers,
                shuffle=False,
                sampler=DistributedSampler(dataset),
                persistent_workers=True,
            )
        else:
            train_dataloader = DataLoader(
                dataset,
                batch_size=self.cfg.train.batch_size,
                num_workers=self.cfg.train.num_workers,
                sampler=RandomSampler(dataset),
                persistent_workers=True,
            )

        accumulation_steps = int(getattr(self.cfg.train,"gradient_accumulation_steps",1))

        effective_batch_size = (self.cfg.train.batch_size* accumulation_steps)

        print(f"[info] micro batch size      : " f"{self.cfg.train.batch_size}")
        print(f"[info] accumulation steps    : " f"{accumulation_steps}")

        print(f"[info] effective batch size  : " f"{effective_batch_size}")
        
        timing_summary["dataloader_setup_time"] = (
            time.perf_counter() - dataloader_setup_start_time
        )

        # ---------------- scheduler setup ----------------
        scheduler_setup_start_time = time.perf_counter()
        self.scheduler = None
        # try:
        #     if self.cfg.train.scheduler is not None:
        #         self.cfg.train.scheduler.kwargs["epochs"] = self.cfg.train.n_epochs
        #         self.scheduler = eval(self.cfg.train.scheduler.name)(
        #             self.optimizer,
        #             steps_per_epoch=len(train_dataloader),
        #             **self.cfg.train.scheduler.kwargs,
        #         )
        # except Exception:
        #     pass

        try:
            if self.cfg.train.scheduler is not None:
                accumulation_steps = int(getattr(self.cfg.train,"gradient_accumulation_steps",1))

                optimizer_steps_per_epoch = (len(train_dataloader)+ accumulation_steps- 1) // accumulation_steps

                self.cfg.train.scheduler.kwargs['epochs'] = self.cfg.train.n_epochs

                self.scheduler = eval(self.cfg.train.scheduler.name
                )(
                    self.optimizer,
                    steps_per_epoch=optimizer_steps_per_epoch,**self.cfg.train.scheduler.kwargs,
                )
                print(
                    f"[info] gradient accumulation: "
                    f"{accumulation_steps}"
                )
                print(
                    f"[info] micro batches/epoch: "
                    f"{len(train_dataloader)}"
                )
                print(
                    f"[info] optimizer updates/epoch: "
                    f"{optimizer_steps_per_epoch}"
                )

        except Exception as e:
            print(
                f"[warning] scheduler "
                f"initialization failed: {e}"
            )

        timing_summary["scheduler_setup_time"] = (
            time.perf_counter() - scheduler_setup_start_time
        )

        if not self.cfg.use_ddp or int(os.environ["RANK"]) == 0:
            successes = []
            losses = []
            epochs = []
            peak_memories = []

            # for evaluate how fast the agent learns on current task
            cumulated_counter = 0.0
            idx_at_best_succ = 0
            prev_success_rate = -1.0

        task = benchmark.get_task(task_id)
        task_emb = benchmark.get_task_emb(task_id)

        # ========================================================
        # Epoch 0: zero-shot loss pass
        # Epoch 1..N: actual Seq-FT training
        # ========================================================
        for epoch in range(0, self.cfg.train.n_epochs + 1):
            epoch_start_time = time.perf_counter()
            epoch_data_loading_time = 0.0
            epoch_model_compute_time = 0.0

            if self.cfg.use_ddp:
                train_dataloader.sampler.set_epoch(epoch)

            data_loading_start_time = time.perf_counter()

            # if epoch > 0:  # actual training update
            #     self.policy.train()
            #     training_loss = 0.0  
            #     for idx, data in enumerate(train_dataloader):
            #         data_ready_time = time.perf_counter()
            #         epoch_data_loading_time += (
            #             data_ready_time - data_loading_start_time
            #         )

            #         self._cuda_sync()
            #         model_compute_start_time = time.perf_counter()

            #         loss = self.observe(data)
            #         if self.scheduler is not None:
            #             self.scheduler.step()
            if epoch > 0:
                self.policy.train()
                training_loss = 0.0

                accumulation_steps = int(
                    getattr(
                        self.cfg.train,
                        "gradient_accumulation_steps",
                        1,
                    )
                )
                if accumulation_steps < 1:
                    raise ValueError(
                        "gradient_accumulation_steps must be >= 1"
                    )

                optimizer_update_count = 0
                dataloader_length = len(train_dataloader)

                self.optimizer.zero_grad(set_to_none=True)

                # 从准备读取第一个 batch 开始计算等待时间。
                data_loading_start_time = time.perf_counter()

                for idx, data in enumerate(train_dataloader):
                    # 1. DataLoader 已经返回当前 batch。
                    data_ready_time = time.perf_counter()
                    epoch_data_loading_time += (
                        data_ready_time - data_loading_start_time
                    )

                    # 2. 确定当前梯度累积组及其实际大小。
                    group_start = (
                        idx // accumulation_steps
                    ) * accumulation_steps

                    accumulation_divisor = min(
                        accumulation_steps,
                        dataloader_length - group_start,
                    )

                    accumulation_finished = (
                        (idx + 1) % accumulation_steps == 0
                    )
                    last_micro_batch = (
                        idx + 1 == dataloader_length
                    )
                    do_optimizer_step = (
                        accumulation_finished or last_micro_batch
                    )

                    # 3. 每个 batch 都重置计算计时起点。
                    self._cuda_sync()
                    model_compute_start_time = time.perf_counter()

                    loss = self.observe(
                        data,
                        accumulation_divisor=accumulation_divisor,
                        do_optimizer_step=do_optimizer_step,
                    )

                    # observe() 内执行 backward 和需要的 optimizer step。
                    # scheduler 只跟随真正的 optimizer 更新。
                    if do_optimizer_step:
                        optimizer_update_count += 1

                        if self.scheduler is not None:
                            self.scheduler.step()

                        self.optimizer.zero_grad(set_to_none=True)

                    self._cuda_sync()
                    epoch_model_compute_time += (
                        time.perf_counter() - model_compute_start_time
                    )

                    # 4. 每个 batch 的 loss 只累计一次。
                    training_loss += loss

                    # 5. 开始计算下一个 batch 的等待时间。
                    data_loading_start_time = time.perf_counter()

            else:  # zero-shot loss evaluation, no parameter update
                training_loss = 0.0

                for idx, data in enumerate(train_dataloader):
                    data_ready_time = time.perf_counter()
                    epoch_data_loading_time += (
                        data_ready_time - data_loading_start_time
                    )

                    self._cuda_sync()
                    model_compute_start_time = time.perf_counter()

                    loss = self.eval_observe(data)

                    self._cuda_sync()
                    epoch_model_compute_time += (
                        time.perf_counter() - model_compute_start_time
                    )

                    training_loss += loss
                    data_loading_start_time = time.perf_counter()

            epoch_total_time = time.perf_counter() - epoch_start_time

            if epoch == 0:
                timing_summary["epoch0_loss_evaluation_time"] = float(
                    epoch_total_time
                )
                timing_summary["epoch0_loss_compute_time"] = float(
                    epoch_model_compute_time
                )
                timing_summary["epoch0_data_loading_time"] = float(
                    epoch_data_loading_time
                )
            else:
                timing_summary["pure_training_time"] += float(
                    epoch_model_compute_time
                )
                timing_summary["training_data_loading_time"] += float(
                    epoch_data_loading_time
                )
                timing_summary["training_epochs_total_time"] += float(
                    epoch_total_time
                )

            if torch.cuda.is_available():
                MB = 1024.0 * 1024.0
                peak_memory = (torch.cuda.max_memory_allocated() / MB) / 1000
            else:
                peak_memory = 0

            if self.cfg.use_ddp:
                training_loss = torch.as_tensor(
                    training_loss,
                    device=torch.device("cuda:" + os.environ["RANK"]),
                )
                peak_memory = torch.as_tensor(
                    peak_memory,
                    device=torch.device("cuda:" + os.environ["RANK"]),
                )
                dataloader_len = torch.as_tensor(
                    len(train_dataloader),
                    device=torch.device("cuda:" + os.environ["RANK"]),
                )

                training_loss_gather_list = (
                    [torch.zeros_like(training_loss) for _ in range(dist.get_world_size())]
                    if int(os.environ["RANK"]) == 0
                    else None
                )
                peak_memory_gather_list = (
                    [torch.zeros_like(peak_memory) for _ in range(dist.get_world_size())]
                    if int(os.environ["RANK"]) == 0
                    else None
                )
                dataloader_len_gather_list = (
                    [torch.zeros_like(dataloader_len) for _ in range(dist.get_world_size())]
                    if int(os.environ["RANK"]) == 0
                    else None
                )

                dist.gather(training_loss, training_loss_gather_list, dst=0)
                dist.gather(peak_memory, peak_memory_gather_list, dst=0)
                dist.gather(dataloader_len, dataloader_len_gather_list, dst=0)

                if int(os.environ["RANK"]) == 0:
                    training_loss = (
                        sum(training_loss_gather_list).item()
                        / sum(dataloader_len_gather_list).item()
                    )
                    peak_memory = sum(peak_memory_gather_list).item()
                    print(
                        f"[info] # Batch: {sum(dataloader_len_gather_list).item()} | "
                        f"Epoch: {epoch:3d} | train loss: {training_loss:5.2f} | "
                        f"time: {epoch_total_time/60:4.2f} | "
                        f"Memory utilization: {peak_memory:.3f} GB"
                    )
            else:
                training_loss /= len(train_dataloader)
                print(
                    f"[info] # Batch: {len(train_dataloader)} | Epoch: {epoch:3d} | "
                    f"train loss: {training_loss:5.2f} | "
                    f"time: {epoch_total_time/60:4.2f} | "
                    f"Memory utilization: {peak_memory:.3f} GB"
                )

            print(
                f"[timing][task {task_id}][epoch {epoch}][loss_pass] "
                f"total={epoch_total_time:.3f}s | "
                f"data_loading={epoch_data_loading_time:.3f}s | "
                f"training={epoch_model_compute_time:.3f}s | "
                f"mode={'zero_shot_loss' if epoch == 0 else 'train'}",
                flush=True,
            )

            if (not self.cfg.use_ddp) or (int(os.environ["RANK"]) == 0):
                self.summary_writer.add_scalar("train_loss", training_loss, epoch)

            epoch_record = {
                "epoch": int(epoch),
                "mode": "zero_shot_loss" if epoch == 0 else "train",
                "epoch_total_time": float(epoch_total_time),
                "data_loading_time": float(epoch_data_loading_time),
                "training_time": float(epoch_model_compute_time),
                "rollout_time": 0.0,
                "checkpoint_save_time": 0.0,
            }

            # ====================================================
            # Periodic rollout on the current task
            # Detailed internal timing is produced by metric.py.
            # ====================================================
            if (
                epoch % self.cfg.eval.eval_every == 0
                and (not self.cfg.use_ddp or int(os.environ["RANK"]) == 0)
                and (not self.cfg.debug_no_eval)
            ):
                task_str = f"k{task_id}_e{epoch//self.cfg.eval.eval_every}"
                sim_states = (
                    result_summary[task_str]
                    if self.cfg.eval.save_sim_states
                    else None
                )

                rollout_start_time = time.perf_counter()
                success_rate = evaluate_one_task_success(
                    cfg=self.cfg,
                    algo=self,
                    task=task,
                    task_emb=task_emb,
                    task_id=task_id,
                    sim_states=sim_states,
                    task_str="",
                )
                rollout_time = time.perf_counter() - rollout_start_time

                timing_summary["periodic_rollout_time"] += float(rollout_time)
                epoch_record["rollout_time"] = float(rollout_time)

                rollout_detail = getattr(self, "_last_rollout_timing", None)
                timing_summary["periodic_rollouts"].append(
                    {
                        "epoch": int(epoch),
                        "rollout_total_time": float(rollout_time),
                        "success_rate": float(success_rate),
                        "detail": rollout_detail,
                    }
                )

                epochs.append(epoch)
                peak_memories.append(peak_memory)
                losses.append(training_loss)
                successes.append(success_rate)

                self.summary_writer.add_scalar(
                    "success_rate", success_rate, epoch
                )

                checkpoint_save_time = 0.0
                # epoch 0 is zero-shot evaluation only.
                # It must NOT be selected as the trained-task checkpoint.
                if epoch > 0 and success_rate >= prev_success_rate:
                #if prev_success_rate < success_rate:
                    best_checkpoint_save_start_time = time.perf_counter()
                    torch_save_model(
                        self.policy,
                        model_checkpoint_name,
                        cfg=self.cfg,
                        learnable_only=True,
                    )
                    checkpoint_save_time = (
                        time.perf_counter() - best_checkpoint_save_start_time
                    )
                    timing_summary["best_checkpoint_save_time"] += float(
                        checkpoint_save_time
                    )
                    epoch_record["checkpoint_save_time"] = float(
                        checkpoint_save_time
                    )
                    # Only a strict improvement changes the "first best"
                    # index used by the original AUC calculation.
                    if success_rate > prev_success_rate:
                        prev_success_rate = success_rate
                        idx_at_best_succ = len(losses) - 1
                    
                    print(f"[info] checkpoint updated at epoch {epoch} | success={success_rate:.4f}",flush=True)

                cumulated_counter += 1.0
                ci = confidence_interval(success_rate, self.cfg.eval.n_eval)
                tmp_successes = np.array(successes)
                tmp_successes[idx_at_best_succ:] = successes[idx_at_best_succ]

                print(
                    f"[info] Epoch: {epoch:3d} | succ: {success_rate:4.2f} ± {ci:4.2f} | "
                    f"best succ: {prev_success_rate} | "
                    f"succ. AoC {tmp_successes.sum()/cumulated_counter:4.2f} | "
                    f"time: {rollout_time/60:4.2f}",
                    flush=True,
                )
                print(
                    f"[timing][task {task_id}][epoch {epoch}][periodic_rollout] "
                    f"rollout={rollout_time:.3f}s | "
                    f"best_checkpoint_save={checkpoint_save_time:.3f}s",
                    flush=True,
                )

            timing_summary["epochs"].append(epoch_record)

            if self.cfg.use_ddp:
                torch.distributed.barrier()



        #---------------为无预训练准备----------------------------
        if not os.path.exists(model_checkpoint_name):
            print(f"[warning] no trained checkpoint was selected for task {task_id}; saving current model.")

            torch_save_model(
                self.policy,
                model_checkpoint_name,
                cfg=self.cfg,
                learnable_only=True,
            )
        #---------------为无预训练准备----------------------------



        # ---------------- load best current-task checkpoint ----------------
        if not self.cfg.debug_no_eval:
            best_checkpoint_load_start_time = time.perf_counter()
            msg = self.policy.load_state_dict(
                torch_load_model(model_checkpoint_name)[0], strict=False
            )
            timing_summary["best_checkpoint_load_time"] = (
                time.perf_counter() - best_checkpoint_load_start_time
            )

        # Preserve original Seq-FT ordering: final save -> end_task.
        final_checkpoint_save_start_time = time.perf_counter()
        torch_save_model(
            self.policy,
            model_checkpoint_name,
            cfg=self.cfg,
            learnable_only=True,
        )
        timing_summary["final_checkpoint_save_time"] = (
            time.perf_counter() - final_checkpoint_save_start_time
        )

        end_task_start_time = time.perf_counter()
        self.end_task(dataset, task_id, benchmark)
        timing_summary["end_task_time"] = (
            time.perf_counter() - end_task_start_time
        )

        timing_summary["task_learning_total_time"] = (
            time.perf_counter() - task_learning_start_time
        )

        # main.py later augments this same dictionary with:
        # final_loss_evaluation_time / final_rollout_time / task_total_time.
        result_summary.setdefault("timing", {})
        result_summary["timing"].setdefault("tasks", {})
        result_summary["timing"]["tasks"][str(task_id)] = timing_summary

        # Save immediately in case a later final evaluation crashes.
        torch.save(
            timing_summary,
            os.path.join(
                self.experiment_dir, f"task{task_id}_training_timing.pt"
            ),
        )

        print(
            f"[timing][task {task_id}][training_summary] "
            f"pure_training={timing_summary['pure_training_time']:.3f}s | "
            f"training_data_loading={timing_summary['training_data_loading_time']:.3f}s | "
            f"epoch0_loss_evaluation={timing_summary['epoch0_loss_evaluation_time']:.3f}s | "
            f"periodic_rollout={timing_summary['periodic_rollout_time']:.3f}s | "
            f"checkpoint_io="
            f"{timing_summary['best_checkpoint_save_time'] + timing_summary['best_checkpoint_load_time'] + timing_summary['final_checkpoint_save_time']:.3f}s | "
            f"task_learning_total={timing_summary['task_learning_total_time']:.3f}s",
            flush=True,
        )

        if (
            (not self.cfg.use_ddp or int(os.environ["RANK"]) == 0)
            and (not self.cfg.debug_no_eval)
        ):
            # return metrics regarding forward transfer
            losses = np.array(losses)
            successes = np.array(successes)
            epochs = np.array(epochs)
            peak_memories = np.array(peak_memories)

            auc_checkpoint_name = os.path.join(
                self.experiment_dir, f"task{task_id}_auc.log"
            )
            torch.save(
                {
                    "epochs": epochs,
                    "success": successes,
                    "loss": losses,
                    "peak_memories": peak_memories,
                    "timing": timing_summary,
                },
                auc_checkpoint_name,
            )

            # pretend that the agent stops learning once it reaches peak performance
            losses[idx_at_best_succ:] = losses[idx_at_best_succ]
            successes[idx_at_best_succ:] = successes[idx_at_best_succ]
            return (
                successes.sum() / cumulated_counter,
                losses.sum() / cumulated_counter,
            )
        else:
            return 0.0, 0.0

    def reset(self):
        self.policy.reset()
