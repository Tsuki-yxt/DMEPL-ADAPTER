# import collections
# import time
# import numpy as np
# import robomimic.utils.tensor_utils as TensorUtils
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch.cuda import amp
# from torch.utils.data import ConcatDataset, RandomSampler

# from libero.lifelong.algos.base import Sequential
# from libero.lifelong.datasets import TruncatedSequenceDataset
# from libero.lifelong.utils import *
# from libero.lifelong.metric import *
# from libero.lifelong.models import *

# class TAIL(Sequential):
#     """
#     TAIL method
#     """

#     def __init__(self, n_tasks, cfg, **policy_kwargs):
#         super().__init__(n_tasks=n_tasks, cfg=cfg, **policy_kwargs)

#     def start_task(self, task):
#         super().start_task(task)
#         if self.current_task > 0:
#             model_checkpoint_name = os.path.join(self.experiment_dir, f"task{task-1}_model.pth")
#             state_dict = torch_load_model(model_checkpoint_name)[0]
#             for k, v in state_dict.items():
#                 noise = torch.randn_like(v.float(), dtype=torch.float) * 1e-3
#                 state_dict[k] = v + noise
#             msg = self.policy.load_state_dict(state_dict, strict=False)

import os
import time

import torch

from libero.lifelong.algos.base import Sequential
from libero.lifelong.utils import torch_load_model


class TAIL(Sequential):
    """DMPEL implementation of the TAIL baseline."""

    def __init__(self, n_tasks, cfg, **policy_kwargs):
        super().__init__(
            n_tasks=n_tasks,
            cfg=cfg,
            **policy_kwargs,
        )
        self.tail_initialization_timings = {}

    def _synchronize(self):
        device = next(self.policy.parameters()).device
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def start_task(self, task):
        # 保持原有顺序：先初始化当前任务的 optimizer 等。
        super().start_task(task)

        timing = {
            "task_id": int(task),
            "previous_checkpoint_load_sec": 0.0,
            "noise_injection_sec": 0.0,
            "state_dict_load_sec": 0.0,
            "tail_task_initialization_sec": 0.0,
        }

        if self.current_task > 0:
            checkpoint_path = os.path.join(
                self.experiment_dir,
                f"task{task - 1}_model.pth",
            )

            if not os.path.isfile(checkpoint_path):
                raise FileNotFoundError(
                    f"TAIL Task {task} requires the previous "
                    f"task checkpoint: {checkpoint_path}"
                )

            self._synchronize()
            total_start = time.perf_counter()

            start = time.perf_counter()
            state_dict = torch_load_model(checkpoint_path)[0]
            self._synchronize()
            timing["previous_checkpoint_load_sec"] = (
                time.perf_counter() - start
            )

            start = time.perf_counter()
            # 忠实保留当前仓库的初始化行为：
            # 对 checkpoint 中的每一个条目加噪声：lora参数、可训练参数，checkpoint 保留的buffer
            # 不能未经核对就将其解释为“只对 LoRA 加噪声”。
            trainable_names = {name for name, parameter in self.policy.named_parameters() 
                               if parameter.requires_grad
                            }

            with torch.no_grad():
                for name, value in state_dict.items():
                    # 只扰动任务可训练参数。
                    # 冻结参数和 buffer 保持 checkpoint 中的原值。
                    if name not in trainable_names:
                        continue

                    if not torch.is_floating_point(value):
                        raise TypeError(
                            f"Expected floating-point trainable parameter: {name}"
                        )

                    # 保留原代码的噪声生成方式与幅度。
                    noise = torch.randn_like(
                        value.float(),
                        dtype=torch.float,
                    ) * 1e-3

                    state_dict[name] = value + noise

            self._synchronize()
            timing["noise_injection_sec"] = (
                time.perf_counter() - start
            )

            start = time.perf_counter()
            load_result = self.policy.load_state_dict(
                state_dict,
                strict=False,
            )
            self._synchronize()
            timing["state_dict_load_sec"] = (
                time.perf_counter() - start
            )
            timing["tail_task_initialization_sec"] = (
                time.perf_counter() - total_start
            )

            print(
                f"[TAIL][task {task}] initialized from "
                f"{checkpoint_path}; "
                f"missing_keys={len(load_result.missing_keys)}, "
                f"unexpected_keys={len(load_result.unexpected_keys)}",
                flush=True,
            )

        self._last_tail_initialization_timing = timing.copy()
        self.tail_initialization_timings[int(task)] = timing.copy()

        print(
            f"[timing][TAIL][task {task}] "
            f"checkpoint_load="
            f"{timing['previous_checkpoint_load_sec']:.3f}s | "
            f"noise={timing['noise_injection_sec']:.3f}s | "
            f"state_dict_load="
            f"{timing['state_dict_load_sec']:.3f}s | "
            f"total="
            f"{timing['tail_task_initialization_sec']:.3f}s",
            flush=True,
        )