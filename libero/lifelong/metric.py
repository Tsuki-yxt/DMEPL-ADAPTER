import copy
import gc
import numpy as np
import os
import robomimic.utils.obs_utils as ObsUtils
import robomimic.utils.tensor_utils as TensorUtils
import time
import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import multiprocessing
from torch import amp

from libero.libero.envs import OffScreenRenderEnv, SubprocVectorEnv, DummyVectorEnv
from libero.libero.utils.time_utils import Timer
from libero.libero.utils.video_utils import VideoWriter
from libero.lifelong.utils import *


#在该metric文件中加入了对于rollout的执行步数的相关统计


def raw_obs_to_tensor_obs(obs, task_emb, cfg):
    """
    Prepare the tensor observations as input for the algorithm.
    """
    env_num = len(obs)

    if cfg.text_tokens_or_embeddings == "tokens":
        data = {
            "obs": {},
            "task_emb": {key: value.repeat(env_num, 1) for key, value in task_emb.items()},
        }
    elif cfg.text_tokens_or_embeddings == "embeddings":
        data = {
            "obs": {},
            "task_emb": task_emb.repeat(env_num, 1),
        }
    elif cfg.text_tokens_or_embeddings == "hidden_states":
        data = {
            "obs": {},
            "task_emb": task_emb.expand(env_num, -1, -1),
        }

    all_obs_keys = []
    for modality_name, modality_list in cfg.data.obs.modality.items():
        for obs_name in modality_list:
            data["obs"][obs_name] = []
        all_obs_keys += modality_list

    for k in range(env_num):
        for obs_name in all_obs_keys:
            data["obs"][obs_name].append(
                ObsUtils.process_obs(
                    torch.from_numpy(obs[k][cfg.data.obs_key_mapping[obs_name]]),
                    obs_key=obs_name,
                ).float()
            )

    for key in data["obs"]:
        data["obs"][key] = torch.stack(data["obs"][key])

    data = TensorUtils.map_tensor(data, lambda x: safe_device(x, device=cfg.device))
    return data


def _cuda_sync():
    """Synchronize CUDA so measured GPU elapsed times are accurate."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()

#tail方法先补齐tail checkpointint检索，保留已有统计逻辑。须使用保存的任务参数，加噪声仅属于下一任务的训练初始化。
def _load_tail_task_checkpoint(cfg, algo, task_id):
    """Load the task-specific parameters for TAIL evaluation."""

    if cfg.lifelong.algo != "TAIL":
        return 0.0

    # 当前方案与 tail.sh 的 task_group_size=1 配套。
    if int(cfg.data.task_group_size) != 1:
        raise ValueError(
            "TAIL checkpoint evaluation currently requires "
            "data.task_group_size=1."
        )

    checkpoint_path = os.path.join(
        algo.experiment_dir,
        f"task{int(task_id)}_model.pth",
    )

    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(
            f"Missing TAIL evaluation checkpoint: {checkpoint_path}"
        )

    _cuda_sync()
    start = time.perf_counter()

    state_dict = torch_load_model(checkpoint_path)[0]

    # 部分 checkpoint 可以不包含冻结主干，但应包含所有可训练参数。
    required_keys = {
        name
        for name, parameter in algo.policy.named_parameters()
        if parameter.requires_grad
    }
    missing_trainable_keys = required_keys - set(state_dict)

    if missing_trainable_keys:
        raise RuntimeError(
            "TAIL checkpoint is missing trainable parameters: "
            f"{sorted(missing_trainable_keys)[:20]}"
        )

    load_result = algo.policy.load_state_dict(
        state_dict,
        strict=False,
    )

    if load_result.unexpected_keys:
        raise RuntimeError(
            "Unexpected keys in TAIL checkpoint: "
            f"{load_result.unexpected_keys[:20]}"
        )

    # 防止复用其他任务的语言特征缓存。
    algo.policy.frozen_language_emb = None
    algo.eval()

    _cuda_sync()
    elapsed = time.perf_counter() - start

    print(
        f"[TAIL][eval task {task_id}] "
        f"checkpoint={checkpoint_path} | "
        f"load_time={elapsed:.3f}s",
        flush=True,
    )

    return float(elapsed)

def _summarize_episode_records(episode_records, group_records):
    """Summarize behavior-efficiency statistics for one evaluated task."""
    successful_records = [x for x in episode_records if x["success"]]

    first_success_steps = [
        x["first_success_step"]
        for x in successful_records
        if x["first_success_step"] is not None
    ]
    executed_steps = [x["executed_steps"] for x in episode_records]
    post_success_steps = [
        x["post_success_steps"] for x in successful_records
    ]
    group_stop_steps = [x["group_stop_step"] for x in group_records]

    total_executed_steps = int(sum(executed_steps))
    total_post_success_steps = int(sum(post_success_steps))

    return {
        "episode_count": int(len(episode_records)),
        "success_count": int(len(successful_records)),
        "failed_count": int(len(episode_records) - len(successful_records)),
        "success_rate": (
            float(len(successful_records) / len(episode_records))
            if episode_records else 0.0
        ),

        # 策略行为效率：只对成功 episode 统计首次成功步数
        "mean_first_success_step_success_only": (
            float(np.mean(first_success_steps))
            if first_success_steps else None
        ),
        "median_first_success_step_success_only": (
            float(np.median(first_success_steps))
            if first_success_steps else None
        ),
        "min_first_success_step_success_only": (
            int(np.min(first_success_steps))
            if first_success_steps else None
        ),
        "max_first_success_step_success_only": (
            int(np.max(first_success_steps))
            if first_success_steps else None
        ),

        # 评估实际开销：20 个 rollout 实际都执行了多少步
        "mean_executed_steps_all_episodes": (
            float(np.mean(executed_steps))
            if executed_steps else 0.0
        ),
        "median_executed_steps_all_episodes": (
            float(np.median(executed_steps))
            if executed_steps else 0.0
        ),
        "total_executed_steps_all_episodes": total_executed_steps,

        # 并行组开销：例如 env_num=5, n_eval=20 时共有 4 组
        "group_count": int(len(group_records)),
        "mean_group_stop_step": (
            float(np.mean(group_stop_steps))
            if group_stop_steps else 0.0
        ),
        "median_group_stop_step": (
            float(np.median(group_stop_steps))
            if group_stop_steps else 0.0
        ),

        # 成功后仍因同组其他环境未结束而继续执行的步数
        "mean_post_success_steps_success_only": (
            float(np.mean(post_success_steps))
            if post_success_steps else 0.0
        ),
        "median_post_success_steps_success_only": (
            float(np.median(post_success_steps))
            if post_success_steps else 0.0
        ),
        "total_post_success_steps": total_post_success_steps,
        "post_success_step_ratio": (
            float(total_post_success_steps / total_executed_steps)
            if total_executed_steps > 0 else 0.0
        ),
    }


def evaluate_one_task_success(
    cfg,
    algo,
    task,
    task_emb,
    task_id,
    sim_states=None,
    task_str="",
    record_episode_details=False,
    training_task_id=None,
    evaluation_epoch=None,
    evaluation_stage=None,
    load_tail_task_checkpoint=False,
):
    """
    Evaluate one task.

    Existing outputs remain compatible:
      - return value is still only success_rate
      - detailed rollout timing is stored in algo._last_rollout_timing

    When record_episode_details=True, additionally records:
      - first success step for each successful episode
      - actual executed steps for all episodes
      - stop step for each parallel env group
      - post-success extra steps
      - mean / median / P95 policy inference latency
    """
    rollout_total_start_time = time.perf_counter()

    timing = {
        "task_id": int(task_id),
        "env_num": 0,
        "eval_loop_num": 0,
        "n_eval": int(cfg.eval.n_eval),
        "max_steps": int(cfg.eval.max_steps),

        "environment_creation_time": 0.0,
        "initial_states_loading_time": 0.0,
        "environment_reset_time": 0.0,
        "set_initial_state_time": 0.0,
        "dummy_step_time": 0.0,
        "observation_preprocess_time": 0.0,
        "policy_inference_time": 0.0,
        "environment_step_time": 0.0,
        "simulation_state_record_time": 0.0,
        "success_check_time": 0.0,
        "environment_close_time": 0.0,
        "rollout_execution_time": 0.0,
        "rollout_total_time": 0.0,

        "policy_calls": 0,
        "batched_env_steps": 0,
        "dummy_env_steps": 0,

        "average_policy_inference_ms": 0.0,
        "median_policy_inference_ms": 0.0,
        "p95_policy_inference_ms": 0.0,
        "policy_throughput": 0.0,

        "average_observation_preprocess_ms": 0.0,
        "average_environment_step_ms": 0.0,

        "env_creation_attempts": 0,
    }

    # 每一次 batched get_action() 的 latency，用于 median / P95
    policy_inference_latency_ms = []

    # 只有最终完整评估才真正填充这两个列表
    episode_records = []
    group_records = []

    torch.cuda.empty_cache()
    algo.policy.frozen_language_emb = None

    # if cfg.lifelong.algo == "PackNet":
    #     algo = algo.get_eval_algo(task_id)

    # algo.eval()

    timing["tail_checkpoint_load_time"] = 0.0

    # if cfg.lifelong.algo == "PackNet":
    #     algo = algo.get_eval_algo(task_id)
    original_algo = algo

    if cfg.lifelong.algo == "PackNet":
        algo = algo.get_eval_algo(task_id)

    elif cfg.lifelong.algo == "TAIL" and load_tail_task_checkpoint:
        timing["tail_checkpoint_load_time"] = _load_tail_task_checkpoint(cfg, algo, task_id)
        

    algo.eval()

    env_num = (
        min(cfg.eval.num_procs, cfg.eval.n_eval)
        if cfg.eval.use_mp else 1
    )
    eval_loop_num = (cfg.eval.n_eval + env_num - 1) // env_num

    timing["env_num"] = int(env_num)
    timing["eval_loop_num"] = int(eval_loop_num)

    env_args = {
        "bddl_file_name": os.path.join(
            cfg.bddl_folder,
            task.problem_folder,
            task.bddl_file,
        ),
        "camera_heights": cfg.data.img_h,
        "camera_widths": cfg.data.img_w,
    }

    if multiprocessing.get_start_method(allow_none=True) != "spawn":
        multiprocessing.set_start_method("spawn", force=True)

    # ---------------- environment creation ----------------
    environment_creation_start_time = time.perf_counter()

    env_creation = False
    count = 0

    while not env_creation and count < 5:
        try:
            timing["env_creation_attempts"] += 1

            if env_num == 1:
                env = DummyVectorEnv(
                    [
                        lambda: OffScreenRenderEnv(**env_args)
                        for _ in range(env_num)
                    ]
                )
            else:
                env = SubprocVectorEnv(
                    [
                        lambda: OffScreenRenderEnv(**env_args)
                        for _ in range(env_num)
                    ]
                )

            env_creation = True

        except Exception:
            time.sleep(5)
            count += 1

    timing["environment_creation_time"] = (
        time.perf_counter()
        - environment_creation_start_time
    )

    if count >= 5:
        raise Exception("Failed to create environment")

    # ---------------- init-state loading ----------------
    initial_states_loading_start_time = time.perf_counter()

    init_states_path = os.path.join(
        cfg.init_states_folder,
        task.problem_folder,
        task.init_states_file,
    )

    init_states = torch.load(init_states_path)

    timing["initial_states_loading_time"] = (
        time.perf_counter()
        - initial_states_loading_start_time
    )

    num_success = 0
    rollout_execution_start_time = time.perf_counter()

    # ============================================================
    # Evaluation groups
    # env_num=5, n_eval=20 -> 4 groups
    # ============================================================
    for group_index in range(eval_loop_num):

        environment_reset_start_time = time.perf_counter()
        env.reset()
        timing["environment_reset_time"] += (
            time.perf_counter()
            - environment_reset_start_time
        )

        indices = (
            np.arange(
                group_index * env_num,
                (group_index + 1) * env_num,
            )
            % init_states.shape[0]
        )

        init_states_ = init_states[indices]

        dones = [False] * env_num

        # 第一次成功发生在哪个 action step。
        # None 表示到目前为止尚未成功。
        first_success_steps = [None] * env_num

        steps = 0
        algo.reset()

        set_initial_state_start_time = time.perf_counter()
        obs = env.set_init_state(init_states_)
        timing["set_initial_state_time"] += (
            time.perf_counter()
            - set_initial_state_start_time
        )

        # Initial settling physics steps.
        # 不计入 first_success_step / executed_steps。
        dummy = np.zeros((env_num, 7))

        dummy_step_start_time = time.perf_counter()

        for _ in range(5):
            obs, _, _, _ = env.step(dummy)
            timing["dummy_env_steps"] += env_num

        timing["dummy_step_time"] += (
            time.perf_counter()
            - dummy_step_start_time
        )

        if task_str != "":
            simulation_state_record_start_time = time.perf_counter()

            sim_state = env.get_sim_state()

            for k in range(env_num):
                episode_index = group_index * env_num + k

                if (
                    episode_index < cfg.eval.n_eval
                    and sim_states is not None
                ):
                    sim_states[episode_index].append(
                        sim_state[k]
                    )

            timing["simulation_state_record_time"] += (
                time.perf_counter()
                - simulation_state_record_start_time
            )

        # ========================================================
        # Real rollout steps
        # ========================================================
        while steps < cfg.eval.max_steps:

            steps += 1

            # ---------------- observation preprocessing ----------------
            _cuda_sync()

            observation_preprocess_start_time = (
                time.perf_counter()
            )

            data = raw_obs_to_tensor_obs(obs,task_emb,cfg)

            # #保存batch=5的真实输入，不再需要mujoco，不再创建env、reset、env.step、success check
            # if not hasattr(algo, "_forward_input_saved"):
            #     data_cpu = TensorUtils.map_tensor(
            #         data,
            #         lambda x: x.detach().cpu()
            #     )

            #     torch.save(
            #         data_cpu,
            #         "/home/tjut_yuexiaoting/DMPEL/forward_input_batch5.pt"
            #     )

            #     algo._forward_input_saved = True

            _cuda_sync()

            timing["observation_preprocess_time"] += (
                time.perf_counter()
                - observation_preprocess_start_time
            )

            # ---------------- policy inference ----------------
            _cuda_sync()

            policy_inference_start_time = (
                time.perf_counter()
            )

            actions = algo.policy.get_action(data)

            _cuda_sync()

            one_policy_inference_time = (
                time.perf_counter()
                - policy_inference_start_time
            )

            timing["policy_inference_time"] += (
                one_policy_inference_time
            )

            timing["policy_calls"] += 1

            policy_inference_latency_ms.append(
                float(
                    one_policy_inference_time
                    * 1000.0
                )
            )

            # ---------------- environment step ----------------
            environment_step_start_time = (
                time.perf_counter()
            )

            obs, reward, done, info = env.step(actions)

            timing["environment_step_time"] += (
                time.perf_counter()
                - environment_step_start_time
            )

            # 保持原 timing 定义：
            # batched_env_steps 表示单环境 action-step 数量总和。
            timing["batched_env_steps"] += env_num

            if task_str != "":
                simulation_state_record_start_time = (
                    time.perf_counter()
                )

                sim_state = env.get_sim_state()

                for k in range(env_num):
                    episode_index = (
                        group_index * env_num + k
                    )

                    if (
                        episode_index < cfg.eval.n_eval
                        and sim_states is not None
                    ):
                        sim_states[episode_index].append(
                            sim_state[k]
                        )

                timing[
                    "simulation_state_record_time"
                ] += (
                    time.perf_counter()
                    - simulation_state_record_start_time
                )

            # ---------------- success bookkeeping ----------------
            success_check_start_time = (
                time.perf_counter()
            )

            for k in range(env_num):

                episode_index = (
                    group_index * env_num + k
                )

                if episode_index >= cfg.eval.n_eval:
                    continue

                current_success = bool(done[k])

                # 只记录第一次从“尚未成功”变成成功的 step。
                if (
                    record_episode_details
                    and first_success_steps[k] is None
                    and (not dones[k])
                    and current_success
                ):
                    first_success_steps[k] = int(steps)

                dones[k] = bool(
                    dones[k] or current_success
                )

            timing["success_check_time"] += (
                time.perf_counter()
                - success_check_start_time
            )

            # 当前 LIBERO 评估方式：
            # 5 个环境全部成功才提前结束；
            # 否则一直运行到 max_steps。
            if all(dones):
                break

        group_stop_step = int(steps)

        # 本组真正属于 n_eval 的 episode 数
        valid_episode_count = 0
        group_success_count = 0

        for k in range(env_num):

            episode_index = (
                group_index * env_num + k
            )

            if episode_index >= cfg.eval.n_eval:
                continue

            valid_episode_count += 1

            episode_success = bool(dones[k])

            if episode_success:
                num_success += 1
                group_success_count += 1

            if record_episode_details:

                first_success_step = (
                    int(first_success_steps[k])
                    if (
                        episode_success
                        and first_success_steps[k]
                        is not None
                    )
                    else None
                )

                # 重要：
                # 当前并行环境每一步都继续给整组发送 action。
                # 因此 driver 实际执行步数等于该组停止步数，
                # 不能把它解释为“策略完成任务所需步数”。
                executed_steps = group_stop_step

                post_success_steps = (
                    int(
                        group_stop_step
                        - first_success_step
                    )
                    if first_success_step is not None
                    else 0
                )

                episode_records.append(
                    {
                        "episode_index": int(
                            episode_index
                        ),
                        "init_state_index": int(
                            indices[k]
                        ),
                        "group_index": int(
                            group_index
                        ),

                        "success": episode_success,

                        # 行为效率
                        "first_success_step": (
                            first_success_step
                        ),

                        # 实际评估开销
                        "executed_steps": int(
                            executed_steps
                        ),
                        "group_stop_step": int(
                            group_stop_step
                        ),
                        "post_success_steps": int(
                            post_success_steps
                        ),

                        # 上下文
                        "training_task": (
                            int(training_task_id)
                            if training_task_id
                            is not None
                            else None
                        ),
                        "evaluated_task": int(
                            task_id
                        ),
                        "epoch": (
                            int(evaluation_epoch)
                            if evaluation_epoch
                            is not None
                            else None
                        ),
                        "evaluation_stage": (
                            evaluation_stage
                        ),
                    }
                )

        if record_episode_details:
            group_records.append(
                {
                    "group_index": int(
                        group_index
                    ),
                    "episode_count": int(
                        valid_episode_count
                    ),
                    "success_count": int(
                        group_success_count
                    ),
                    "group_stop_step": int(
                        group_stop_step
                    ),
                }
            )

    timing["rollout_execution_time"] = (
        time.perf_counter()
        - rollout_execution_start_time
    )

    success_rate = (
        num_success
        / cfg.eval.n_eval
    )

    # ---------------- close environment ----------------
    environment_close_start_time = (
        time.perf_counter()
    )

    env.close()
    gc.collect()

    timing["environment_close_time"] = (
        time.perf_counter()
        - environment_close_start_time
    )

    timing["rollout_total_time"] = (
        time.perf_counter()
        - rollout_total_start_time
    )

    timing["success_rate"] = float(
        success_rate
    )

    # ============================================================
    # Policy latency statistics
    # ============================================================
    if timing["policy_calls"] > 0:

        average_policy_inference_time = (
            timing["policy_inference_time"]
            / timing["policy_calls"]
        )

        timing[
            "average_policy_inference_ms"
        ] = float(
            average_policy_inference_time
            * 1000.0
        )

        timing[
            "median_policy_inference_ms"
        ] = float(
            np.median(
                policy_inference_latency_ms
            )
        )

        timing[
            "p95_policy_inference_ms"
        ] = float(
            np.percentile(
                policy_inference_latency_ms,
                95,
            )
        )

        if average_policy_inference_time > 0:
            timing["policy_throughput"] = (
                timing["env_num"]
                / average_policy_inference_time
            )

        timing[
            "average_observation_preprocess_ms"
        ] = (
            timing[
                "observation_preprocess_time"
            ]
            / timing["policy_calls"]
            * 1000.0
        )

        timing[
            "average_environment_step_ms"
        ] = (
            timing[
                "environment_step_time"
            ]
            / timing["policy_calls"]
            * 1000.0
        )

    # ============================================================
    # Episode / group statistics
    # ============================================================
    if record_episode_details:

        episode_summary = (
            _summarize_episode_records(
                episode_records,
                group_records,
            )
        )

        timing[
            "episode_summary"
        ] = copy.deepcopy(
            episode_summary
        )

        algo._last_episode_records = (
            copy.deepcopy(
                episode_records
            )
        )

        algo._last_group_records = (
            copy.deepcopy(
                group_records
            )
        )

        algo._last_episode_summary = (
            copy.deepcopy(
                episode_summary
            )
        )

    else:
        # 防止上一次 final evaluation 的数据被误读
        algo._last_episode_records = []
        algo._last_group_records = []
        algo._last_episode_summary = {}

    # Store latest timing without changing return API.
    algo._last_rollout_timing = copy.deepcopy(
        timing
    )

    print(
        f"[timing][rollout][task {task_id}] "
        f"total={timing['rollout_total_time']:.3f}s | "
        f"environment_creation="
        f"{timing['environment_creation_time']:.3f}s | "
        f"reset="
        f"{timing['environment_reset_time']:.3f}s | "
        f"set_initial_state="
        f"{timing['set_initial_state_time']:.3f}s | "
        f"dummy_step="
        f"{timing['dummy_step_time']:.3f}s | "
        f"observation_preprocess="
        f"{timing['observation_preprocess_time']:.3f}s | "
        f"policy_inference="
        f"{timing['policy_inference_time']:.3f}s "
        f"(mean="
        f"{timing['average_policy_inference_ms']:.3f} "
        f"ms/batch, median="
        f"{timing['median_policy_inference_ms']:.3f}, "
        f"P95="
        f"{timing['p95_policy_inference_ms']:.3f}, "
        f"throughput="
        f"{timing['policy_throughput']:.2f} "
        f"env-actions/s) | "
        f"environment_step="
        f"{timing['environment_step_time']:.3f}s | "
        f"success={success_rate:.2f}",
        flush=True,
    )

    if record_episode_details:

        summary = algo._last_episode_summary

        print(
            f"[episode][task {task_id}] "
            f"success="
            f"{summary['success_count']}/"
            f"{summary['episode_count']} | "
            f"first_success_mean="
            f"{summary['mean_first_success_step_success_only']} | "
            f"first_success_median="
            f"{summary['median_first_success_step_success_only']} | "
            f"all_episode_executed_mean="
            f"{summary['mean_executed_steps_all_episodes']:.2f} | "
            f"group_stop_mean="
            f"{summary['mean_group_stop_step']:.2f} | "
            f"post_success_mean="
            f"{summary['mean_post_success_steps_success_only']:.2f} | "
            f"post_success_ratio="
            f"{summary['post_success_step_ratio']:.4f}",
            flush=True,
        )
    # PackNet: copy evaluation statistics back to original model
    # ============================================================
    if cfg.lifelong.algo == "PackNet":
        original_algo._last_rollout_timing = copy.deepcopy(
            algo._last_rollout_timing
        )

        original_algo._last_episode_records = copy.deepcopy(
            algo._last_episode_records
        )

        original_algo._last_group_records = copy.deepcopy(
            algo._last_group_records
        )

        original_algo._last_episode_summary = copy.deepcopy(
            algo._last_episode_summary
        )

        # Release the temporary evaluation model.
        del algo
    return success_rate



def _build_overall_final_episode_summary(final_details):
    """Aggregate final behavior statistics across all evaluated tasks."""
    all_episode_records = []
    all_group_records = []

    for task_data in final_details.values():
        all_episode_records.extend(
            task_data.get(
                "episode_records",
                [],
            )
        )
        all_group_records.extend(
            task_data.get(
                "group_records",
                [],
            )
        )

    if not all_episode_records:
        return {}

    return _summarize_episode_records(
        all_episode_records,
        all_group_records,
    )


def evaluate_success(
    cfg,
    algo,
    benchmark,
    task_ids,
    result_summary=None,
):
    """
    Evaluate success on requested tasks.

    Detailed per-episode statistics are automatically enabled only when the
    evaluation covers ALL benchmark tasks. For LIBERO-Spatial this means the
    final Task-9 evaluation over tasks 0..9.

    This keeps all periodic and intermediate evaluations unchanged.
    """
    all_rollouts_start_time = (
        time.perf_counter()
    )

    algo.eval()

    successes = []
    rollout_timings = []

    # Final complete evaluation:
    # Spatial has benchmark.n_tasks == 10.
    record_final_episode_details = (
        len(task_ids)
        == int(benchmark.n_tasks)
    )

    final_episode_evaluation = {}

    # The last seen manipulation task is the training stage.
    # For Spatial (task_group_size=1), final task_ids[-1] == 9.
    training_task_id = (
        int(task_ids[-1])
        if len(task_ids) > 0
        else None
    )

    for evaluated_task_id in task_ids:

        task_i = benchmark.get_task(
            evaluated_task_id
        )

        task_emb = benchmark.get_task_emb(
            evaluated_task_id
        )

        task_str = (
            f"k{task_ids[-1]}_p"
            f"{evaluated_task_id}"
        )

        curr_summary = (
            result_summary[task_str]
            if result_summary is not None
            else None
        )

        success_rate = (
            evaluate_one_task_success(
                cfg=cfg,
                algo=algo,
                task=task_i,
                task_emb=task_emb,
                task_id=evaluated_task_id,
                sim_states=curr_summary,
                task_str=task_str,

                load_tail_task_checkpoint=True,

                record_episode_details=(
                    record_final_episode_details
                ),
                training_task_id=(
                    training_task_id
                ),
                evaluation_epoch=(
                    int(cfg.train.n_epochs)
                    if record_final_episode_details
                    else None
                ),
                evaluation_stage=(
                    "final"
                    if record_final_episode_details
                    else "intermediate_final"
                ),
                
            )
        )

        successes.append(
            success_rate
        )

        rollout_timing = (
            copy.deepcopy(
                getattr(
                    algo,
                    "_last_rollout_timing",
                    {},
                )
            )
        )

        rollout_timings.append(
            rollout_timing
        )

        if record_final_episode_details:

            final_episode_evaluation[
                f"task_{evaluated_task_id}"
            ] = {
                "success_rate": float(
                    success_rate
                ),
                "episode_summary": (
                    copy.deepcopy(
                        getattr(
                            algo,
                            "_last_episode_summary",
                            {},
                        )
                    )
                ),
                "episode_records": (
                    copy.deepcopy(
                        getattr(
                            algo,
                            "_last_episode_records",
                            [],
                        )
                    )
                ),
                "group_records": (
                    copy.deepcopy(
                        getattr(
                            algo,
                            "_last_group_records",
                            [],
                        )
                    )
                ),
                "rollout_timing": (
                    rollout_timing
                ),
            }

    algo._last_evaluate_success_timings = (
        rollout_timings
    )

    algo._last_evaluate_success_total_time = (
        time.perf_counter()
        - all_rollouts_start_time
    )

    print(
        f"[timing][final_rollout] "
        f"tasks={list(task_ids)} | "
        f"total="
        f"{algo._last_evaluate_success_total_time:.3f}s",
        flush=True,
    )

    # ============================================================
    # Save detailed final 10-task evaluation automatically
    # ============================================================
    if record_final_episode_details:

        overall_summary = (
            _build_overall_final_episode_summary(
                final_episode_evaluation
            )
        )

        final_output = {
            "training_task": training_task_id,
            "evaluated_tasks": [
                int(x) for x in task_ids
            ],
            "n_eval_per_task": int(
                cfg.eval.n_eval
            ),
            "env_num": int(
                min(
                    cfg.eval.num_procs,
                    cfg.eval.n_eval,
                )
                if cfg.eval.use_mp
                else 1
            ),
            "max_steps": int(
                cfg.eval.max_steps
            ),
            "total_final_rollout_time": float(
                algo._last_evaluate_success_total_time
            ),
            "overall_summary": overall_summary,
            "per_task": final_episode_evaluation,
        }

        algo._last_final_episode_evaluation = (
            copy.deepcopy(
                final_output
            )
        )

        final_result_path = os.path.join(
            cfg.experiment_dir,
            "final_episode_evaluation.pt",
        )

        torch.save(
            final_output,
            final_result_path,
        )

        print(
            "[info] saved final episode evaluation: "
            f"{final_result_path}",
            flush=True,
        )

        if overall_summary:
            print(
                "[episode][all final tasks] "
                f"success="
                f"{overall_summary['success_count']}/"
                f"{overall_summary['episode_count']} | "
                f"first_success_mean="
                f"{overall_summary['mean_first_success_step_success_only']} | "
                f"executed_steps_mean="
                f"{overall_summary['mean_executed_steps_all_episodes']:.2f} | "
                f"group_stop_mean="
                f"{overall_summary['mean_group_stop_step']:.2f}",
                flush=True,
            )

    return np.array(
        successes
    )



def evaluate_multitask_training_success(cfg, algo, benchmark, task_ids, ckpt_epoch=10):
    """
    Evaluate the success rate for all task in task_ids.
    """
    algo.eval()
    successes = []
    for i in task_ids:
        task_i = benchmark.get_task(i)
        task_emb = benchmark.get_task_emb(i)
        success_rate = evaluate_one_task_success(cfg, algo, task_i, task_emb, i)
        successes.append(success_rate)
        # np.save(f"/public/home/group_luoping/leiyuheng/experiments/pretraining/chunkonly_frozen/clip_base_libero90/seed_300/success_rate_ckpt_{ckpt_epoch}_{benchmark.name}_task_{i}.npy", np.array([success_rate]))
    return np.array(successes)


@torch.no_grad()
def evaluate_loss(cfg, algo, benchmark, datasets):
    """Evaluate loss and record total/per-task timing without changing the return type."""
    original_algo = algo
    all_loss_evaluations_start_time = time.perf_counter()
    algo.eval()
    losses = []
    per_task_timings = []

    for i, dataset in enumerate(datasets):
        task_loss_evaluation_start_time = time.perf_counter()
        # algo.policy.frozen_language_emb = None
        original_algo.policy.frozen_language_emb = None

        tail_checkpoint_load_time = 0.0

        # if cfg.lifelong.algo == "PackNet":
        #     algo = algo.get_eval_algo(task_id=i)
        # elif cfg.lifelong.algo == "TAIL":
        #             tail_checkpoint_load_time = _load_tail_task_checkpoint(cfg, algo, i)
        if cfg.lifelong.algo == "PackNet":
            eval_algo = original_algo.get_eval_algo(task_id=i)

        elif cfg.lifelong.algo == "TAIL":
            tail_checkpoint_load_time = _load_tail_task_checkpoint(cfg, original_algo, i)
            eval_algo = original_algo

        else:
            eval_algo = original_algo
        

        multiprocessing.set_start_method("fork", force=True)
        dataloader_setup_start_time = time.perf_counter()
        dataloader = DataLoader(
            dataset,
            batch_size=cfg.eval.batch_size,
            num_workers=cfg.eval.num_workers,
            shuffle=False,
            persistent_workers=True,
        )
        dataloader_setup_time = time.perf_counter() - dataloader_setup_start_time

        test_loss = 0.0
        data_loading_time = 0.0
        loss_compute_time = 0.0
        data_loading_start_time = time.perf_counter()

        with torch.no_grad():
            with amp.autocast('cuda', dtype=torch.float16):
                for data in dataloader:
                    data_ready = time.perf_counter()
                    data_loading_time += data_ready - data_loading_start_time

                    _cuda_sync()
                    loss_compute_start_time = time.perf_counter()
                    data = TensorUtils.map_tensor(
                        data, lambda x: safe_device(x, device=cfg.device)
                    )
                    loss = eval_algo.policy.compute_loss(data)
                    _cuda_sync()
                    loss_compute_time += time.perf_counter() - loss_compute_start_time

                    test_loss += loss.item()
                    data_loading_start_time = time.perf_counter()

        test_loss /= len(dataloader)
        losses.append(test_loss)
        task_loss_evaluation_time = time.perf_counter() - task_loss_evaluation_start_time
        per_task_timings.append({
            "task_id": int(i),
            "num_batches": int(len(dataloader)),
            "dataloader_setup_time": float(dataloader_setup_time),
            "data_loading_time": float(data_loading_time),
            "loss_compute_time": float(loss_compute_time),
            "task_loss_evaluation_time": float(task_loss_evaluation_time),
            "loss": float(test_loss),
            "tail_checkpoint_load_time": tail_checkpoint_load_time,
        })
        print(
            f"[timing][eval_loss][task {i}] total={task_loss_evaluation_time:.3f}s | "
            f"data_loading={data_loading_time:.3f}s | loss_compute={loss_compute_time:.3f}s | "
            f"loss={test_loss:.5f}",
            flush=True,
        )

        if cfg.lifelong.algo == "PackNet":
            del eval_algo            
        
    # algo._last_evaluate_loss_timing = {
    #     "all_loss_evaluations_time": float(time.perf_counter() - all_loss_evaluations_start_time),
    #     "per_task": per_task_timings,
    # }
    original_algo._last_evaluate_loss_timing = {
        "all_loss_evaluations_time": float(time.perf_counter() - all_loss_evaluations_start_time),
        "per_task": per_task_timings,
    }
    print(
        f"[timing][final_eval_loss] "
        f"total={original_algo._last_evaluate_loss_timing['all_loss_evaluations_time']:.3f}s",
        flush=True,
    )
    return np.array(losses)

from libero.lifelong.gpu_memory_guard import rollout_vram_guard

evaluate_one_task_success = rollout_vram_guard(evaluate_one_task_success)
evaluate_success = rollout_vram_guard(evaluate_success)