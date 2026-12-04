import os

# Avoid tokenizer worker noise during multiprocessing rollout.
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import pprint
import sys
import time
from pathlib import Path

import hydra
import numpy as np
import torch
import yaml
from easydict import EasyDict
from omegaconf import OmegaConf

from libero.libero import get_libero_path
from libero.libero.benchmark import get_benchmark
from libero.lifelong.algos import get_algo_class
from libero.lifelong.datasets import get_dataset
from libero.lifelong.metric import evaluate_success
from libero.lifelong.utils import (
    control_seed,
    get_task_embs,
    safe_device,
    torch_load_model,
)


def load_shape_meta_for_policy(cfg, benchmark):
    """
    DMPEL policy construction needs cfg.shape_meta.

    Evaluation-only does not train and does not build all 10 training datasets.
    We load only task 0's dataset metadata so that the policy input shapes are
    constructed exactly as in the original main.py.
    """
    dataset_path = os.path.join(
        cfg.folder,
        benchmark.get_task_demonstration(0),
    )

    common_kwargs = dict(
        dataset_path=dataset_path,
        obs_modality=cfg.data.obs.modality,
        initialize_obs_utils=True,
        seq_len=cfg.data.seq_len,
    )

    try:
        _, shape_meta = get_dataset(
            **common_kwargs,
            demos=range(cfg.data.n_demos_per_task),
        )

    except TypeError as error:
        # Compatibility with the robomimic SequenceDataset version used by
        # this project, where downstream SequenceDataset may not accept
        # demos=...
        if "demos" not in str(error):
            raise

        print(
            "[warning] dataset loader rejected demos=...; "
            "retrying without demos because evaluation-only only needs shape_meta.",
            flush=True,
        )

        _, shape_meta = get_dataset(
            **common_kwargs,
        )

    return shape_meta


def prepare_benchmark(cfg):
    """
    Build LIBERO benchmark and task-language embeddings.

    No behavior-cloning training dataset is constructed here.
    """
    cfg.folder = cfg.folder or get_libero_path("datasets")
    cfg.bddl_folder = (
        cfg.bddl_folder
        or get_libero_path("bddl_files")
    )
    cfg.init_states_folder = (
        cfg.init_states_folder
        or get_libero_path("init_states")
    )

    benchmark = get_benchmark(
        cfg.benchmark_name
    )(cfg.data.task_order_index)

    descriptions = [
        benchmark.get_task(task_id).language
        for task_id in range(benchmark.n_tasks)
    ]

    task_embs = get_task_embs(
        cfg,
        descriptions,
    )

    benchmark.set_task_embs(
        task_embs
    )

    cfg.shape_meta = load_shape_meta_for_policy(
        cfg,
        benchmark,
    )

    return benchmark


def initialize_dmpel(cfg, benchmark, output_dir):
    """
    Reproduce the original DMPEL initialization order:

      1. construct DMPEL
      2. load LIBERO-90 pretrained checkpoint
      3. init_moe_policy()
      4. move to GPU

    No optimizer, scheduler, backward, or learn_one_task() is called.
    """
    if cfg.use_ddp:
        raise ValueError(
            "eval_dmpel.py is intentionally single-GPU. "
            "Please set use_ddp=false."
        )

    if str(cfg.lifelong.algo).lower() != "dmpel":
        raise ValueError(
            f"Expected DMPEL, got cfg.lifelong.algo={cfg.lifelong.algo}"
        )

    if cfg.data.task_group_size != 1:
        raise ValueError(
            "This evaluation-only script assumes task_group_size=1."
        )

    cfg.experiment_dir = str(
        output_dir
    )

    n_tasks = (
        benchmark.n_tasks
        // cfg.data.task_group_size
    )

    algo = get_algo_class(
        cfg.lifelong.algo
    )(
        n_tasks,
        cfg,
    )

    if cfg.pretrain_model_path == "":
        raise ValueError(
            "pretrain_model_path is empty. "
            "DMPEL evaluation must start from the same LIBERO-90 pretrained model."
        )

    print(
        f"[eval-only] loading pretrained model:\n"
        f"  {cfg.pretrain_model_path}",
        flush=True,
    )

    pretrained_state = torch_load_model(
        cfg.pretrain_model_path
    )[0]

    pretrained_message = (
        algo.policy.load_state_dict(
            pretrained_state,
            strict=False,
        )
    )

    print(
        f"[eval-only] pretrained load: "
        f"missing={len(pretrained_message.missing_keys)}, "
        f"unexpected={len(pretrained_message.unexpected_keys)}",
        flush=True,
    )

    # Same order as the original main.py:
    # load pretrained backbone first, then create the DMPEL MoE structure.
    algo.policy.init_moe_policy()

    algo = safe_device(
        algo,
        cfg.device,
    )

    return algo


def restore_continual_checkpoints(
    cfg,
    algo,
    checkpoint_dir,
    checkpoint_task_id,
):
    """
    Reconstruct DMPEL Task0 -> TaskN without training.

    DMPEL task checkpoints were saved with learnable_only=True. Therefore a
    task9 checkpoint must NOT be treated as a complete standalone model.

    We reproduce the continual structure:
        add Task0 expert -> load task0
        add Task1 expert -> load task1
        ...
        add TaskN expert -> load taskN

    Once a task's expert is loaded, the next add_new_and_freeze_previous()
    freezes the previous expert just like normal continual training.
    """
    checkpoint_dir = Path(
        checkpoint_dir
    )

    if not checkpoint_dir.exists():
        raise FileNotFoundError(
            f"checkpoint directory does not exist: {checkpoint_dir}"
        )

    print(
        "\n============================================================\n"
        "[eval-only] reconstructing DMPEL continual model\n"
        f"[eval-only] checkpoint_dir     = {checkpoint_dir}\n"
        f"[eval-only] checkpoint_task_id = {checkpoint_task_id}\n"
        "============================================================",
        flush=True,
    )

    restore_report = []

    for task_id in range(
        checkpoint_task_id + 1
    ):
        checkpoint_path = (
            checkpoint_dir
            / f"task{task_id}_model.pth"
        )

        if not checkpoint_path.exists():
            raise FileNotFoundError(
                f"missing checkpoint: {checkpoint_path}"
            )

        # Mimic DMPEL.learn_one_task() ordering without creating optimizer
        # or running any training.
        algo.current_task = task_id

        algo.policy.add_new_and_freeze_previous(
            cfg.policy.ll_expert_per_task
        )

        checkpoint_state = torch_load_model(
            str(checkpoint_path)
        )[0]

        load_message = (
            algo.policy.load_state_dict(
                checkpoint_state,
                strict=False,
            )
        )

        report = {
            "task_id": int(task_id),
            "checkpoint_path": str(
                checkpoint_path
            ),
            "checkpoint_key_count": int(
                len(checkpoint_state)
            ),
            "missing_key_count": int(
                len(
                    load_message.missing_keys
                )
            ),
            "unexpected_key_count": int(
                len(
                    load_message.unexpected_keys
                )
            ),
            "missing_keys": list(
                load_message.missing_keys
            ),
            "unexpected_keys": list(
                load_message.unexpected_keys
            ),
        }

        restore_report.append(
            report
        )

        print(
            f"[eval-only][restore task {task_id}] "
            f"checkpoint_keys={report['checkpoint_key_count']} | "
            f"missing={report['missing_key_count']} | "
            f"unexpected={report['unexpected_key_count']}",
            flush=True,
        )

        if report[
            "unexpected_key_count"
        ] > 0:
            print(
                "[warning] unexpected keys (first 10): "
                + str(
                    report[
                        "unexpected_keys"
                    ][:10]
                ),
                flush=True,
            )

    algo.current_task = int(
        checkpoint_task_id
    )

    algo.eval()

    return restore_report


@hydra.main(
    config_path="../../configs",
    config_name="config",
    version_base=None,
)
def main(hydra_cfg):
    """
    Evaluation-only entry point.

    This file NEVER calls:
      - algo.learn_one_task()
      - optimizer.step()
      - backward()
      - attention collection
      - attention recall

    It only reconstructs an existing DMPEL checkpoint and runs rollout.
    """
    yaml_config = OmegaConf.to_yaml(
        hydra_cfg
    )

    cfg = EasyDict(
        yaml.safe_load(
            yaml_config
        )
    )

    pprint.PrettyPrinter(
        indent=2
    ).pprint(cfg)

    control_seed(
        cfg.seed
    )

    # ------------------------------------------------------------
    # Evaluation-only custom arguments supplied by eval_dmpel.sh.
    # These are top-level Hydra additions, e.g.
    # +eval_checkpoint_dir=...
    # ------------------------------------------------------------
    if not hasattr(
        cfg,
        "eval_checkpoint_dir",
    ):
        raise ValueError(
            "Missing +eval_checkpoint_dir=..."
        )

    checkpoint_dir = Path(
        cfg.eval_checkpoint_dir
    )

    checkpoint_task_id = int(
        getattr(
            cfg,
            "eval_checkpoint_task_id",
            9,
        )
    )

    output_dir = Path(
        getattr(
            cfg,
            "eval_output_dir",
            str(
                checkpoint_dir
                / "eval_only_task9"
            ),
        )
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print(
        "\n============================================================\n"
        "[eval-only] DMPEL evaluation-only\n"
        f"[eval-only] checkpoint_dir = {checkpoint_dir}\n"
        f"[eval-only] output_dir     = {output_dir}\n"
        f"[eval-only] n_eval         = {cfg.eval.n_eval}\n"
        f"[eval-only] num_procs      = {cfg.eval.num_procs}\n"
        f"[eval-only] max_steps      = {cfg.eval.max_steps}\n"
        "============================================================",
        flush=True,
    )

    # Build benchmark + task embeddings + shape metadata.
    benchmark = prepare_benchmark(
        cfg
    )

    if checkpoint_task_id >= benchmark.n_tasks:
        raise ValueError(
            f"checkpoint_task_id={checkpoint_task_id}, "
            f"but benchmark only has {benchmark.n_tasks} tasks."
        )

    # Initialize pretrained DMPEL model, but do NOT train.
    algo = initialize_dmpel(
        cfg,
        benchmark,
        output_dir,
    )

    # Reconstruct Task0 -> Task9 checkpoint state.
    restore_report = (
        restore_continual_checkpoints(
            cfg=cfg,
            algo=algo,
            checkpoint_dir=checkpoint_dir,
            checkpoint_task_id=checkpoint_task_id,
        )
    )

    # Evaluate every task learned by the recovered model.
    # For Spatial checkpoint_task_id=9 => tasks 0..9.
    evaluated_task_ids = list(
        range(
            checkpoint_task_id + 1
        )
    )

    print(
        "\n============================================================\n"
        "[eval-only] starting rollout evaluation\n"
        f"[eval-only] tasks = {evaluated_task_ids}\n"
        "============================================================",
        flush=True,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    evaluation_start_time = (
        time.perf_counter()
    )

    success_rates = evaluate_success(
        cfg=cfg,
        algo=algo,
        benchmark=benchmark,
        task_ids=evaluated_task_ids,
        result_summary=None,
    )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    evaluation_total_time = (
        time.perf_counter()
        - evaluation_start_time
    )

    # evaluate_success() stores detailed data on algo and metric.py also
    # writes final_episode_evaluation.pt when all benchmark tasks are run.
    final_episode_evaluation = getattr(
        algo,
        "_last_final_episode_evaluation",
        {},
    )

    result = {
        "mode": "evaluation_only",
        "method": "DMPEL",
        "seed": int(cfg.seed),
        "benchmark_name": str(
            cfg.benchmark_name
        ),
        "checkpoint_dir": str(
            checkpoint_dir
        ),
        "checkpoint_task_id": int(
            checkpoint_task_id
        ),
        "evaluated_task_ids": [
            int(x)
            for x in evaluated_task_ids
        ],
        "success_rates": (
            np.asarray(
                success_rates,
                dtype=np.float64,
            )
        ),
        "mean_success_rate": float(
            np.mean(
                success_rates
            )
        ),
        "evaluation_total_time": float(
            evaluation_total_time
        ),
        "restore_report": restore_report,
        "final_episode_evaluation": (
            final_episode_evaluation
        ),
    }

    result_path = (
        output_dir
        / "eval_only_result.pt"
    )

    torch.save(
        result,
        result_path,
    )

    print(
        "\n============================================================\n"
        "[eval-only] RESULTS\n"
        "============================================================",
        flush=True,
    )

    for task_id, success_rate in zip(
        evaluated_task_ids,
        success_rates,
    ):
        print(
            f"Task {task_id:2d}: "
            f"success_rate="
            f"{float(success_rate):.4f}",
            flush=True,
        )

    print(
        f"[eval-only] mean success rate = "
        f"{float(np.mean(success_rates)):.4f}",
        flush=True,
    )

    print(
        f"[eval-only] total rollout wall time = "
        f"{evaluation_total_time:.3f}s",
        flush=True,
    )

    print(
        f"[eval-only] result saved to:\n"
        f"  {result_path}",
        flush=True,
    )

    final_episode_path = (
        output_dir
        / "final_episode_evaluation.pt"
    )

    if final_episode_path.exists():
        print(
            f"[eval-only] per-episode result saved to:\n"
            f"  {final_episode_path}",
            flush=True,
        )
    else:
        print(
            "[warning] final_episode_evaluation.pt was not created. "
            "This is expected only if evaluated_task_ids does not cover "
            "the complete benchmark.",
            flush=True,
        )


if __name__ == "__main__":
    main()
