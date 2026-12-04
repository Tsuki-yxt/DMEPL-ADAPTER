#!/usr/bin/env python3
"""Evaluation-only DMPEL / SeqFT stage profiler for LIBERO-Spatial.

Place at:  DMPEL/libero/lifelong/algos/profile_policy_modules.py
Runs with: python libero/lifelong/algos/profile_policy_modules.py ...
Config is ../../configs relative to this file. No training or MuJoCo is used.
"""
import csv
import json
import os
import time
from collections import defaultdict
from pathlib import Path

os.environ["TOKENIZERS_PARALLELISM"] = "false"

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
from libero.lifelong.utils import (
    control_seed, get_task_embs, safe_device, torch_load_model,
)


def sync_cuda():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def build_policy_and_data(cfg, method, task_id, batch_size, output_dir):
    """Restore final trained checkpoint; build fixed real demonstration observations.

    The demonstration frames are used ONLY for inference, not training.
    """
    cfg.folder = cfg.folder or get_libero_path("datasets")
    cfg.bddl_folder = cfg.bddl_folder or get_libero_path("bddl_files")
    cfg.init_states_folder = cfg.init_states_folder or get_libero_path("init_states")
    cfg.experiment_dir = str(output_dir)

    benchmark = get_benchmark(cfg.benchmark_name)(cfg.data.task_order_index)
    if task_id >= benchmark.n_tasks or task_id < 0:
        raise ValueError("profile_task_id outside benchmark task range")
    descriptions = [benchmark.get_task(i).language for i in range(benchmark.n_tasks)]
    benchmark.set_task_embs(get_task_embs(cfg, descriptions))

    # Same offline demonstration data source as official training; seq_len=1
    # because get_action() adds the time dimension itself.
    ds, shape_meta = get_dataset(
        dataset_path=os.path.join(cfg.folder, benchmark.get_task_demonstration(task_id)),
        obs_modality=cfg.data.obs.modality,
        initialize_obs_utils=True,
        seq_len=1,
        demos=range(cfg.data.n_demos_per_task),
    )
    cfg.shape_meta = shape_meta
    samples = [ds[min((i * 11), len(ds) - 1)] for i in range(batch_size)]
    data = {"obs": {}}
    for key in shape_meta["all_obs_keys"]:
        # A SequenceDataset sample is [1, C, H, W] for images and [1,D]
        # for proprio. get_action() expects [B,C,H,W] or [B,D].
        data["obs"][key] = torch.stack([
            torch.as_tensor(s["obs"][key])[0].float() for s in samples
        ], dim=0).to(cfg.device)

    task_emb = benchmark.get_task_emb(task_id)
    fmt = cfg.text_tokens_or_embeddings
    if fmt == "tokens":
        data["task_emb"] = {
            k: v.unsqueeze(0).repeat(batch_size, 1).to(cfg.device)
            for k, v in task_emb.items()
        }
    elif fmt == "embeddings":
        data["task_emb"] = task_emb.unsqueeze(0).repeat(batch_size, 1).to(cfg.device)
    elif fmt == "hidden_states":
        data["task_emb"] = task_emb.unsqueeze(0).repeat(batch_size, 1, 1).to(cfg.device)
    else:
        raise ValueError("Unsupported text_tokens_or_embeddings: " + str(fmt))

    print("[input] fixed demonstration observations (no MuJoCo):")
    for k, tensor in data["obs"].items():
        print("  obs.%s: %s, %s" % (k, tuple(tensor.shape), str(tensor.dtype)))
    print("  task_emb format:", fmt)

    n_tasks = benchmark.n_tasks // cfg.data.task_group_size
    algo = get_algo_class(cfg.lifelong.algo)(n_tasks, cfg)
    pretrained = torch_load_model(cfg.pretrain_model_path)[0]
    msg = algo.policy.load_state_dict(pretrained, strict=False)
    print("[restore] LIBERO90 pretrained missing=%d unexpected=%d" %
          (len(msg.missing_keys), len(msg.unexpected_keys)))
    if len(msg.unexpected_keys) > 0:
        raise RuntimeError("Unexpected pretrained checkpoint keys")

    if method == "dmpel":
        algo.policy.init_moe_policy()
        algo = safe_device(algo, cfg.device)
        checkpoint_dir = Path(cfg.profile_checkpoint_dir)
        for i in range(int(cfg.profile_checkpoint_task_id) + 1):
            checkpoint_path = checkpoint_dir / ("task%d_model.pth" % i)
            if not checkpoint_path.is_file():
                raise FileNotFoundError(str(checkpoint_path))
            algo.current_task = i
            algo.policy.add_new_and_freeze_previous(cfg.policy.ll_expert_per_task)
            state = torch_load_model(str(checkpoint_path))[0]
            msg = algo.policy.load_state_dict(state, strict=False)
            print("[restore] DMPEL task%d keys=%d missing=%d unexpected=%d" %
                  (i, len(state), len(msg.missing_keys), len(msg.unexpected_keys)))
            if msg.unexpected_keys:
                raise RuntimeError("DMPEL checkpoint has unexpected keys at task%d" % i)
        algo.current_task = int(cfg.profile_checkpoint_task_id)
        origin = str(checkpoint_dir)
    elif method == "seqft":
        algo = safe_device(algo, cfg.device)
        checkpoint_path = Path(cfg.profile_checkpoint_path)
        if not checkpoint_path.is_file():
            raise FileNotFoundError(str(checkpoint_path))
        state = torch_load_model(str(checkpoint_path))[0]
        msg = algo.policy.load_state_dict(state, strict=False)
        print("[restore] SeqFT task9 keys=%d missing=%d unexpected=%d" %
              (len(state), len(msg.missing_keys), len(msg.unexpected_keys)))
        if msg.unexpected_keys:
            raise RuntimeError("SeqFT checkpoint has unexpected keys")
        algo.current_task = int(cfg.profile_checkpoint_task_id)
        origin = str(checkpoint_path)
    else:
        raise ValueError("profile_method must be dmpel or seqft")

    algo.eval()
    return algo.policy, data, origin


def summary_ms(values):
    if not values:
        return {"n": 0, "mean_ms": None, "median_ms": None,
                "p95_ms": None, "std_ms": None}
    a = np.asarray(values, dtype=np.float64)
    return {
        "n": int(a.size),
        "mean_ms": round(float(a.mean()), 4),
        "median_ms": round(float(np.median(a)), 4),
        "p95_ms": round(float(np.percentile(a, 95)), 4),
        "std_ms": round(float(a.std()), 4),
    }


def group_lora_location(name):
    if name.startswith("image_encoder_spatial"):
        return "lora_in_vision"
    if name.startswith("language_encoder_spatial"):
        return "lora_in_language"
    if name.startswith("temporal_transformer"):
        return "lora_in_transformer"
    if name.startswith("extra_encoder"):
        return "lora_in_proprio"
    if name.startswith("fusion_module"):
        return "lora_in_fusion"
    if name.startswith("policy_head"):
        return "lora_in_action_head"
    return "lora_other"


class EventProbe:
    """CUDA stream-event instrumentation; NO synchronization inside stage.

    Parent and child intervals overlap; DO NOT sum them as if exclusive.
    Captures complete wrapped call (base matrix op + LoRA), NOT LoRA-only FLOPs.
    """
    def __init__(self):
        self.patches = []
        self.events = []
        self.step_idx = -1
        self.route_step = False

    def wrap(self, obj, attr, label):
        if not hasattr(obj, attr):
            return False
        original = getattr(obj, attr)
        if not callable(original):
            return False
        def timed(*args, **kwargs):
            start = torch.cuda.Event(enable_timing=True)
            stop = torch.cuda.Event(enable_timing=True)
            start.record()
            cpu_start = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                cpu_elapsed_ms = (time.perf_counter() - cpu_start) * 1000.0
                stop.record()
                self.events.append((label, self.step_idx,
                                    self.route_step, start, stop, cpu_elapsed_ms))
        setattr(obj, attr, timed)
        self.patches.append((obj, attr, original))
        return True

    def core(self, policy):
        for attr in ["preprocess_input", "context_encode", "infer_lora",
                     "spatial_encode", "temporal_encode"]:
            self.wrap(policy, attr, attr)
        if hasattr(policy, "image_encoder_spatial"):
            for method in ["first_forward_frozen", "second_forward_lora", "forward"]:
                self.wrap(policy.image_encoder_spatial, method, "vision_" + method)
        if hasattr(policy, "language_encoder_spatial"):
            self.wrap(policy.language_encoder_spatial, "forward", "language_encoder_forward")
        if hasattr(policy, "moe_router"):
            self.wrap(policy.moe_router, "forward", "moe_router_forward")
        if hasattr(policy, "extra_encoder"):
            self.wrap(policy.extra_encoder, "forward", "proprio_encoder_forward")
        if hasattr(policy, "fusion_module"):
            self.wrap(policy.fusion_module, "forward", "fusion_forward")
        if hasattr(policy, "temporal_transformer"):
            self.wrap(policy.temporal_transformer, "forward", "temporal_transformer_forward")
        if hasattr(policy, "policy_head"):
            self.wrap(policy.policy_head, "forward", "policy_head_forward")

    def lora(self, policy):
        total = 0
        for name, module in policy.named_modules():
            if module.__class__.__name__ in ("MoELoRA", "MoELoRAqkv"):
                if self.wrap(module, "forward", group_lora_location(name)):
                    total += 1
        print("[profile] instrumented MoE-LoRA modules:", total)
        return total

    def close(self):
        for obj, attr, original in reversed(self.patches):
            setattr(obj, attr, original)
        self.patches = []

    def results(self, n_steps):
        sync_cuda()
        values = defaultdict(list)
        per_step = defaultdict(lambda: defaultdict(float))
        counts = defaultdict(int)
        cpu_values = defaultdict(list)
        for label, idx, route, start, stop, cpu_elapsed_ms in self.events:
            ms = float(start.elapsed_time(stop))
            values[(label, route)].append(ms)
            cpu_values[label].append(cpu_elapsed_ms)
            per_step[(label, route)][idx] += ms
            counts[label] += 1

        report = {}
        for label in sorted(counts):
            all_values = values[(label, True)] + values[(label, False)]
            route_values = values[(label, True)]
            skip_values = values[(label, False)]
            report[label] = {
                "calls": int(counts[label]),
                "per_invocation": summary_ms(all_values),
                "cpu_enqueue_wall_per_invocation": summary_ms(cpu_values[label]),
                "route_steps": summary_ms(list(v for (lab, r), d in per_step.items()
                                               if lab == label and r for v in d.values())),
                "non_route_steps": summary_ms(list(v for (lab, r), d in per_step.items()
                                                   if lab == label and not r for v in d.values())),
                "average_summed_ms_per_get_action": round(sum(all_values) / n_steps, 4),
                "calls_on_route_steps": len(route_values),
                "calls_on_non_route_steps": len(skip_values),
            }
        return report


def measure(policy, data, warmup, iterations, mode):
    """Warm first, measure steady-state without environment or input-transfer cost."""
    policy.reset()
    with torch.no_grad():
        for _ in range(warmup):
            policy.get_action(data)
    sync_cuda()

    probe = None
    if mode != "baseline":
        probe = EventProbe()
        if mode == "core":
            probe.core(policy)
        elif mode == "lora":
            n = probe.lora(policy)
            if n == 0:
                return {"mode": mode, "not_applicable": True}
        else:
            raise ValueError(mode)

    wall_times = []
    wall_route = []
    wall_no_route = []
    route_steps = 0
    try:
        with torch.no_grad():
            for i in range(iterations):
                route = (
                    hasattr(policy, "infer_flag") and hasattr(policy, "infer_interval")
                    and policy.infer_flag % policy.infer_interval == 0
                )
                route_steps += int(route)
                if probe is not None:
                    probe.step_idx = i
                    probe.route_step = bool(route)
                sync_cuda()
                start = time.perf_counter()
                policy.get_action(data)
                sync_cuda()
                elapsed_ms = (time.perf_counter() - start) * 1000.
                wall_times.append(elapsed_ms)
                if route:
                    wall_route.append(elapsed_ms)
                else:
                    wall_no_route.append(elapsed_ms)
    finally:
        if probe is not None:
            probe.close()

    result = {
        "mode": mode,
        "iterations": int(iterations),
        "route_steps": int(route_steps),
        "non_route_steps": int(iterations - route_steps),
        "full_get_action_wall": summary_ms(wall_times),
        "full_get_action_wall_route_step": summary_ms(wall_route),
        "full_get_action_wall_non_route_step": summary_ms(wall_no_route),
    }
    if probe is not None:
        result["stages"] = probe.results(iterations)
    return result


def write_tables(output_dir, results):
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(str(output_dir / "profile_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    with open(str(output_dir / "profile_stage_times.csv"), "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["method", "batch", "pass", "stage", "calls", "mean_ms_per_stage_call",
                         "median_ms", "p95_ms", "mean_summed_ms_per_get_action",
                         "route_step_mean_ms", "non_route_step_mean_ms",
                         "cpu_enqueue_wall_mean_ms_per_invocation"])
        for record in results["passes"]:
            for name, d in record.get("stages", {}).items():
                s = d["per_invocation"]
                writer.writerow([
                    results["method"], results["batch_size"], record["mode"], name,
                    d["calls"], s["mean_ms"], s["median_ms"], s["p95_ms"],
                    d["average_summed_ms_per_get_action"],
                    d["route_steps"]["mean_ms"], d["non_route_steps"]["mean_ms"],
                    d["cpu_enqueue_wall_per_invocation"]["mean_ms"],
                ])


@hydra.main(config_path="../../configs", config_name="config", version_base=None)
def main(hydra_cfg):
    cfg = EasyDict(yaml.safe_load(OmegaConf.to_yaml(hydra_cfg)))
    control_seed(cfg.seed)
    if cfg.use_ddp:
        raise ValueError("Set use_ddp=false")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for module GPU-event profiling")
    method = str(cfg.profile_method).lower()
    if method not in ("dmpel", "seqft"):
        raise ValueError("profile_method must be dmpel or seqft")
    if (method == "dmpel") != (str(cfg.lifelong.algo).lower() == "dmpel"):
        raise ValueError("Check lifelong= setting matches profile_method")
    b = int(cfg.profile_batch_size)
    warmup = int(cfg.profile_warmup)
    iters = int(cfg.profile_iters)
    detail_iters = int(cfg.profile_detail_iters)
    task_id = int(cfg.profile_task_id)
    if min(b, warmup, iters, detail_iters) < 1:
        raise ValueError("batch, warmup, iterations must all be >= 1")
    out_dir = Path(cfg.profile_output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    policy, data, source = build_policy_and_data(cfg, method, task_id, b, out_dir)
    print("\n[profile] method=%s batch=%d task=%d checkpoint=%s" % (method, b, task_id, source), flush=True)
    print("[profile] no learn_one_task, no MuJoCo, no env.step, no backward")

    passes = [measure(policy, data, warmup, iters, "baseline"),
              measure(policy, data, warmup, detail_iters, "core")]
    if method == "dmpel":
        passes.append(measure(policy, data, warmup, detail_iters, "lora"))

    results = {
        "method": method, "batch_size": b, "profile_task_id": task_id,
        "checkpoint": source, "seed": int(cfg.seed),
        "warmup_calls_before_each_pass": warmup,
        "infer_interval": int(policy.infer_interval) if hasattr(policy, "infer_interval") else None,
        "cuda_device": torch.cuda.get_device_name(),
        "notes": [
            "Baseline: synchronized wall time of complete get_action(), including GPU->CPU action conversion.",
            "Core and LoRA passes use CUDA event time on instrumented method calls; nested intervals overlap.",
            "MoELoRA event times contain base linear plus expert operations, NOT expert-only overhead.",
            "Method hooks record method calls, including direct .forward() and first_forward_frozen() calls.",
            "A single fixed, real HDF5 demonstration input is reused. Time is steady-state, not rollout.",
            "Events/hook overhead can perturb diagnostic passes; baseline is uninstrumented reference.",
            "cpu_enqueue_wall is Python-side method-call wall time (async GPU work not fully included), not CPU-only arithmetic time.",
        ],
        "passes": passes,
    }
    write_tables(out_dir, results)
    for p in passes:
        print("\n[%s] full get_action mean=%.3f median=%.3f P95=%.3f ms; route=%d/%d" %
              (p["mode"], p["full_get_action_wall"]["mean_ms"],
               p["full_get_action_wall"]["median_ms"],
               p["full_get_action_wall"]["p95_ms"],
               p["route_steps"], p["iterations"]))
        print("   route-step full get_action:", p["full_get_action_wall_route_step"])
        print("   non-route full get_action:", p["full_get_action_wall_non_route_step"])
        for name, stats in sorted(p.get("stages", {}).items(),
                                   key=lambda kv: -kv[1]["average_summed_ms_per_get_action"]):
            print("   %-37s %8.3f ms/get_action (calls=%d)" %
                  (name, stats["average_summed_ms_per_get_action"], stats["calls"]))
    print("\n[profile] saved:", out_dir / "profile_results.json")
    print("[profile] saved:", out_dir / "profile_stage_times.csv")


if __name__ == "__main__":
    main()
