

# # import timm

# # print("Creating model...")

# # model = timm.create_model(
# #     "vit_base_patch16_clip_224.openai",
# #     pretrained=False
# # )

# # print("SUCCESS")
# # print(type(model))

# import torch

# root = (
#     "/home/tjut_yuexiaoting/DMPEL/experiments/"
#     "ckpt/lifelong/dmpel/spatial/seed_100/run_006"
# )

# sd0 = torch.load(
#     f"{root}/task0_model.pth", map_location="cpu"
# )["state_dict"]

# sd1 = torch.load(
#     f"{root}/task1_model.pth", map_location="cpu"
# )["state_dict"]

# checked = 0
# changed = []

# for name, t0 in sd0.items():
#     if not name.endswith("_pool"):
#         continue
#     if name not in sd1:
#         continue

#     t1 = sd1[name]

#     if t0.shape[1:] != t1.shape[1:]:
#         continue

#     if t0.shape[0] != 1 or t1.shape[0] < 2:
#         continue

#     checked += 1

#     if not torch.equal(t0[0], t1[0]):
#         diff = (
#             t0[0].float() - t1[0].float()
#         ).abs().max().item()

#         changed.append((name, diff))

# print("\n========== OLD EXPERT CHECK ==========")
# print("Compared expert tensors:", checked)
# print("Changed expert tensors:", len(changed))

# for name, diff in changed[:20]:
#     print(name, "max difference:", diff)

# if checked == 0:
#     print("WARNING: No comparable expert tensors found")
# elif len(changed) == 0:
#     print("PASS: Task0 expert weights unchanged in Task1")
# else:
#     print("WARNING: Some old expert weights changed")



# import torch
# from pathlib import Path

# root = Path(
#     "/home/tjut_yuexiaoting/DMPEL/experiments/"
#     "ckpt/lifelong/dmpel/spatial/seed_100/run_006"
# )

# sd0 = torch.load(root / "task0_model.pth", map_location="cpu")["state_dict"]
# sd1 = torch.load(root / "task1_model.pth", map_location="cpu")["state_dict"]

# print("\n========== 1. B MATRIX CHECK ==========")

# b_keys = [
#     name for name in sd0
#     if name.endswith(("B_pool", "B_q_pool", "B_v_pool"))
# ]

# zero_count = 0
# changed_count = 0

# for name in b_keys:
#     b0 = sd0[name][0].float()
#     b1_old = sd1[name][0].float()
#     b1_new = sd1[name][1].float()

#     if torch.count_nonzero(b0).item() == 0:
#         zero_count += 1

#     if not torch.equal(b0, b1_old):
#         changed_count += 1

#     print(
#         name,
#         "T0_norm=%.6f" % b0.norm().item(),
#         "T1_old_norm=%.6f" % b1_old.norm().item(),
#         "T1_new_norm=%.6f" % b1_new.norm().item()
#     )

# print("\nTotal B tensors:", len(b_keys))
# print("Zero B tensors at Task0:", zero_count)
# print("Changed old B tensors:", changed_count)

# print("\n========== 2. FROZEN MASK CHECK ==========")

# mask_keys = [
#     name for name in sd0
#     if name.endswith("_frozen_mask")
# ]

# from collections import Counter

# masks0 = Counter()
# masks1 = Counter()

# for name in mask_keys:
#     masks0[str(sd0[name].tolist())] += 1
#     masks1[str(sd1[name].tolist())] += 1

# print("Task0 mask patterns:", dict(masks0))
# print("Task1 mask patterns:", dict(masks1))

# print("\n========== 3. ROUTER CHECK ==========")

# for k, sd in [(0, sd0), (1, sd1)]:
#     w = sd["moe_router.encoder.4.weight"]
#     print(
#         "Task%d router output=%d, norm=%.6f" %
#         (k, w.shape[0], w.float().norm().item())
#     )


# import torch

# root = (
#     "/home/tjut_yuexiaoting/DMPEL/"
#     "experiments/ckpt/lifelong/dmpel/"
#     "spatial/seed_100/run_006"
# )

# def load(k):
#     return torch.load(
#         f"{root}/task{k}_model.pth",
#         map_location="cpu"
#     )["state_dict"]

# for i, j in [(1, 2), (2, 3), (3, 4)]:
#     sdi = load(i)
#     sdj = load(j)

#     total = 0
#     changed = 0
#     max_diff = 0.0

#     for name in sdi:
#         if not name.endswith(
#             ("A_pool", "B_pool",
#              "A_q_pool", "B_q_pool",
#              "A_v_pool", "B_v_pool")
#         ):
#             continue

#         if name not in sdj:
#             continue

#         a = sdi[name][0].float()
#         b = sdj[name][0].float()

#         total += 1

#         diff = (a - b).abs().max().item()

#         if diff > 1e-7:
#             changed += 1

#         max_diff = max(max_diff, diff)

#     print(
#         f"Task{i} -> Task{j}: "
#         f"changed={changed}/{total}, "
#         f"max_diff={max_diff:.8f}"
#     )


# import csv

# path = "experiments/rollout_steps/seqft/spatial/seed_100/run_005/rollouts.csv"

# with open(path, newline="") as f:
#     rows = list(csv.DictReader(f))

# states = {}

# for stage in [0, 1]:
#     selected = [
#         r for r in rows
#         if int(r["trained_until_task"]) == stage
#         and int(r["eval_task"]) == 0
#     ]

#     states[stage] = sorted(
#         int(r["init_state_id"]) for r in selected
#     )

#     print(f"Stage{stage} -> Task0:")
#     print(states[stage])

# print("Same init state indices:",
#       states[0] == states[1])



# import pandas as pd

# path = (
#     "experiments/rollout_steps/seqft/spatial/"
#     "seed_100/task01_images/run_002/initial_scenes/"
#     "task0_stage0_vs_stage1_initial_comparison.csv"
# )

# df = pd.read_csv(path)

# for camera, group in df.groupby("camera"):
#     print("\nCamera:", camera)
#     print(
#         "Same initial state:",
#         int(group["same_init_state_data"].sum()),
#         "/", len(group)
#     )
#     print(
#         "Same RGB:",
#         int(group["same_raw_rgb_observation"].sum()),
#         "/", len(group)
#     )


# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-
# """Compare two DMPEL trace runs and locate the first observable divergence.
# Example: python compare_dmpel_firststep.py <run_001> <run_002>
# """
# import csv
# import json
# import sys
# from pathlib import Path
# import numpy as np


# def trace_root(p):
#     p=Path(p).expanduser().resolve()
#     return p if (p/"meta.json").exists() else p/"first_step_trace"


# def diff_summary(a, b):
#     if a.shape != b.shape:
#         return {"equal":False,"shape_a":list(a.shape),"shape_b":list(b.shape),"max_abs":None}
#     eq=bool(np.array_equal(a,b))
#     # Strongly detect exact equality; max abs only for numeric types.
#     max_abs=None
#     if a.size and a.dtype.kind in "fiu" and b.dtype.kind in "fiu":
#         with np.errstate(over="ignore",invalid="ignore"):
#             max_abs=float(np.max(np.abs(a.astype(np.float64)-b.astype(np.float64))))
#     differing_rollout_ids = []
#     if a.ndim > 0 and a.shape[0] == 5 and not eq:
#         differing_rollout_ids = [int(i) for i in range(5)
#                                  if not np.array_equal(a[i], b[i])]
#     return {"equal":eq,"shape_a":list(a.shape),"shape_b":list(b.shape),
#             "max_abs":max_abs,"differing_rollout_ids":differing_rollout_ids}


# def main():
#     if len(sys.argv)!=3:
#         print("Usage: python compare_dmpel_firststep.py RUN_A RUN_B")
#         sys.exit(2)
#     roots=[trace_root(s) for s in sys.argv[1:]]
#     meta=[json.loads((r/"meta.json").read_text(encoding="utf-8")) for r in roots]
#     for k in ("checkpoint_sha256", "stage", "eval_task", "seed", "state_ids", "state_fingerprints", "backend", "num_procs", "warmup_steps", "probe_steps"):
#         same=meta[0].get(k)==meta[1].get(k)
#         print("[META] {}: {}".format(k,"SAME" if same else "DIFFERENT"))
#         if not same: print("       A={} | B={}".format(meta[0].get(k),meta[1].get(k)))
#     if meta[0]["checkpoint_sha256"]!=meta[1]["checkpoint_sha256"]:
#         print("[FATAL] Checkpoint bytes differ; not a same-model reproducibility test")
#         sys.exit(3)
#     steps=sorted(set(p.name for p in roots[0].glob("step_*.npz")) | set(p.name for p in roots[1].glob("step_*.npz")))
#     ranks=[("sim_state",["sim_state"]),
#            ("raw_environment_observation",["raw."]),
#            ("model_input",["input."]),
#            ("router",["router."]),
#            ("gmm_parameters",["gmm."]),
#            ("sampled_action",["sampled_action"])]
#     all_rows=[]
#     first_diff=None
#     for stepname in steps:
#         pa,pb=[r/stepname for r in roots]
#         if not pa.exists() or not pb.exists():
#             print("[ERROR] Missing {}".format(stepname)); continue
#         with np.load(str(pa),allow_pickle=False) as a, np.load(str(pb),allow_pickle=False) as b:
#             names=sorted(set(a.files)|set(b.files))
#             for key in names:
#                 if key not in a.files or key not in b.files:
#                     d={"equal":False,"max_abs":None,"shape_a":[],"shape_b":[],"differing_rollout_ids":[]}
#                 else:
#                     d=diff_summary(a[key],b[key])
#                 category=next((name for name,prefixes in ranks if any(key==p or key.startswith(p) for p in prefixes)),"other")
#                 row={"step":stepname,"category":category,"key":key,**d}
#                 all_rows.append(row)
#                 if not d["equal"] and first_diff is None:
#                     first_diff=(stepname,category,key)
#             # Print ordered stage verdicts (not alphabetical NPZ field order)
#             print("\n[{}]".format(stepname))
#             for category,_ in ranks:
#                 subset=[x for x in all_rows if x["step"]==stepname and x["category"]==category]
#                 nonident=[x for x in subset if not x["equal"]]
#                 print("  {:28s}  {}".format(category,"SAME" if not nonident else "DIFFERENT ({} fields)".format(len(nonident))))
#                 for x in nonident[:5]:
#                     print("    {} max_abs={} differing_R={}".format(
#                         x["key"],x["max_abs"],x["differing_rollout_ids"]))
#         step_num=int(stepname.split("_")[1].split(".")[0])
#         rngfiles=[r/("step_{:03d}_rng.json".format(step_num)) for r in roots]
#         if all(p.is_file() for p in rngfiles):
#             rs=[json.loads(p.read_text(encoding="utf-8")) for p in rngfiles]
#             for phase in ("before_model","before_router","before_gmm_sample","after_model"):
#                 print("  RNG {:22s} {}".format(phase,"SAME" if rs[0].get(phase)==rs[1].get(phase) else "DIFFERENT"))
#     # Prioritize the physically meaningful causal ordering within the earliest step.
#     first_by_stage = None
#     for stepname in steps:
#         for category,_ in ranks:
#             changes=[x for x in all_rows
#                      if x["step"]==stepname and x["category"]==category and not x["equal"]]
#             if changes:
#                 first_by_stage={"step":stepname,"category":category,
#                                 "keys":[x["key"] for x in changes]}
#                 break
#         if first_by_stage is not None:
#             break
#     out=roots[1].parent/"comparison_vs_previous.json"
#     report={"run_a":str(roots[0]),"run_b":str(roots[1]),
#             "earliest_difference":first_by_stage,"field_differences":all_rows}
#     out.write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
#     csvout=roots[1].parent/"comparison_vs_previous.csv"
#     with csvout.open("w",newline="",encoding="utf-8") as f:
#         w=csv.DictWriter(f,fieldnames=["step","category","key","equal","max_abs",
#                                        "differing_rollout_ids","shape_a","shape_b"])
#         w.writeheader();w.writerows(all_rows)
#     print("\n[OUTPUT] {}\n[OUTPUT] {}".format(out,csvout))
#     print("[FIRST-DIVERGENCE] {}".format(first_by_stage))
#     print("[NOTICE] The first differing observable stage does not by itself prove its root cause.")

# if __name__=="__main__":
#     main()




# import os
# import torch

# exp = (
#     "/home/tjut_yuexiaoting/DMPEL/"
#     "experiments/ckpt/lifelong/packnet/spatial/"
#     "seed_100/run_007"
# )

# for task_id in [4, 5]:
#     path = os.path.join(exp, f"task{task_id}_model.pth")

#     print(f"\n========== Task {task_id} ==========")

#     if not os.path.isfile(path):
#         print("Checkpoint missing")
#         continue

#     ckpt = torch.load(path, map_location="cpu")

#     print("Checkpoint type:", type(ckpt))

#     if isinstance(ckpt, dict):
#         print("Top-level keys:", list(ckpt.keys())[:20])

#     elif isinstance(ckpt, (tuple, list)):
#         print("Tuple/list length:", len(ckpt))
#         for i, item in enumerate(ckpt):
#             print(
#                 f"[{i}] type={type(item).__name__}",
#                 f"keys={list(item.keys())[:10]}"
#                 if isinstance(item, dict) else ""
#             )

# import torch

# path = (
#     "/home/tjut_yuexiaoting/DMPEL/"
#     "experiments/ckpt/lifelong/packnet/spatial/"
#     "seed_100/run_007/task4_training_timing.pt"
# )

# data = torch.load(path, map_location="cpu")

# for key, value in data.items():
#     if key not in ["epochs", "periodic_rollouts"]:
#         print(f"{key}: {value}")

# import torch
# from collections import Counter

# path = (
#     "experiments/ckpt/lifelong/packnet/spatial/"
#     "seed_100/run_007/task4_model.pth"
# )

# ckpt = torch.load(path, map_location="cpu", weights_only=False)
# masks = ckpt["previous_masks"]

# counts = Counter()

# for mask in masks.values():
#     values, nums = torch.unique(mask.cpu(), return_counts=True)
#     for v, n in zip(values.tolist(), nums.tolist()):
#         counts[int(v)] += int(n)

# print("Mask distribution:")
# for task, count in sorted(counts.items()):
#     print(f"mask={task}: {count:,}")

# print("Total:", sum(counts.values()))


# import json

# path = (
#     "experiments/ckpt/lifelong/packnet/spatial/"
#     "seed_100/run_007/config.json"
# )

# with open(path) as f:
#     cfg = json.load(f)

# for key in [
#     "seed",
#     "benchmark_name",
#     "policy",
#     "lifelong",
#     "train",
#     "eval",
#     "pretrain_model_path",
#     "use_ddp",
#     "exp",
# ]:
#     print(f"\n{key}: {cfg.get(key)}")


import json
import torch

root = (
    "experiments/ckpt/lifelong/packnet/"
    "spatial/seed_100/run_007"
)

with open(f"{root}/config.json") as f:
    cfg = json.load(f)

ckpt = torch.load(
    f"{root}/task4_model.pth",
    map_location="cpu"
)

print("Algorithm:", cfg["lifelong"]["algo"])
print("Benchmark:", cfg["benchmark_name"])
print("State dict entries:", len(ckpt["state_dict"]))
print("Mask layers:", len(ckpt["previous_masks"]))

mask_ids = set()
for mask in ckpt["previous_masks"].values():
    mask_ids.update(torch.unique(mask).tolist())

print("Mask IDs:", sorted(mask_ids))

assert cfg["lifelong"]["algo"] == "PackNet"
assert cfg["benchmark_name"] == "libero_spatial"
assert mask_ids == {0, 1, 2, 3, 4, 5}

print("[PASS] Task 4 checkpoint validated")

