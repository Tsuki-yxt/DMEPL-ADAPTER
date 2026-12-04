#!/usr/bin/env python3
"""User metrics: Final SR = S[-1,-1]; NBT outer average excludes last task."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result", required=True)
    parser.add_argument("--auc-dir")
    parser.add_argument("--outdir")
    args = parser.parse_args()
    path = Path(args.result).resolve()
    auc_dir = Path(args.auc_dir) if args.auc_dir else path.parent
    out = Path(args.outdir) if args.outdir else path.parent / "custom_metrics"
    out.mkdir(parents=True, exist_ok=True)
    r = torch.load(path, map_location="cpu", weights_only=False)
    S = np.asarray(r["S_conf_mat"], dtype=float)
    n = len(S)
    assert S.shape == (n,n) and n > 1
    assert np.isfinite(S[np.tril_indices(n)]).all(), "Incomplete success matrix"
    assert ((S[np.tril_indices(n)] >= 0) & (S[np.tril_indices(n)] <= 1)).all()
    fwd, curves = [], []
    for k in range(n):
        a = torch.load(auc_dir / f"task{k}_auc.log", map_location="cpu", weights_only=False)
        curve = np.asarray(a["success"], dtype=float).copy()
        assert len(curve) and np.isfinite(curve).all()
        best = int(np.argmax(curve))
        curve[best:] = curve[best]
        fwd.append(float(curve.mean()))
        curves.append(curve.tolist())
    fwd = np.asarray(fwd)
    nbt = np.array([np.mean(S[k,k] - S[k+1:,k]) for k in range(n-1)])
    bwt_final = S[-1,:-1] - np.diag(S)[:-1]
    auc = np.array([(fwd[k] + S[k+1:,k].sum())/(n-k) for k in range(n)])
    metrics = {
        "FWT": float(fwd.mean()),
        "BWT_final": float(bwt_final.mean()),
        "NBT_tasks_0_to_8": float(nbt.mean()),
        "BWT_over_future_stages": float(-nbt.mean()),
        "AUC": float(auc.mean()),
        "Final_SR_task9": float(S[-1,-1]),
        "Final_Average_SR_all_tasks": float(S[-1].mean()),
    }
    output = {
        "source_result": str(path), "auc_dir": str(auc_dir),
        "definitions": {
            "FWT": "Mean of each task's best-checkpoint-corrected periodic success curve.",
            "BWT_final": "mean_{k=0..K-2}(S[K-1,k]-S[k,k]).",
            "NBT_tasks_0_to_8": "mean_{k=0..K-2} mean_{l=k+1..K-1}(S[k,k]-S[l,k]); signed, no clipping.",
            "BWT_over_future_stages": "Negative of NBT; averages over all later stages.",
            "AUC": "mean_k((FWT_k+sum_{l=k+1..K-1} S[l,k])/(K-k)).",
            "Final_SR_task9": "User-defined Final SR: S[K-1,K-1], not all-task average.",
            "NBT_scope": "Exclude task9 as an evaluated task; retain row9 observations of tasks0..8."
        },
        "metrics_0_to_1": metrics,
        "metrics_times_100": {k:v*100 for k,v in metrics.items()},
        "S_conf_mat_lower_triangle": [S[i,:i+1].tolist() for i in range(n)],
        "FWT_per_task": fwd.tolist(), "NBT_per_task_0_to_8": nbt.tolist(),
        "BWT_final_per_task_0_to_8": bwt_final.tolist(),
        "AUC_per_task": auc.tolist(), "final_success_per_task": S[-1].tolist(),
        "corrected_periodic_curves": curves,
    }
    (out/"metrics.json").write_text(json.dumps(output, indent=2, ensure_ascii=False))
    lines = ["# DMPEL custom result metrics", "", "Values below are multiplied by 100.", ""]
    lines += [f"- {k}: {v*100:.6f}" for k,v in metrics.items()]
    lines += ["", "## Definitions", ""] + [f"- {k}: {v}" for k,v in output["definitions"].items()]
    (out/"metrics.md").write_text("\n".join(lines)+"\n")
    torch.save(output, out/"metrics.pt")
    for k,v in metrics.items(): print(f"{k}: {v*100:.6f}")
    print("NBT_PER_TASK", nbt*100)
    print("FINAL_SUCCESS", S[-1]*100)
    print("OUTPUT", out)

if __name__ == "__main__":
    main()
