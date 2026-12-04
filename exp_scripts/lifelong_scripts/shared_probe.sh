# #!/usr/bin/env bash
# set -euo pipefail
# ROOT="${DMPEL_ROOT:-$PWD}"
# cd "$ROOT"
# BENCHMARK="${BENCHMARK:-spatial}"; SEED="${SEED:-100}"; GPU="${GPU:-4}"
# LOG_DIR="$ROOT/logs/shared_probe/$BENCHMARK/seed$SEED"; mkdir -p "$LOG_DIR"
# LOG_ID=1
# while [[ -e "$LOG_DIR/log_$(printf '%03d' "$LOG_ID").log" ]]; do LOG_ID=$((LOG_ID+1)); done
# LOG_FILE="$LOG_DIR/log_$(printf '%03d' "$LOG_ID").log"
# export CUDA_VISIBLE_DEVICES="$GPU" MUJOCO_EGL_DEVICE_ID="$GPU" PYTHONUNBUFFERED=1 WANDB_MODE=offline TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
# [[ -f "${PRETRAIN:-$ROOT/pretrained/multitask_model_ep10.pth}" ]] || { echo "Missing pretrained checkpoint" >&2; exit 1; }
# export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
# python libero/lifelong/main.py \
#  seed="$SEED" benchmark_name="libero_$BENCHMARK" policy=bc_foundation_shared_probe_policy lifelong=shared_probe \
#  exp="$ROOT/experiments/ckpt/lifelong/shared_probe/$BENCHMARK/run_$(printf '%03d' "$LOG_ID")" \
#  pretrain_model_path="${PRETRAIN:-$ROOT/pretrained/multitask_model_ep10.pth}" \
#  policy.language_encoder.network_kwargs.model_name="${CLIP:-$ROOT/pretrained/clip-vit-base-patch16}" \
#  train.n_epochs=10 train.batch_size=32 train.num_workers=4 \
#  data.n_demos_per_task=50 data.seq_len=10 \
#  eval.n_eval=20 eval.eval_every=2 eval.max_steps=600 eval.num_procs=5 use_ddp=false "$@" \
#  2>&1 | awk '{print strftime("[%Y-%m-%d %H:%M:%S]"), $0; fflush()}' | tee "$LOG_FILE"

#!/bin/bash

set -o pipefail

# ============================================================
# M2Distill Baseline | LIBERO-Spatial | Seed 100
# ============================================================

# 1. Experiment configuration
METHOD="shared_probe"
POLICY="bc_foundation_shared_probe_policy"
BENCHMARK="spatial"
SEED="100"
GPU_ID="${GPU:-4}"

# Run from the DMPEL repository root, e.g. /home/tjut_yuexiaoting/DMPEL
EXP_DIR="/home/tjut_yuexiaoting/DMPEL_ADAPTER/shared_probe/experiments/${METHOD}/${BENCHMARK}/seed${SEED}"
PRETRAIN_MODEL="/home/tjut_yuexiaoting/DMPEL-main/pretrained/multitask_model_ep10.pth"
CLIP_MODEL="/home/tjut_yuexiaoting/DMPEL-main/pretrained/clip-vit-base-patch16"



# 2. Log configuration (never overwrite existing logs)
LOG_DIR="/home/tjut_yuexiaoting/DMPEL_ADAPTER/shared_probe/logs/${METHOD}/${BENCHMARK}/seed${SEED}"
mkdir -p "$LOG_DIR" || exit 1
LOG_ID=1
while [ -e "$LOG_DIR/log_$(printf '%03d' "$LOG_ID").log" ]; do
    LOG_ID=$((LOG_ID + 1))
done
LOG_FILE="$LOG_DIR/log_$(printf '%03d' "$LOG_ID").log"

# 3. Python / warning configuration
export PYTHONUNBUFFERED=1
export PYTHONWARNINGS="ignore::DeprecationWarning,ignore::FutureWarning"

# 4. GPU / MuJoCo / offline configuration
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export MUJOCO_EGL_DEVICE_ID="$GPU_ID"
export WANDB_MODE=offline
export HF_HOME=/home/tjut_yuexiaoting/.cache/huggingface
export HUGGINGFACE_HUB_CACHE=/home/tjut_yuexiaoting/.cache/huggingface/hub
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# 5. Capture stdout and stderr; filter warnings, timestamp each line,
#    and write to both terminal and the numbered log file.
exec > >(
    grep --line-buffered -vE \
    "robosuite WARNING|\
Gym has been unmaintained|\
Please upgrade to Gymnasium|\
See the migration guide|\
thop/profile.py|\
distutils Version classes|\
LooseVersion\(torch.__version__\)|\
site-packages/robomimic/utils/dataset.py:516: DeprecationWarning|\
np\.bool.*deprecated alias|\
Deprecated in NumPy 1\.20|\
numpy\.org/devdocs/release/1\.20\.0-notes\.html|\
pad_mask = pad_mask\[:, None\]\.astype\(np\.bool\)" \
    | awk '{ print strftime("[%Y-%m-%d %H:%M:%S]"), $0; fflush(); }' \
    | tee -a "$LOG_FILE"
) 2>&1

# 6. Experiment information
printf '%s\n' '============================================================'
echo "[info] ${METHOD} BASELINE EXPERIMENT"
printf '%s\n' '============================================================'
echo "[info] method        : $METHOD"
echo "[info] policy        : $POLICY"
echo "[info] benchmark     : LIBERO-Spatial"
echo "[info] seed          : 100"
echo "[info] GPU           : physical GPU ${GPU_ID}"
echo "[info] log file      : $LOG_FILE"
echo "[info] experiment dir: $EXP_DIR"
echo "[info] pretrained    : $PRETRAIN_MODEL"
echo "[info] CLIP model    : $CLIP_MODEL"
echo "[info] start at      : $(date '+%Y-%m-%d %H:%M:%S')"
echo "[info] epochs/task   : 10"
echo "[info] batch size    : 32"
echo "[info] train workers : 16"
echo "[info] seq length    : 10"
echo "[info] demos/task    : 50"
echo "[info] eval rollouts : 20"
echo "[info] eval every    : 2 epochs"
echo "[info] max steps     : 600"
echo "[info] eval procs    : 5"
echo "[info] DDP           : false"
echo "[info] replay params : libero/configs/lifelong/shared_probe.yaml"
printf '%s\n' '============================================================'
# 7. Run baseline
# Replay batch size and distillation weights are read from
# libero/configs/lifelong/m2distill.yaml. No algorithm settings changed here.
python libero/lifelong/main.py \
    seed=${SEED} \
    benchmark_name=libero_spatial \
    policy="$POLICY" \
    lifelong=shared_probe \
    exp="$EXP_DIR" \
    pretrain_model_path="$PRETRAIN_MODEL" \
    policy.language_encoder.network_kwargs.model_name="$CLIP_MODEL" \
    use_ddp=false \
    train.n_epochs=10 \
    train.batch_size=32 \
    train.num_workers=16 \
    data.seq_len=10 \
    data.n_demos_per_task=50 \
    data.task_group_size=1 \
    data.task_order_index=0 \
    eval.n_eval=20 \
    eval.eval_every=2 \
    eval.max_steps=600 \
    eval.use_mp=true \
    eval.num_procs=5 \
    "$@"

EXIT_CODE=$?

# 8. Exit information
printf '\n%s\n' '============================================================'
echo "[info] experiment finished"
echo "[info] finish at : $(date '+%Y-%m-%d %H:%M:%S')"
echo "[info] exit code : $EXIT_CODE"
echo "[info] log file  : $LOG_FILE"
printf '%s\n' '============================================================'
exit "$EXIT_CODE"