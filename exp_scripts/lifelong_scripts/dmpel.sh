#!/bin/bash

# python libero/lifelong/main.py \
#         seed=100 \
#         benchmark_name=libero_goal \
#         policy=bc_foundation_dmpel_policy \
#         lifelong=dmpel \
#         exp=/public/home/group_luoping/leiyuheng/experiments/ckpt/lifelong/dmpel/goal \
#         pretrain_model_path=/public/home/group_luoping/leiyuheng/experiments/pretraining/chunkonly_fft/clip_base_libero90/seed_100/multitask_model_ep10.pth


#!/bin/bash

set -o pipefail

# ============================================================
# DMPEL Baseline
# Benchmark: LIBERO-Spatial
# Seed: 100
# ============================================================


# ============================================================
# 0. Working directory
# ============================================================

# ============================================================
# 1. Experiment configuration
# ============================================================

METHOD="dmpel"
BENCHMARK="spatial"
SEED="seed110"

GPU_ID=3

EXP_DIR="/home/tjut_yuexiaoting/DMPEL/experiments/ckpt/lifelong/dmpel/spatial"

PRETRAIN_MODEL="/home/tjut_yuexiaoting/DMPEL-main/pretrained/multitask_model_ep10.pth"

CLIP_MODEL="/home/tjut_yuexiaoting/DMPEL-main/pretrained/clip-vit-base-patch16"


# ============================================================
# 2. Log configuration
# ============================================================

LOG_DIR="/home/tjut_yuexiaoting/DMPEL/logs/${METHOD}/${BENCHMARK}/${SEED}"

mkdir -p "$LOG_DIR"

# 自动寻找下一个日志编号
LOG_ID=1

while [ -f "$LOG_DIR/log_$(printf "%03d" $LOG_ID).log" ]; do
    LOG_ID=$((LOG_ID + 1))
done

LOG_FILE="$LOG_DIR/log_$(printf "%03d" $LOG_ID).log"


# ============================================================
# 3. Python / warning configuration
# ============================================================

export PYTHONUNBUFFERED=1

export PYTHONWARNINGS="ignore::DeprecationWarning,ignore::FutureWarning"


# ============================================================
# 4. GPU / MuJoCo / Offline configuration
# ============================================================

export CUDA_VISIBLE_DEVICES=${GPU_ID}
export MUJOCO_EGL_DEVICE_ID=${GPU_ID}

export WANDB_MODE=offline

export HF_HOME=/home/tjut_yuexiaoting/.cache/huggingface
export HUGGINGFACE_HUB_CACHE=/home/tjut_yuexiaoting/.cache/huggingface/hub

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

export TOKENIZERS_PARALLELISM=false


# ============================================================
# 5. Redirect terminal output to log
# ============================================================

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
    | awk '{
        print strftime("[%Y-%m-%d %H:%M:%S]"), $0;
        fflush();
    }' \
    | tee -a "$LOG_FILE"
) 2>&1


# ============================================================
# 6. Experiment information
# ============================================================

echo "============================================================"
echo "[info] DMPEL BASELINE EXPERIMENT"
echo "============================================================"
echo "[info] method        : $METHOD"
echo "[info] benchmark     : LIBERO-Spatial"
echo "[info] seed          : 100"
echo "[info] GPU           : physical GPU ${GPU_ID}"
echo "[info] log file      : $LOG_FILE"
echo "[info] experiment dir: $EXP_DIR"
echo "[info] pretrained    : $PRETRAIN_MODEL"
echo "[info] CLIP model    : $CLIP_MODEL"
echo "[info] start at      : $(date '+%Y-%m-%d %H:%M:%S')"
echo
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
echo "============================================================"


# ============================================================
# 7. Run DMPEL
# ============================================================

python libero/lifelong/main.py \
    seed=120 \
    benchmark_name=libero_spatial \
    policy=bc_foundation_dmpel_policy \
    lifelong=dmpel \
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
    lifelong.moe_attn_recall_epochs=10 \
    lifelong.moe_attn_recall_sample_ratio=1.0 \
    eval.n_eval=20 \
    eval.eval_every=2 \
    eval.max_steps=600 \
    eval.use_mp=true \
    eval.num_procs=5


# ============================================================
# 8. Exit information
# ============================================================

EXIT_CODE=$?

echo
echo "============================================================"
echo "[info] experiment finished"
echo "[info] finish at : $(date '+%Y-%m-%d %H:%M:%S')"
echo "[info] exit code : $EXIT_CODE"
echo "[info] log file  : $LOG_FILE"
echo "============================================================"

exit $EXIT_CODE