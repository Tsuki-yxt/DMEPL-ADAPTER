# #!/bin/bash

# python libero/lifelong/main.py seed=100 benchmark_name=libero_goal \
#         policy=bc_foundation_policy_fft lifelong=base \
#         exp=/public/home/group_luoping/leiyuheng/experiments/ckpt/lifelong/seq_fft_nopt/goal \
#         pretrain_model_path=/public/home/group_luoping/leiyuheng/experiments/pretraining/chunkonly_fft/clip_base_libero90/seed_100/multitask_model_ep10.pth

#!/bin/bash

set -o pipefail

# ============================================================
# Seq-FT Baseline
# Benchmark: LIBERO-Spatial
# Seed: 100
# ============================================================

cd /home/tjut_yuexiaoting/DMPEL || exit 1

# ============================================================
# Experiment configuration
# ============================================================

METHOD="seqft"
BENCHMARK="spatial"
SEED="seed100"
GPU_ID=3

EXP_DIR="/home/tjut_yuexiaoting/DMPEL/experiments/ckpt/lifelong/seq_nopre/spatial"
#PRETRAIN_MODEL="/home/tjut_yuexiaoting/DMPEL-main/pretrained/multitask_model_ep10.pth"
CLIP_MODEL="/home/tjut_yuexiaoting/DMPEL-main/pretrained/clip-vit-base-patch16"
DATASET_DIR="/home/tjut_yuexiaoting/LIBERO-master/libero/datasets"

# ============================================================
# Log configuration
# ============================================================

LOG_DIR="/home/tjut_yuexiaoting/DMPEL/logs/NoPretrain/${METHOD}/${BENCHMARK}/${SEED}"
mkdir -p "$LOG_DIR"

LOG_ID=1
while [ -f "$LOG_DIR/log_$(printf "%03d" $LOG_ID).log" ]; do
    LOG_ID=$((LOG_ID + 1))
done

LOG_FILE="$LOG_DIR/log_$(printf "%03d" $LOG_ID).log"

# ============================================================
# Runtime configuration
# ============================================================

export PYTHONUNBUFFERED=1
export PYTHONWARNINGS="ignore::DeprecationWarning,ignore::FutureWarning"

export CUDA_VISIBLE_DEVICES=${GPU_ID}
export MUJOCO_EGL_DEVICE_ID=${GPU_ID}
export WANDB_MODE=offline
export TRANSFORMERS_OFFLINE=1
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# ============================================================
# Redirect terminal output to log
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
# Experiment information
# ============================================================

echo "============================================================"
echo "[info] SEQ-FT BASELINE EXPERIMENT"
echo "[info] SEQ-FT without libero-90 policy pretraining"
echo "============================================================"
echo "[info] method        : $METHOD"
echo "[info] benchmark     : LIBERO-Spatial"
echo "[info] seed          : 100"
echo "[info] GPU           : physical GPU ${GPU_ID}"
echo "[info] log file      : $LOG_FILE"
echo "[info] experiment dir: $EXP_DIR"
echo "[info] dataset       : $DATASET_DIR"

# echo "[info] pretrained    : $PRETRAIN_MODEL"
echo "[info] pretrained policy : NONE"
echo "[info] initialization              : policy initialization"

echo "[info] CLIP model    : $CLIP_MODEL"
echo "[info] start at      : $(date '+%Y-%m-%d %H:%M:%S')"
echo
echo "[info] epochs/task   : 10"
# echo "[info] batch size    : 32"
echo "[info] micro batch      : 8"
echo "[info] grad accumulation: 4"
echo "[info] effective batch  : 32"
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
# Run Seq-FT
# ============================================================

python libero/lifelong/main.py \
    seed=100 \
    benchmark_name=libero_spatial \
    policy=bc_foundation_policy_fft \
    lifelong=base \
    exp="$EXP_DIR" \
    folder="$DATASET_DIR" \
    pretrain_model_path='""' \
    policy.language_encoder.network_kwargs.model_name="$CLIP_MODEL" \
    use_ddp=false \
    train.n_epochs=10 \
    train.batch_size=8 \
    +train.gradient_accumulation_steps=4 \
    train.num_workers=16 \
    data.seq_len=10 \
    data.n_demos_per_task=50 \
    data.task_group_size=1 \
    data.task_order_index=0 \
    eval.n_eval=20 \
    eval.eval_every=2 \
    eval.max_steps=600 \
    eval.use_mp=true \
    eval.num_procs=5
        # train.batch_size=32 \
        # pretrain_model_path="$PRETRAIN_MODEL" \
EXIT_CODE=$?

echo
echo "============================================================"
echo "[info] experiment finished"
echo "[info] finish at : $(date '+%Y-%m-%d %H:%M:%S')"
echo "[info] exit code : $EXIT_CODE"
echo "[info] log file  : $LOG_FILE"
echo "============================================================"

exit $EXIT_CODE