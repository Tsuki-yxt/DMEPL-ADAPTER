#!/bin/bash
set -Eeuo pipefail

# ============================================================
# 0. 工作目录与 Python
# ============================================================
REPO="/home/tjut_yuexiaoting/DMPEL"
PYTHON="${PYTHON:-python}"  # 先 conda activate dmpel
cd "$REPO"

# ============================================================
# 1. 本次实验参数：可在运行 SH 时覆盖
#    B：共享 + 当前专属；C：共享 + 历史/当前专属加权
#    MAX_TASKS=2：选择 task0、task1；-1：全部任务
#    START_TASK=1：从公共 task0 checkpoint 开始训练 task1
# ============================================================
METHOD="spadapt"
BENCHMARK="spatial"
SEED="${SEED:-100}"
GPU_ID="${GPU_ID:-4}"
BRANCH="${BRANCH:-C}"
MAX_TASKS="${MAX_TASKS:-2}"
START_TASK="${START_TASK:-0}"
FORK_CHECKPOINT="${FORK_CHECKPOINT:-}"

PRETRAIN_MODEL="${PRETRAIN_MODEL:-/home/tjut_yuexiaoting/DMPEL-main/pretrained/multitask_model_ep10.pth}"
CLIP_MODEL="${CLIP_MODEL:-/home/tjut_yuexiaoting/DMPEL-main/pretrained/clip-vit-base-patch16}"

N_EPOCHS="${N_EPOCHS:-10}"
BATCH_SIZE="${BATCH_SIZE:-32}"
TRAIN_WORKERS="${TRAIN_WORKERS:-16}"
SEQ_LEN=10
N_DEMOS="${N_DEMOS:-50}"
TASK_ORDER_INDEX=0
SHARED_RANK="${SHARED_RANK:-16}"
PRIVATE_RANK="${PRIVATE_RANK:-16}"
N_EVAL="${N_EVAL:-20}"
EVAL_EVERY="${EVAL_EVERY:-2}"
MAX_STEPS=600  # 保持评估最大执行步数不变
NUM_PROCS="${NUM_PROCS:-5}"

[[ "$BRANCH" == B || "$BRANCH" == C ]] || { echo 'BRANCH must be B or C' >&2; exit 2; }
[[ "$SEED" =~ ^[0-9]+$ ]] || { echo 'SEED must be a nonnegative integer' >&2; exit 2; }

# ============================================================
# 2. 创建实验结果路径（checkpoint、结果、曲线、配置）
#    main 会在 EXP_DIR 下追加 seed_100/run_001 等目录
# ============================================================
EXPERIMENT_ROOT="/home/tjut_yuexiaoting/DMPEL/spadapt/experiment"
EXP_DIR="$EXPERIMENT_ROOT/$BENCHMARK/$BRANCH"
mkdir -p "$EXP_DIR"

# ============================================================
# 3. 创建日志路径，并自动编号 log_001.log、log_002.log……
#    B/C 分开；日志 seed 与实际训练 seed 使用同一个变量
# ============================================================
LOG_ROOT="/home/tjut_yuexiaoting/DMPEL/spadapt/logs"
LOG_DIR="$LOG_ROOT/$BENCHMARK/seed$SEED/$BRANCH"
mkdir -p "$LOG_DIR"
LOG_ID=1
while :; do
    printf -v LOG_FILE '%s/log_%03d.log' "$LOG_DIR" "$LOG_ID"
    if (set -o noclobber; : > "$LOG_FILE") 2>/dev/null; then
        break
    fi
    [[ -e "$LOG_FILE" ]] || { echo "Cannot create log: $LOG_FILE" >&2; exit 2; }
    LOG_ID=$((LOG_ID + 1))
done

# ============================================================
# 4. Python、GPU、MuJoCo 与离线环境
# ============================================================
export PYTHONUNBUFFERED=1
export PYTHONWARNINGS="ignore::DeprecationWarning,ignore::FutureWarning"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export MUJOCO_EGL_DEVICE_ID="${MUJOCO_EGL_DEVICE_ID:-$GPU_ID}"
export MUJOCO_GL=egl
export WANDB_MODE=offline
export HF_HOME=/home/tjut_yuexiaoting/.cache/huggingface
export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

# ============================================================
# 5. 将下面所有配置、训练输出和报错同时写入终端和日志
# ============================================================
exec > >(tee -a "$LOG_FILE") 2>&1
START_SECONDS=$SECONDS

# 即使检查或训练报错，也记录退出状态。
finish() {
    EXIT_CODE=$?
    trap - EXIT
    echo
    echo '============================================================'
    echo '[info] experiment finished'
    echo "[info] finish at       : $(date '+%Y-%m-%d %H:%M:%S')"
    echo "[info] exit code       : $EXIT_CODE"
    echo "[info] elapsed seconds : $((SECONDS - START_SECONDS))"
    echo "[info] log file        : $LOG_FILE"
    echo "[info] experiment root : $EXP_DIR"
    echo '============================================================'
    exit "$EXIT_CODE"
}
trap finish EXIT

# ============================================================
# 6. 保留在日志中的配置参数：全部引用实际运行变量
# ============================================================
echo '============================================================'
echo '[info] SPAdapt B/C EXPERIMENT'
echo '============================================================'
echo "[info] start at        : $(date '+%Y-%m-%d %H:%M:%S')"
echo "[info] method          : $METHOD"
echo "[info] policy          : BCFoundationSPAdaptPolicy"
echo "[info] benchmark       : libero_$BENCHMARK"
echo "[info] seed            : $SEED"
echo "[info] branch          : $BRANCH"
echo "[info] max tasks       : $MAX_TASKS (-1 means all)"
echo "[info] start task      : $START_TASK"
echo "[info] fork checkpoint : ${FORK_CHECKPOINT:-none}"
echo "[info] working dir     : $REPO"
echo "[info] Python          : $PYTHON"
echo "[info] GPU             : $CUDA_VISIBLE_DEVICES"
echo "[info] EGL device      : $MUJOCO_EGL_DEVICE_ID"
echo "[info] log file        : $LOG_FILE"
echo "[info] experiment root : $EXP_DIR"
echo "[info] pretrained      : $PRETRAIN_MODEL"
echo "[info] CLIP model      : $CLIP_MODEL"
echo "[info] epochs/task     : $N_EPOCHS"
echo "[info] batch size      : $BATCH_SIZE"
echo "[info] train workers   : $TRAIN_WORKERS"
echo "[info] seq length      : $SEQ_LEN"
echo "[info] demos/task      : $N_DEMOS"
echo "[info] task order      : $TASK_ORDER_INDEX"
echo "[info] shared rank     : $SHARED_RANK"
echo "[info] private rank    : $PRIVATE_RANK"
echo "[info] eval rollouts   : $N_EVAL"
echo "[info] eval every      : $EVAL_EVERY epochs"
echo "[info] max steps       : $MAX_STEPS"
echo "[info] eval procs      : $NUM_PROCS"
echo '[info] scheduler       : null (constant learning rate)'
echo '[info] DDP             : false'
echo '[info] optimizer and other resolved settings: printed/saved by main'
echo '============================================================'

# ============================================================
# 7. 启动前检查：不修改任何 Python 或 YAML 文件
# ============================================================
[[ -f "$PRETRAIN_MODEL" ]] || { echo "[error] missing pretrained: $PRETRAIN_MODEL"; exit 2; }
[[ -d "$CLIP_MODEL" ]] || { echo "[error] missing CLIP: $CLIP_MODEL"; exit 2; }
if [[ "$START_TASK" != 0 && ! -f "$FORK_CHECKPOINT" ]]; then
    echo '[error] START_TASK>0 requires an existing FORK_CHECKPOINT'
    exit 2
fi
"$PYTHON" --version
"$PYTHON" - <<'PY'
from libero.lifelong.algos import get_algo_class
from libero.lifelong.models.base_policy import get_policy_class
assert get_algo_class('SPAdapt').__name__ == 'SPAdapt'
assert get_policy_class('BCFoundationSPAdaptPolicy').__name__ == 'BCFoundationSPAdaptPolicy'
print('[info] SPAdapt algorithm and policy registration OK')
PY

# ============================================================
# 8. 使用 Python 经由 main 调用 SPAdapt（算法类文件不是独立入口）
# ============================================================
python libero/lifelong/main.py \
    seed="$SEED" \
    benchmark_name="libero_$BENCHMARK" \
    policy=bc_foundation_spadapt_policy \
    lifelong=spadapt \
    lifelong.branch="$BRANCH" \
    lifelong.max_tasks="$MAX_TASKS" \
    lifelong.start_task="$START_TASK" \
    lifelong.fork_checkpoint="$FORK_CHECKPOINT" \
    exp="$EXP_DIR" \
    pretrain_model_path="$PRETRAIN_MODEL" \
    policy.language_encoder.network_kwargs.model_name="$CLIP_MODEL" \
    policy.shared_rank="$SHARED_RANK" \
    policy.adapter.rank="$PRIVATE_RANK" \
    policy.ll_expert_per_task=1 \
    use_ddp=false \
    train.n_epochs="$N_EPOCHS" \
    train.batch_size="$BATCH_SIZE" \
    train.num_workers="$TRAIN_WORKERS" \
    train.scheduler=null \
    data.seq_len="$SEQ_LEN" \
    data.n_demos_per_task="$N_DEMOS" \
    data.task_group_size=1 \
    data.task_order_index="$TASK_ORDER_INDEX" \
    eval.n_eval="$N_EVAL" \
    eval.eval_every="$EVAL_EVERY" \
    eval.max_steps="$MAX_STEPS" \
    eval.use_mp=true \
    eval.num_procs="$NUM_PROCS"

# ============================================================
# 9. 退出信息由第 5 节注册的 finish 自动记录
# ============================================================
