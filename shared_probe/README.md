# SharedProbe — 独立 LIBERO 算法

五个核心文件；没有 run_shared_probe.py，不继承或替换 DMPEL。算法继承项目公开的 Sequential 接口，Policy 继承 BasePolicy。使用上传的 DMPEL Policy 架构模板，默认 FiLM + Temporal Q/V LoRA。仅支持单 GPU、每批单任务、不支持断点续训。

## 安装（在项目根目录）

```bash
unzip shared_probe_native.zip
cp shared_probe_native/shared_probe.py libero/lifelong/algos/
cp shared_probe_native/bc_foundation_shared_probe_policy.py libero/lifelong/models/
cp shared_probe_native/shared_probe.yaml libero/configs/lifelong/
cp shared_probe_native/bc_foundation_shared_probe_policy.yaml libero/configs/policy/
cp shared_probe_native/shared_probe.sh ./shared_probe.sh
```

在 `libero/lifelong/models/__init__.py` 末尾添加（一次）：
```python
from libero.lifelong.models.bc_foundation_shared_probe_policy import BCFoundationSharedProbePolicy
```
在 `libero/lifelong/algos/__init__.py` 末尾添加（一次）：
```python
from libero.lifelong.algos.shared_probe import SharedProbe
```
使用包已经导出的 Sequential，避免自行选错本地 base/base1 注册表。若你的自定义 __init__.py 没有导出 Sequential，请按实际注册表修改 import。检查：
```bash
python -c 'from libero.lifelong.algos import get_algo_class; from libero.lifelong.models import get_policy_class; print(get_algo_class("SharedProbe"),get_policy_class("BCFoundationSharedProbePolicy"))'
```

### main.py 的任务数量（推荐一处通用修改）
公开版本在创建 benchmark 后有 `n_manip_tasks = benchmark.n_tasks`。在它后面插入：
```python
if cfg.lifelong.algo == "SharedProbe":
    n_manip_tasks = min(n_manip_tasks, int(cfg.lifelong.max_tasks))
```
这样只加载 Task0–2 的演示，结果矩阵也是三任务，正常退出。不要改 DMPEL 初始化分支。若本地 main.py 的实现不同，找到任务数量和 dataset 构建位置适配。若不做这一处修改，算法在 Task3 开始前 SystemExit(0)，公开 main 在之前已保存 Task2 result.pt，但可能读取全部任务数据、不会执行末尾汇总；本地改版未验证。

### 运行
```bash
conda activate dmpel
python shared_probe_native/test_math.py
GPU=4 bash shared_probe.sh train.n_epochs=1 eval.n_eval=5 'lifelong.rollout_modes=[original,shared]'
GPU=4 BENCHMARK=spatial SEED=100 bash shared_probe.sh
```
其它覆盖示例：
```bash
GPU=4 bash shared_probe.sh 'policy.lora_modules=[temporal]'
GPU=4 bash shared_probe.sh 'policy.lora_modules=[fusion,temporal,head]'
GPU=4 bash shared_probe.sh 'lifelong.methods=[mean,signmax,consensus,subspace]'
```
默认 rank 读取 lora16.yaml，实际缩放为1，A 随机 B 零初始化，冻结 backbone 的 dropout，训练 LoRA dropout 及配置的图像增强。不同于原 DMPEL 正交初始化。预训练权重由 main 的普通分支加载，第一任务才插入 LoRA；缺失 backbone 参数将报错而不是默默训练随机冻结层。训练前 main 的参数统计因此显示0可训练参数；算法每个任务开始后打印实际 trainable 数量。`PRETRAIN`, `CLIP`, `DMPEL_ROOT`, `GPU`, `BENCHMARK`, `SEED` 可覆盖路径。GPU/EGL 编号沿用用户模板。

## 实验设计
每任务50 demo独立训练；任务1结束仅以 E0/E1 参数生成S01，任务2结束以E0/E1/E2生成S012。共享模块不参与后续BC训练。共享提取与诊断 rollout 完全不接收历史 dataset。main 的常规 evaluate_loss 可读取已见任务数据，不参与提取或训练。Oracle task embedding 匹配，不使用路由器、不做回放。保留所有原始专家进行消融；不是实际压缩存储或无Oracle部署算法。

四种纯参数方法：mean，signmax（TUNA 启发而非精确复现），consensus（同号及幅值阈值），subspace（平均有效权重的SVD方向在全部专家投影同向、幅值相近）。共享 rank 每分支最多4，可为0。残差压缩目标 rank = 原rank - shared rank。exact 模式数学恒等，不证明共享技能。不同模式恢复相同评估随机种子；初始状态选择由项目 metric 决定。未新增每条轨迹步数统计。阶段1仅评估已见任务，不含Task2零样本测试。

## 输出
logs/shared_probe/<benchmark>/seed<seed>/log_NNN.log；experiments/ckpt/lifelong/shared_probe/<benchmark>/run_NNN 下由 main 创建实际目录。
- taskN_model.pth：完整 Policy state_dict（包含所有历史专家及冻结 backbone，文件较大）；恢复需先构建相同数量的专家，不提供通用断点续训。
- probe_taskN_experts.pt：累计独立专家 A/B；probe_task_embeddings.pt：任务匹配信息。
- taskN_auc.log：周期成功率、训练损失、显存。
- probe_stageN_results.json：各模式SR、耗时、各层共享rank与参数诊断。
- probe_stageN_<method>_factors.pt：共享及压缩残差因子。

## 验证范围
CPU数学测试、Python编译、YAML解析、Shell语法检查。未在真实 DMPEL CUDA、LIBERO、MuJoCo 环境执行。参考公开 main.py/base.py/base_policy.py/transformer_modules.py 及用户上传的模板；本地修改的 main.py/base1.py/metric.py 未提供。尤其检查本地 registry、预训练 state_dict 键、CLIP 输出以及评估接口。默认 FiLM+Temporal 是受控实验选择，未证明性能优于六模块插入。可选视觉/语言分支也需要真实环境检查。
