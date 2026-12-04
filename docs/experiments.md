# 基模 / SFT / SFT→DPO / SFT→GRPO 开发实验

`posttrainlab experiment` 将数据准入、真实训练、独立进程数值重载、完整开发集生成与 Docker 评分连接起来。DPO 和 GRPO 是从**同一个已验证 SFT checkpoint**开始的并行对照分支；执行上逐阶段串行，前一进程退出后才加载下一模型。

默认完整配置覆盖 **42 条 dev**，所有策略每题一次、最多 **512 个新 token**、贪心解码、关闭 thinking。SFT 使用 train/dev，DPO 偏好采样与 GRPO 奖励仅使用 **119 条 train**。默认开发实验不打开 test 内容。Qwen3.5-2B 的真实 GPU 四策略实验尚未完成，`--check-only`、编排单测与随机微型模型报告均不能代替它。

## 选择与执行

| 配置 | 策略 | 阶段数 | 配对报告数 |
|---|---|---:|---:|
| `qwen35_2b_sft_experiment.json` | base、SFT | 10 | 1 |
| `qwen35_2b_grpo_experiment.json` | base、SFT、SFT→GRPO | 17 | 3 |
| `qwen35_2b_dpo_experiment.json` | base、SFT、SFT→DPO | 18 | 3 |
| `qwen35_2b_posttrain_experiment.json` | base、SFT、SFT→DPO、SFT→GRPO | 25 | 6 |

先准备独立 Python 3.12 Linux x86_64 环境、适配驱动和 Docker，以 `requirements/train-cu128.lock` 安装固定依赖，并完成 [单步 GPU canary](gpu_readiness.md)。`requirements/train-cpu.lock` 仅适用于 CPU CI，不能用于 GPU。环境说明见 [compute.md](compute.md)。

```bash
python -m pip install -e '.[train]'
export USE_HUB_KERNELS=NO
posttrainlab gpu-doctor
docker pull python@sha256:1475c4f5b6bcb7d35e57661d6f5d7429ec4041275633c15f2b49350ac898276d
posttrainlab fetch-data --source configs/datasets/mbpp_sanitized.json --destination datasets/raw/mbpp-sanitized.json
posttrainlab prepare-data --source configs/datasets/mbpp_sanitized.json --raw datasets/raw/mbpp-sanitized.json --destination datasets/mbpp_sanitized_v1
cmp datasets/mbpp_sanitized_v1/admission_manifest.json evidence/mbpp-admission-2026-12-03.json
posttrainlab --output outputs/posttrain-preflight.json experiment --config configs/qwen35_2b_posttrain_experiment.json --run-dir runs/qwen35-base-sft-dpo-grpo-dev --check-only
posttrainlab --output outputs/posttrain-result.json experiment --config configs/qwen35_2b_posttrain_experiment.json --run-dir runs/qwen35-base-sft-dpo-grpo-dev
```

源码必须已提交且干净，输出必须是新目录；失败目录保留诊断，不能直接覆盖或恢复。配置中的路径相对于配置文件所在目录。schema 1 兼容旧配置；`dpo_config` 和 `preference_config` 必须同时提供，`grpo_config` 可独立启用。

`--check-only` 校验来源、train/dev 内容、完整 train verifier、许可证、源码身份和跨配置一致性，不创建实验目录、不加载权重、不检查显存、不打开 test 内容。GRPO 额外检查完整生成批次是否遗漏尾部任务。DPO 检查训练长度上限能完整容纳冻结偏好采样的 prompt/completion 预算，禁止靠截断迁就配置。

所有分支共享固定模型/tokenizer revision、设备、精度与评测协议；DPO/GRPO 的 LoRA rank、alpha、dropout、目标模块必须与初始 SFT 完全一致。基模生成配置不能携带旧 adapter。实际运行的前两个阶段检查训练 API、GPU 和真实 Docker 后端，失败后不加载模型。

## 完整 25 阶段的分工

| 阶段 | 实际行为和停止条件 |
|---|---|
| `doctor`、`sandbox` | 依赖导入、设备与隔离后端检查；硬件或后端不可用即停止 |
| `freeze_tasks` | 冻结完整 dev/test 公共任务和独立 verifier，不能缩减评分分母 |
| `base_generation`、`base_evaluation` | 固定预算生成与真实容器评分；执行器故障使评测无效 |
| `sft`、`reload` | 实际 SFT 更新、保存前探针、新解释器重载；数值不一致则停止 |
| `sft_generation`、`sft_evaluation`、`comparison` | 同任务评测 SFT，保留 base/SFT 配对报告 |
| `freeze_rl_tasks` | 一次冻结完整 train 奖励任务，由两个后训练分支共用 |
| `preferences` | 固定已验证 SFT，每题 K 次真实采样和 Docker 评分；全部候选和无法成对的任务都保留 |
| `dpo`、`dpo_reload` | 从相同 SFT 继续 DPO，参考策略保持初始 SFT；保存后独立数值重载 |
| `dpo_generation`、`dpo_evaluation` | 通过验证的 DPO 产物在原始完整 dev 上生成与评分 |
| `comparison_sft_dpo`、`comparison_base_dpo` | 保留 SFT/DPO、base/DPO 两组结果 |
| `grpo`、`grpo_reload` | 从原始已验证 SFT 开始 GRPO，再独立数值重载；不会从 DPO 继续训练 |
| `grpo_generation`、`grpo_evaluation` | 原始完整 dev、同预算、同后端生成与评分 |
| `comparison_sft_grpo`、`comparison_base_grpo`、`comparison_dpo_grpo` | 完成另外三组严格配对比较 |

偏好采样使用 K=4、temperature=1、top_p=1、top_k=0，完整词表，统一 prompt/completion 上限 2048/512。每个 train task 最多一对，按采样顺序取第一个执行通过和第一个执行失败候选。全部通过或全部失败的任务记为无法成对；不会改变随机种子寻找有利偏好对。零个有效偏好对时保留覆盖报告并停止；任一基础设施错误使采样运行无效。

DPO 采用 TRL 1.19.0 sigmoid loss、beta=0.1、label_smoothing=0，只对 completion token 累计 logprob。参考适配器是该版本 TRL 从初始 SFT 复制的 `ref`，共享冻结基座；不能通过禁用全部 adapter 退化为原始基座参考。真实 batch mask、消耗的 pair ID、梯度、参数变化、参考参数稳定性和成本分别记录。实现与边界见 [DPO](dpo.md) 和 [偏好数据](preferences.md)。

DPO 与 GRPO 训练预算**没有被匹配**：偏好采集成本、有效 pair 数、两种 loss 的 forward token 与 GRPO 在线采样不同。报告固定 `training_compute_matched=false`。相同 dev 推理预算使结果可比较，但不能单独支持“某算法在同训练成本下更好”的结论。

## 产物与失败处理

每个阶段通过参数数组启动独立 Python 子进程，无 shell。日志写入独立文件，JSON 报告通过专用报告路径读取，避免把训练日志误当结果。`experiment_manifest.json` 保存阶段顺序、退出码、耗时、日志和报告 SHA256、原始输入、生成产物、训练种子与全部配对结果。

四策略时 `comparisons` 包含 `base_vs_sft`、`sft_vs_dpo`、`base_vs_dpo`、`sft_vs_grpo`、`base_vs_grpo`、`dpo_vs_grpo`。旧字段 `comparison` 保留 base/SFT 报告。每份报告包含逐题胜负、pass@1、配对 bootstrap 区间、精确 McNemar 统计与实际生成成本。

每阶段前后核对源码和输入；已经冻结的文件不得改变。偏好采集、DPO、GRPO 明确绑定同一 SFT 训练记录与独立重载报告。偏好阶段还要求真实固定策略采集、完整产物核验和至少一个有效 pair；训练后的重载必须在新进程中通过数值比较。任一后续阶段失败，局部报告保留，整体 `model_quality_comparison=false`；只有全部阶段成功才记录 `status=completed`。自哈希用于一致性校验，不是第三方签名。

每阶段默认 7200 秒，可显式设置 60–21600 秒。超时先中断子进程组，给 CLI 的 Docker 清理最多 45 秒，再执行有界强制终止。超时始终失败，记录是否强杀，不宣称容器已经清理；强杀或断电后的残留需按实际运行记录处理。异常中止留下的 `running` 报告不是成功结果。

模型 checkpoint 的数值重载不等于优化器断点续训。本版本没有验证 optimizer resume，不自动恢复失败实验。

## 云端运行

自动 CI 使用 GitHub Linux CPU runner，运行真实微型模型 SFT、DPO、GRPO、Docker 偏好/奖励、下游生成评测和完整参考程序回归。DPO 的软件验收链从一次实际 tiny SFT 开始，独立重载后进行固定策略采样、真实 Docker 偏好选择、DPO 更新和再次独立重载。受限 fixture 词表明确标记为软件验证，生产完整词表路径另行验收。

手动 `PostTrainLab manual GPU experiment` workflow 要求预先配置 `self-hosted, linux, x64, posttrainlab-gpu` 受控 runner、GPU 驱动、Python 3.12、Docker 和磁盘。它在新的临时虚拟环境安装 CUDA hash lock，默认 `canary_only=true`；设为 false 后也先通过 canary 才执行完整实验。2026-12-04 检查时仓库无自托管 Runner。它不会创建或租用 GPU，workflow 存在不代表已有可用设备。只允许 main 上手动运行，PR/push 不触发持久 GPU runner。

默认 `run_dpo=true` 且 `run_grpo=true` 执行四策略。关闭其中一个则运行相应三策略，全部关闭则保留 base/SFT。报告、候选、偏好、奖励 ledger、日志与 adapter 通过 Actions artifact 保存；原始训练与保留集结果各自保留。

## 统计与模型结论

dev 用于调试和模型选择。正式 test 应在配置与模型选择冻结后显式设定 `split=test`；反复看 test 调参后不能继续称为未使用保留集。

每个训练阶段目前只有一个 seed。manifest 记录 `training_seed_replicates=1`、实际种子与计划比较次数。四策略的六组配对报告没有多重比较校正，`overall_winner_claimed=false`；不能从任意一个 p<0.05 推断整体胜出，也不能据此声称多训练种子稳定性。报告原始胜负、差值和区间，允许无提升或负结果。

固定起点 Qwen checkpoint 已经过上游后训练，“base”仅指实验起点。MBPP 是历史公开基线；文件划分隔离不能排除预训练污染。CPU 的实际参数更新、Docker 判分和独立重载证明软件链路，不证明预训练模型泛化。正式算法结论还需要真实 GPU 实验、新鲜任务、多 seed 与匹配预算的消融。
