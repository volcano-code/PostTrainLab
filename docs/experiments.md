# 完整基模 / SFT / SFT+GRPO 实验

`posttrainlab experiment` 把固定任务、基模生成与隔离评分、真实 SFT、独立进程重载、SFT 后生成与评分连接成一次可审计运行。配置提供 `grpo_config` 时，流程继续从已验证的 SFT adapter 训练 GRPO，再通过独立进程重载、同任务生成与评分，产出三组配对比较。默认配置是 **42 条 dev 的开发 pilot**。SFT 读取 train/dev，GRPO 的训练奖励仅使用完整 train bundle；test 不参与默认开发实验。

本入口的代码和契约测试不代表已经运行 Qwen3.5-2B 权重实验。完整实验只有在实际 GPU/模型/容器阶段全部通过后才会写入 `status=completed` 与 `model_quality_comparison=true`。

## 准备与执行

使用独立 Python 3.12 环境，先选择与实际 GPU 驱动相容的 PyTorch 2.9.1 CUDA wheel，再安装本项目固定的训练依赖。CPU 哈希锁文件只适合 CPU CI，不可用于 GPU。详细环境要求见 [compute.md](compute.md)。

```bash
python -m pip install -e '.[train]'
posttrainlab doctor --training --require-gpu
docker pull python@sha256:1475c4f5b6bcb7d35e57661d6f5d7429ec4041275633c15f2b49350ac898276d
posttrainlab fetch-data --source configs/datasets/mbpp_sanitized.json --destination datasets/raw/mbpp-sanitized.json
posttrainlab prepare-data --source configs/datasets/mbpp_sanitized.json --raw datasets/raw/mbpp-sanitized.json --destination datasets/mbpp_sanitized_v1
cmp datasets/mbpp_sanitized_v1/admission_manifest.json evidence/mbpp-admission-2026-12-03.json
posttrainlab --output outputs/experiment-preflight.json experiment \
  --config configs/qwen35_2b_grpo_experiment.json \
  --run-dir runs/qwen35-base-sft-grpo-dev --check-only
posttrainlab --output outputs/experiment-result.json experiment \
  --config configs/qwen35_2b_grpo_experiment.json \
  --run-dir runs/qwen35-base-sft-grpo-dev
```

源码必须已提交且干净。所有输出使用新目录；失败目录保留以便定位，不自动覆盖或恢复。`--check-only` 验证配置一致性、数据来源与 train/dev 内容、源码身份；启用 GRPO 时，还通过与实际 bundle 准备共享的代码验证完整 train verifier、许可证、官方 train ID 和批次是否会丢掉尾部任务。这个入口不加载权重，不检查显存，不创建实验目录，不打开 test 内容。硬件和 Docker 检查在实际执行的前两个阶段完成。

配置中的文件路径相对于配置文件所在目录解析。基模、SFT、GRPO 必须具有相同模型 revision，训练/重载/评测使用相同精度与设备，三个策略的生成预算与冻结协议完全一致。GRPO 继续训练现有 SFT adapter，LoRA 的 rank、alpha、dropout 和 target modules 必须一致。基模配置不能预先携带 adapter 或 reload 报告。

旧的 `configs/qwen35_2b_sft_experiment.json` 仍只执行基模/SFT 对照。新的 `configs/qwen35_2b_grpo_experiment.json` 在同一 schema 1 中增加 `grpo_config: "qwen35_2b_grpo_train.json"`。该字段省略时保留旧行为；空字符串、`null` 或布尔值均不能启用或跳过 GRPO。

## 执行阶段与证据

| 阶段 | 实际动作 | 失败行为 |
|---|---|---|
| `doctor` / `sandbox` | 检查训练依赖、请求的 CUDA 设备、实际 Docker 镜像与执行器 | 在模型加载前停止 |
| `freeze_tasks` | 冻结完整指定划分、公共签名与私有 verifier | 不缩减任务数 |
| `base_generation` / `base_evaluation` | 同一预算逐题生成、隔离评分 | 基础设施故障使评测无效 |
| `sft` | 真实梯度更新、完整 adapter/checkpoint、保存前数值探针 | 保存已有诊断，不记为已完成训练 |
| `reload` | 新解释器重建基座与 adapter，核对参数和原始探针 | 不进入 SFT 后评测 |
| `sft_generation` / `sft_evaluation` | 加载验证后的 adapter，同任务同协议评测 | 不汇总不完整结果 |
| `comparison` | 配对逐题胜负、置信区间、McNemar 与 token 成本 | 身份、运行环境或预算不一致即拒绝比较 |
| `freeze_rl_tasks` | 冻结完整 train-only 奖励任务，独立于 dev/test 评分 bundle | 缺失或改变 train verifier 即停止 |
| `grpo` | 从上述已验证 SFT adapter 开始真实采样、Docker 奖励和梯度更新 | 基础设施故障或无有效更新不能记为成功训练 |
| `grpo_reload` | 独立解释器核对 GRPO 最终保存前探针及参数 | 数值不一致或 fixture 证据不能进入后续生成 |
| `grpo_generation` / `grpo_evaluation` | 加载已验证 GRPO adapter，在原始完整评分 bundle 上生成和评分 | 不重新筛选、缩减或更换评分任务 |
| `comparison_sft_grpo` / `comparison_base_grpo` | 同协议比较 SFT→GRPO 与基模→GRPO | 任一不完整或身份不一致则整体实验失败 |

最后七个阶段仅在提供 `grpo_config` 时执行。训练时的随机采样设置服务于 GRPO 优化；三个策略在评测时均使用同一冻结的贪心解码配置。训练奖励不参与保留集统计。

每个阶段都通过独立 Python 子进程运行，退出后才开始下一个模型阶段，避免在父进程中同时保留基模、训练器和重载模型。子进程用参数数组启动，日志写入文件；JSON 报告从独立文件读取，不从混杂训练日志的 stdout 猜测。

`experiment_manifest.json` 保存阶段顺序、返回码、实际耗时、日志与报告 SHA256、原始输入与生成产物的哈希，以及实际配对比较结果。`comparisons` 的键为 `base_vs_sft`、`sft_vs_grpo`、`base_vs_grpo`；为兼容旧调用方，`comparison` 仍指向基模/SFT 对照。每份配对报告同时保留两侧 pass@1、逐题胜负、配对区间与实际 completion token 成本。

每个阶段前后重新检查输入与源码，已经冻结的产物不能在后续阶段被修改。训练 verifier 从初始 preflight 起纳入哈希保护；生成配置明确绑定各自的训练报告和独立 reload 报告。任一后续阶段失败，已完成的局部报告会保留，但整个实验的 `model_quality_comparison` 仍为 `false`。只有全部计划阶段成功后，整体才能标记 `completed`。manifest 的自哈希用于一致性校验，不是第三方签名。

默认每阶段上限 7200 秒，可显式设置为 60–21600 秒。超时先通知子进程组中止；受控 CLI 将 SIGTERM 转成可执行清理的中断，给 Docker 清理逻辑最多 45 秒，再执行有界强制终止。超时阶段始终标记失败，记录是否强杀，且不宣称容器清理已验证；强杀或机器断电可能留下容器，需要通过实际运行记录检查。不会按名字前缀批量删除其他运行的容器。异常终止可能留下 `running` 的部分报告，此时不得将其视为成功，也不得直接复用输出目录。

每个训练阶段另存 optimizer checkpoint，但**本版本没有验证断点续训**。数值重载验证不等于优化器续训验证。

## 在 GitHub 云端执行

自动 CI 使用 GitHub Linux CPU runner，验证真实微型模型 SFT/GRPO、Docker 奖励和全部参考程序。它不需要本地 GPU。

另提供 `PostTrainLab manual GPU experiment` 手动 workflow。它要求预先配置 `self-hosted, linux, x64, posttrainlab-gpu` 标签的受控云端 GPU runner，以及已安装的 Python 3.12、匹配驱动的 CUDA PyTorch、完整训练依赖、Docker 和足够磁盘。这个 workflow **不会创建或租用 GPU**；仓库中有该文件不代表已有可用 runner。

该 workflow 只接受 main 上的手动运行，不由 PR 或 push 触发。默认 `run_grpo=true`，使用三策略实验配置，完成基模/SFT/dev 对照、同步 GRPO、GRPO 独立重载、同协议生成评分和三组配对报告；显式选择 `run_grpo=false` 时仅执行基模/SFT 对照。结果、日志、生成记录和 adapter 上传为 Actions artifact。权重缓存与云实例费用由实际 runner 配置决定。

GRPO 的训练报告、奖励 ledger、rollout、参数更新证据与保留集评分分别保存。当前 CPU/Docker 验收验证软件链路；它不能替代实际 Qwen3.5-2B GPU 训练实验，也不能用训练奖励上升替代保留集能力结论。

## 统计解释

dev 结果用于调试、预算选择和模型选择。正式 test 应在配置与模型选择冻结后，通过显式 `split=test` 的实验配置运行；反复观察 test 后调参不能继续把它称为未使用保留集。

现有比较针对同一任务集计算配对差值。一次实验只有一个 SFT seed 和一个 GRPO seed，manifest 明确记录 `training_seed_replicates=1`；它不证明多训练种子稳定性。三组配对报告没有做多重比较校正，不能因为其中任意一个 `p<0.05` 就宣称模型整体显著胜出；manifest 的 `overall_winner_claimed` 固定为 `false`。逐题配对差值、置信区间和原始胜负数应一起查看。

模型 checkpoint 已经过上游后训练，本文的“基模”指固定的实验起点，并不宣称它是原始预训练 base。MBPP 是历史公开基线，训练流程中的划分隔离也不能排除预训练污染。SFT→GRPO 与基模→GRPO 的差异也不能单独归因于某个 GRPO loss 设置；算法归因需要匹配预算与种子的消融实验。
