# Phase 3.2 · 单卡基线和可审计的双反馈实验

目标是验证在相同的公开题面、首答和重试上限下，具体状态提示相对只告知失败的增量。先用完整 42 题 dev 调试。257 题 test 留待模型、适配器、预算、比较对象、失败处理和评测代码冻结后独立验证。旧的 MBPP 公开题可能被模型见过，结果只适用于本项目派生协议。

## 离线检查

使用 Python 3.12 在仓库根目录运行，所有目标文件与目录应新建。已存在的运行不得覆盖。

```bash
python scripts/check_phase32.py --output outputs/phase32-plan.json
python scripts/check_phase0.py --output outputs/phase32-checks.json
python evidence/phase3_1-2026-12-07/verify_archive.py
```

[研究清单](../configs/phase32_study.json)锁定模型、数据准入摘要、训练与解码配置、主要比较和成本口径。离线预检只读清单与元数据。更新研究计划时需审查输入差异和新的 study ID，保留旧版本。四策略 dev 预算上限为 168 条评测序列、476 条偏好候选和 128 条单卡 GRPO 候选，共 772 条。双反馈每题最多 5 条，开发集 210 条、测试集 1285 条。以上均不含单步验收、输入重算、训练与重试开销。

## 软件验证

安装可编辑包、准备固定 [Docker 镜像](../configs/mbpp_code_eval_v1.json) 后运行。上一阶段的单轮和修复命令继续可用。

```bash
python scripts/check_paired_repair.py --output-dir outputs/paired-check
posttrainlab compare-repair --run outputs/paired-check/docker/paired_run.json --allow-fixture
```

在已锁定的 CPU 训练环境下，可在新目录另跑一次并加 `--tiny`。脚本策略故意让详细提示组修对一道题，另两道题分别为首轮全对和公开通过但终判失败。随机小模型独立验证真实生成和 token 计量，不保证生成有效程序。两类输出都标明 software_fixture，不能用作模型成绩。生产命令没有注入脚本策略的入口。

## 真实模型的第一组对照

先按 [GPU 环境](gpu_readiness.md) 准备依赖锁、模型、数据和 Docker。优先执行真实单步验收，再以干净源码、全新输出和独立 LoRA 开始单轮训练。单步适配器不复用。

```bash
posttrainlab gpu-doctor
python scripts/check_gpu_runtime.py --admission datasets/mbpp_sanitized_v1/admission_manifest.json --output-dir runs/phase32-gate
posttrainlab experiment --config configs/qwen35_2b_sft_experiment.json --run-dir runs/phase32-base-sft
```

起点为已后训练的 Qwen3.5-2B。16 步只是试跑，记录实际训练曝光和显存。单轮 SFT 与起点在同一协议上分别生成 42 条。DPO 和 GRPO 可通过已有四策略实验单独探索，二者从同一已验证的单轮 SFT 初始化。相同推理上限无法证明训练成本相同。无可配对题时停止 DPO。GRPO 检查混合奖励组、截断和非零梯度。

## 双反馈开发集

单轮评测不展示断言，修复协议在首轮就提供一条公开断言。不得用两种协议的分数差回答反馈是否有效。先冻结 dev 修复输入。

```bash
posttrainlab prepare-code-eval --admission datasets/mbpp_sanitized_v1/admission_manifest.json --protocol configs/mbpp_code_eval_v1.json --split dev --output-dir datasets/phase32-dev
posttrainlab prepare-code-repair --source-bundle datasets/phase32-dev/bundle_manifest.json --protocol configs/mbpp_repair_v1.json --output-dir datasets/phase32-repair-dev
```

主实验使用同一个独立重载通过的单轮 SFT。以 [修复生成配置](../configs/qwen35_2b_repair_generation.json) 为模板，在新的配置中加入配套的 `sft_run` 和 `sft_reload` 相对路径，保持解码与预算不变。检查实验清单和适配器指纹。使用未经微调的固定起点做探索时可直接使用原配置，结果单独标注。以下假定新配置名为 `configs/phase32_sft_repair.json`。

```bash
posttrainlab repair-paired --config configs/phase32_sft_repair.json --bundle datasets/phase32-repair-dev/repair_manifest.json --run-dir runs/phase32-sft-paired
posttrainlab --output outputs/phase32-sft-comparison.json compare-repair --run runs/phase32-sft-paired/paired_run.json
```

- A（left）收到统一失败提示。B（right）收到允许的公开状态、计数和失败序号。两者保留先前程序。每题只生成一次首答并复用公开执行结果，只有公开失败才分叉。冻结顺序下偶数索引先执行 A，奇数索引先执行 B。环境故障中止本次运行，保留失败记录，不生成有效配对报告。
- 两组分别承担首轮的逻辑预算，最多各三轮，每轮 512 个新 token，累计不超过 1536。时间上限是派发期限，另一支使用的时间不计入本支。公开通过后停止，每支最多一次终判。终判不回传。自然通过首轮时共享完整结果。截断在分母内，奖励保留为空。
- `paired_run.json` 包含协议、冻结清单、策略身份和配对结果。控制器的 `pairs.jsonl` 和 `bundle/` 含私有评分材料，不能用作模型上下文。仅 `public_traces.jsonl` 提供可见交互。双组产物不得通过原单组训练导出入口消费。
- `compare-repair` 重新验证逐题记录、反馈内容、身份、成本、完整覆盖和摘要。主指标是 B 减 A 的最终成功率差，分母包括首答已对和截断题。恢复率仅在首轮公开失败的题目上计算，分母为零时留空。报告按题 bootstrap 95% 区间、精确 McNemar 检验、公开通过而终判失败、逐题净胜与实际调用成本。题目相关性、训练种子波动不在该区间内。相同上限不保证相同实际使用量。
