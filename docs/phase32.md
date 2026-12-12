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

默认门槛逐元素核对 BF16 缓存与完整计算的 logits，绝对与相对容差都为 0.02。失败时保留原记录。Phase 3.2 另有仅供贪心 dev 探索的 `--greedy-dev` 入口，需使用新目录。它重做真实单步和独立重载，保留原始 `cached_logits_match`，并将 `gpu_canary_verified` 保持为 false。仅当 `greedy_dev_verified` 为 true 时才沿此路径运行两策略和双反馈 dev，不能据此放行终测、DPO、GRPO 或宣称 BF16 全词表对齐。

该诊断在首次发现 BF16 逐元素差异后设计。对固定的无评分提示连续检查 3 个决策，每一步要求生成结果、CUDA BF16 的完整和缓存路径、CPU FP32 的完整和缓存路径共五者下一 token 相同。各路径 logits 必须有限，BF16 两路径概率分布的总变差距离至多 0.02，FP32 的逐项最大绝对误差至多 0.0001。CPU 使用同一批已加载的权重提升到 FP32，并不恢复权重原有精度。阈值是这次工程诊断的决定，无法代表其他提示或正式评测的一致性。额外预留约 10 GiB 系统内存。

起点为已后训练的 Qwen3.5-2B。16 步只是试跑，记录实际训练曝光和显存。单轮 SFT 与起点在同一协议上分别生成 42 条。DPO 和 GRPO 可通过已有四策略实验单独探索，二者从同一已验证的单轮 SFT 初始化。相同推理上限无法证明训练成本相同。无可配对题时停止 DPO。GRPO 检查混合奖励组、截断和非零梯度。

## 双反馈开发集

单轮评测不展示断言，修复协议在首轮就提供一条公开断言。不得用两种协议的分数差回答反馈是否有效。使用同一个独立重载通过的单轮 SFT，先复核原始实验，再在新目录冻结 dev 修复输入。保留原来 10 个阶段的文件和路径。

```bash
python scripts/check_repair_tokenizer.py --output outputs/phase32-tokenizer.json
python scripts/analyze_single_turn_dev.py --experiment runs/phase32-base-sft/experiment_manifest.json --output outputs/phase32-single.json
python scripts/prepare_paired_dev.py --experiment runs/phase32-base-sft/experiment_manifest.json --output-dir runs/paired-dev-inputs
posttrainlab repair-paired --config runs/paired-dev-inputs/generation.json --bundle runs/paired-dev-inputs/bundle/repair_manifest.json --run-dir runs/paired-dev-inputs-run
posttrainlab --output outputs/phase32-sft-comparison.json compare-repair --run runs/paired-dev-inputs-run/paired_run.json
```

- 手动云端工作流需可信主分支和带 `posttrainlab-gpu` 标签的专用 runner。选择 `canary_only=false`、`run_paired_dev=true` 会依次执行单步、两策略评测和双反馈开发集，忽略 DPO 与 GRPO 开关。默认仍只跑单步。该入口不执行终测。
- 锁定版本的 Qwen 模板会在后续用户消息出现时删除历史空思考块。修复模式按模板 SHA-256 精确匹配，使用 `qwen35_empty_thinking_v1` 在每段历史回答保留该块，禁用从代码中提取思考内容。原始模板和实际模板的摘要分别记录。首轮无改动。对每次重编码严格检查已完成前缀。原始生成 token 与历史文本重新编码不保证逐个相同，不能据此进行在线强化学习。
- `analyze_single_turn_dev.py` 用两份完整评分与生成记录复算净胜、状态分布、耗时、训练曝光和峰值，仅报告可观测错误。输入与输出 token 单列。断言失败不自动判定为逻辑错误。`prepare_paired_dev.py` 复核同一份实验、训练来源、独立重载、适配器文件和全部 42 道 dev 题，生成 `paired_inputs.json`、`generation.json` 与修复任务包，不重训或加载模型。
- A（left）收到统一失败提示。B（right）收到允许的公开状态、计数和失败序号。两者保留先前程序。每题只生成一次首答并复用公开执行结果，只有公开失败才分叉。冻结顺序下偶数索引先执行 A，奇数索引先执行 B。环境故障中止本次运行，保留失败记录，不生成有效配对报告。
- 两组分别承担首轮的逻辑预算，最多各三轮，每轮 512 个新 token，累计不超过 1536。时间上限是派发期限，另一支使用的时间不计入本支。公开通过后停止，每支最多一次终判。终判不回传。自然通过首轮时共享完整结果。截断在分母内，奖励保留为空。
- `paired_run.json` 包含协议、冻结清单、策略身份和配对结果。控制器的 `pairs.jsonl` 和 `bundle/` 含私有评分材料，不能用作模型上下文。仅 `public_traces.jsonl` 提供可见交互。双组产物不得通过原单组训练导出入口消费。
- `compare-repair` 重新验证逐题记录、反馈内容、身份、成本、完整覆盖和摘要。主指标是 B 减 A 的最终成功率差，分母包括首答已对和截断题。恢复率仅在首轮公开失败的题目上计算，分母为零时留空。报告按题 bootstrap 95% 区间、精确 McNemar 检验、公开通过而终判失败、逐题净胜与实际调用成本。题目相关性、训练种子波动不在该区间内。相同上限不保证相同实际使用量。

## CPU 上的真实训练题诊断

若显存不足，已缓存权重的机器可以使用 FP32 和完整起点模型，预留足够的系统内存。该命令只验证真实训练题的生成、反馈和执行。不会加载试跑适配器，也不会写训练数据或产生开发集成绩。

```bash
OMP_NUM_THREADS=8 python scripts/probe_train_feedback.py --admission datasets/mbpp_sanitized_v1/admission_manifest.json --output-dir runs/phase32-train-cpu
posttrainlab compare-repair --run runs/phase32-train-cpu/probe/paired_run.json
```

在 119 条训练记录上，按 `canonical_sha256(["phase32-train-v1", task_id])` 从小到大预选 4 题，生成之前保存题号。复核时从完整快照重新选择同一组题。覆盖情况仅针对这 4 道训练题。历史断言、私有结果和控制器材料都不应充作求职展示中的泛化证据。

## 已完成的试跑与离线复算

[开发集结果](../evidence/phase3_2-dev-2026-12-12/README.md)保留两组对照及其统计口径。已完成的实验在本机运行，GitHub Actions 复查逐题表和软件契约。可在完整实验目录内复算，也可把下列文件拷贝到新的机器，其余模型和训练文件无需随行。

- 单轮实验目录内保留 `base_evaluation/` 和 `sft_evaluation/`，各含 `evaluation_manifest.json` 和 `results.jsonl`。
- 双反馈目录内保留 `paired_run.json`、`pairs.jsonl`、`public_traces.jsonl` 和完整的 `bundle/`。其中含控制器的评分材料，不能用作模型上下文。
- 可选参数 `--starting-paired` 指向同一协议下起点模型的 `paired_run.json`，需要同样的目录结构。输出单独标明事后探索，跨策略不要求首答一致。

```bash
python scripts/replay_phase32_dev.py --pilot runs/phase32-base-sft --paired runs/paired-dev-inputs-run/paired_run.json --output outputs/phase32-replay.json
```

该命令重算单轮与双反馈比较，交叉核对原始 dev 分区、清单、模型、适配器、独立重载标识、解码与执行环境。它复核已记录的数据，不重跑训练或候选程序。若需从单轮实验继续**运行**双反馈，仍使用完整原目录与 `prepare_paired_dev.py`。
