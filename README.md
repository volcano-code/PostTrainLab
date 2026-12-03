# PostTrainLab

**Budget-aware post-training for verifiable multi-turn agents.**

面向大模型算法研究的可复现实验项目：在固定生成 token、工具调用和训练计算预算下，研究后训练如何提升多轮任务成功率、失败恢复与泛化能力。

## 当前状态：Phase 1 数据准入与 SFT 集成

在 Phase 0 的数据、轨迹、评测和实验身份检查之上，已实现真实公开数据准入、**TRL v1.19.0 的 SFT 训练适配器**、LoRA 参数更新与 checkpoint 验证，以及独立的真实 tokenizer 检查。

MBPP sanitized 427 条原始任务经过固定规则准入后，得到 **119 train / 42 dev / 257 test**。CPU 集成测试通过实际 SFTTrainer 对微型随机 Qwen2 执行 **2 次优化器更新**，验证梯度、参数变化、Adam 状态和同一基座上的适配器重载。这是训练软件证据。**Qwen3.5-2B 完整权重训练、代码通过率提升和 RTX 5090 D 显存适配仍待 GPU 实测。**

## 快速验证（CPU，无需下载模型）

```bash
python scripts/check_phase0.py --output outputs/phase0-report.json
```

也可安装命令行入口：

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
posttrainlab doctor
posttrainlab check-config configs/qwen35_2b_grpo_pilot.json
posttrainlab check-evidence evidence/upstreams-2026-12-01.json --as-of 2026-12-01
```

`check-evidence` 校验保存的证据，不自动联网；`--as-of` 明确查询日期。要判断是否仍新鲜，请传当天日期并重新核验过期来源。

## 真实训练软件验证（Python 3.12 / CPU）

```bash
python3.12 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install --require-hashes -r requirements/train-cpu.lock
python -m pip install --no-build-isolation --no-deps -e .
posttrainlab doctor --training
python scripts/smoke_sft.py --output-dir outputs/sft-cpu-smoke
```

测试在本地生成随机小模型与 fixture 数据，不下载预训练权重；通过同一个 SFT 适配器执行训练、保存和数值重载，报告明确标记 `software_fixture`。CPU 锁文件包含完整传递依赖、wheel 哈希和 PyTorch CPU 下载源，**不能用于 CUDA 环境或 Python 3.11**。重新执行时请使用新的输出目录。

## 已实现的能力

| 模块 | 实际行为 | 不能由此证明的事 |
|---|---|---|
| `fetch-data` / `prepare-data` | 固定 URL、SHA256、许可署名；跨划分 prompt/AST 重复隔离；verifier 与 SFT 数据分离 | MBPP 是历史公开基线，不能排除预训练污染 |
| `sft` | 真实 TRL/PEFT 优化；回答标签；LoRA 实际命中；梯度、参数变化和 optimizer checkpoint | 2B/GPU pilot 仍需实际设备运行；没有能力提升结论 |
| `smoke_sft.py` | CPU 实际更新小模型，保存 Adam 状态、重载相同基座与 adapter、比较 logits | 软件数值集成，不是预训练模型实验 |
| `check_sft_tokenizer.py` | 固定 Qwen tokenizer；全量 train/dev 模板、前缀和长度检查 | 不验证模型 forward、CUDA 或任务完成率 |
| `data-audit` | 流式 JSONL、来源/许可标签、文件哈希、全文件 ID、prompt 和任务组跨 split 泄漏检查 | 语义近重复清除、许可证法律结论、真实数据质量 |
| `trajectory-audit` | token/role/loss mask/logprob 对齐；工具观察排除；终止/截断；上下文变换声明；episode 去重 | 实际 tokenizer 对齐或行为策略概率来源真实 |
| `summarize-eval` | 每题一次尝试、统一模型/协议、pass@1、Wilson 区间、任务族宏平均、token/工具成本 | 模型运行完成或种子间方差；本模块只汇总输入记录 |
| `plan` | 配置、模型 revision、数据、协议、Git SHA、环境版本组成不可变身份 | 计划已经执行、数据经过语义审查、训练可装入显存 |
| `doctor` | CPU 基础能力；按需检查训练导入、CUDA 设备 | 梯度更新正确性、模型性能、显存峰值 |

数据中的 `synthetic` 表示内容是否合成，`fixture` 表示是否仅供软件测试，两者含义不同。测试样例必须用 `--allow-fixture` 才能生成计划，产物始终标记为 fixture。

## 如何使用真实数据

已接入固定来源的 MBPP sanitized。以下命令在已提交且干净的源码 checkout 中运行，数据和输出目录已加入 Git 忽略规则：

```bash
posttrainlab fetch-data \
  --source configs/datasets/mbpp_sanitized.json \
  --destination datasets/raw/mbpp-sanitized.json
posttrainlab prepare-data \
  --source configs/datasets/mbpp_sanitized.json \
  --raw datasets/raw/mbpp-sanitized.json \
  --destination datasets/mbpp_sanitized_v1
posttrainlab --output outputs/sft-preflight.json sft \
  --config configs/qwen35_2b_sft_pilot.json \
  --admission datasets/mbpp_sanitized_v1/admission_manifest.json \
  --run-dir runs/qwen35-2b-sft-pilot --check-only
python scripts/check_sft_tokenizer.py \
  --config configs/qwen35_2b_sft_pilot.json \
  --admission datasets/mbpp_sanitized_v1/admission_manifest.json \
  --output-dir outputs/qwen35-tokenizer
```

`--check-only` 校验来源、文件、配置和源码身份，不下载模型、不运行训练。tokenizer 检查只下载同一固定模型 revision 的分词器与模板；它不加载权重，也不读取测试集内容。完整 GPU 命令与验收见 [SFT 文档](docs/sft.md)，数据来源与隔离规则见 [MBPP 文档](docs/data_mbpp.md)。

自有数据则按 [数据与轨迹契约](docs/data_contracts.md) 生成 JSONL；以下是通用审计与计划接口示例，文件应由实际数据流程提供：

```bash
posttrainlab data-audit datasets/train.jsonl datasets/dev.jsonl datasets/test.jsonl --allowed-license Apache-2.0
posttrainlab trajectory-audit runs/rollouts.jsonl
posttrainlab summarize-eval runs/test-results.jsonl
posttrainlab --output runs/experiment-plan.json plan \
  --config configs/qwen35_2b_grpo_pilot.json \
  --protocol configs/evaluation_protocol.json \
  --data datasets/train.jsonl datasets/dev.jsonl datasets/test.jsonl
```

`plan` 要求干净且已提交的 Git 工作区，拒绝覆盖已有报告。上述数据与结果文件由真实实验产生；仓库不伪造这些文件。`examples/fixtures/` 仅验证软件契约。

## 技术选型与边界

- 主训练底座：Hugging Face TRL **v1.19.0 / 2026-11-25**，commit `39c749ed9ce139c594b4e8540fecd0b3cbcf19c9`。
- 当前 SFT API 环境：[Transformers v5.25.1](https://github.com/huggingface/transformers/releases/tag/v5.25.1)、PEFT 0.22.0、datasets 5.2.0；完整 CPU 依赖见锁文件，CUDA 独立验证。
- 规模化候选：verl **v0.9.1**，未来独立环境验证，避免混用 main 的迁移中 API。
- 评测参考：lm-evaluation-harness，接入标准任务时冻结 task config、数据和版本。
- 单卡候选：Qwen3.5-2B；4B 为迁移验证。旧 Qwen3-1.7B 仅作历史 dense 对照，不能称为最新模型。
- 本地默认同步 GRPO。TRL AsyncGRPO 采用独立训练/生成 GPU，作为可选远程多 GPU 路径。
- TraceCredit 是研究假设，未声称新算法或有效性；我们将检验信用分配和轨迹权重在等预算条件下的作用。
- MBPP 是用于调通数据与训练链的历史基线。后续研究将加入新鲜保留集与多轮工具环境，不能因训练库较新，就将旧数据集称为前沿评测。

所有上游 Star、许可证、日期和 commit 见 [上游表](UPSTREAMS.md) 和 [机器可读快照](evidence/upstreams-2026-12-01.json)。本仓库没有把八个框架全部集成，也未重新包装其代码。

## 文档

- [2026-12-03 云端实测报告归档](evidence/phase1-2026-12-03/README.md)
- [SFT 实现、运行与验收](docs/sft.md)
- [MBPP 来源、去重与准入协议](docs/data_mbpp.md)
- [2026-12-01 技术与招聘审计](docs/technology_audit_2026-12-01.md)
- [架构与研究问题](docs/architecture.md)
- [阶段路线与可核验交付](docs/roadmap.md)
- [数据与轨迹契约](docs/data_contracts.md)
- [训练环境和显存预算](docs/compute.md)

## 开源说明

自有代码使用 Apache-2.0。依赖、模型、数据分别遵守各自许可证；详见 [NOTICE](NOTICE) 与上游证据。开源贡献必须基于真实复现、定位和修改，不以 Issue/PR 数量代替质量。

