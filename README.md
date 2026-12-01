# PostTrainLab

**Budget-aware post-training for verifiable multi-turn agents.**

面向大模型算法研究的可复现实验项目：在固定生成 token、工具调用和训练计算预算下，研究后训练如何提升多轮任务成功率、失败恢复与泛化能力。

## 当前状态：Phase 0 软件基础设施

已实现数据准入、轨迹完整性检查、独立评测结果汇总、实验身份与环境诊断。选定 **TRL v1.19.0** 为主训练 API；其他训练框架作为有出处的参照与后续扩展。

**尚未运行真实模型训练，也没有模型提升、吞吐提升或 RTX 5090 D 显存适配结论。** `train` extra 是锁定的上游依赖入口；本版本不提供假训练器。GPU 训练适配器和完整传递依赖锁定属于 Phase 1。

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

## 已实现的能力

| 模块 | 实际行为 | 不能由此证明的事 |
|---|---|---|
| `data-audit` | 流式 JSONL、来源/许可标签、文件哈希、全文件 ID、prompt 和任务组跨 split 泄漏检查 | 语义近重复清除、许可证法律结论、真实数据质量 |
| `trajectory-audit` | token/role/loss mask/logprob 对齐；工具观察排除；终止/截断；上下文变换声明；episode 去重 | 实际 tokenizer 对齐或行为策略概率来源真实 |
| `summarize-eval` | 每题一次尝试、统一模型/协议、pass@1、Wilson 区间、任务族宏平均、token/工具成本 | 模型运行完成或种子间方差；本模块只汇总输入记录 |
| `plan` | 配置、模型 revision、数据、协议、Git SHA、环境版本组成不可变身份 | 计划已经执行、数据经过语义审查、训练可装入显存 |
| `doctor` | CPU 基础能力；按需检查训练导入、CUDA 设备 | 梯度更新正确性、模型性能、显存峰值 |

数据中的 `synthetic` 表示内容是否合成，`fixture` 表示是否仅供软件测试，两者含义不同。测试样例必须用 `--allow-fixture` 才能生成计划，产物始终标记为 fixture。

## 如何使用真实数据

先按 [数据与轨迹契约](docs/data_contracts.md) 生成 JSONL，再执行：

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
- 规模化候选：verl **v0.9.1**，未来独立环境验证，避免混用 main 的迁移中 API。
- 评测参考：lm-evaluation-harness，接入标准任务时冻结 task config、数据和版本。
- 单卡候选：Qwen3.5-2B；4B 为迁移验证。旧 Qwen3-1.7B 仅作历史 dense 对照，不能称为最新模型。
- 本地默认同步 GRPO。TRL AsyncGRPO 采用独立训练/生成 GPU，作为可选远程多 GPU 路径。
- TraceCredit 是研究假设，未声称新算法或有效性；我们将检验信用分配和轨迹权重在等预算条件下的作用。

所有上游 Star、许可证、日期和 commit 见 [上游表](UPSTREAMS.md) 和 [机器可读快照](evidence/upstreams-2026-12-01.json)。本仓库没有把八个框架全部集成，也未重新包装其代码。

## 文档

- [2026-12-01 技术与招聘审计](docs/technology_audit_2026-12-01.md)
- [架构与研究问题](docs/architecture.md)
- [阶段路线与可核验交付](docs/roadmap.md)
- [数据与轨迹契约](docs/data_contracts.md)
- [训练环境和显存预算](docs/compute.md)

## 开源说明

自有代码使用 Apache-2.0。依赖、模型、数据分别遵守各自许可证；详见 [NOTICE](NOTICE) 与上游证据。开源贡献必须基于真实复现、定位和修改，不以 Issue/PR 数量代替质量。

