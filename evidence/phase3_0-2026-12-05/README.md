# Phase 3.0 / v0.8.0 云端代码修复验收

本归档保存 **2026-12-05** 的实际 GitHub Actions 证据。新增完整程序多轮修复、公开反馈/终态评分隔离、严格成本记录和最终回答监督准备；所有结果均为软件验收，**没有完整预训练模型的能力增益结论**。

- 实现提交：[0a3a09d320eaf8dfc33c290c4b315e1351289d8f](https://github.com/volcano-code/PostTrainLab/commit/0a3a09d320eaf8dfc33c290c4b315e1351289d8f)。
- 实现 tree：`a6f847754d8f595d65e3c9092a95068f694fe2e1`。
- 源码 CI：[47494832015](https://github.com/volcano-code/PostTrainLab/actions/runs/47494832015)，**8/8 jobs success**。新增 `repair-cpu`；原有 CPU、SFT、DPO、GRPO、Qwen3.5 与隔离评测同时通过。
- 完整元数据见 [github_metadata.json](github_metadata.json)，派生摘要见 [summary.json](summary.json)。具体协议见 [code_repair.md](../../docs/code_repair.md)。

## 实际执行结果

| 检查 | 原始结果 | 解释 |
|---|---|---|
| Python 3.11 / 3.12 契约 | 各收集 450 项，449 执行通过，1 项因未安装训练依赖跳过 | `repair-cpu` 另在真实训练依赖下执行 27 项 policy/SFT 测试，包含该 tokenizer 测试 |
| 多轮集成检查 | 25/25 通过 | 参考程序、实际 Docker、随机模型和标签准备的联合验收 |
| train 全量参考修复 | 119/119；每题 2 轮 | 首轮故意抛错，第二轮使用原参考程序；属于已知答案执行检查 |
| 参考修复 Docker 调用 | 238 次公开执行，119 次终态评分 | 合计 357 次；不是 357 次模型调用 |
| 保留原始任务 | 119 train / 42 dev / 257 test | 全量冻结，无选择性剔除任务 |
| 成功 train 样本导出 | 119 个 episode → 119 条样本，权重各 1 | 历史错误输出仅作上下文；数据仍明确为 reference fixture |
| 真实随机 tiny Qwen2 | 两次 `model.generate`，各生成 8 tokens | 输入 785 → 963 tokens；两轮均为无效 Python，公开 Docker 调用为 0 |
| 最终回答监督 | 1009 总 tokens，976 个上下文 tokens 屏蔽，33 个目标 tokens | 使用真实 tokenizer 与 chat template；未执行优化器更新 |
| 模型 loss / 独立 CE | 均为 `5.587625026702881`，差 `0.0` | 真实 forward 的标签接口检查，不是训练收敛结果 |

公开反馈场景实际覆盖：**断言失败→修复成功；公开通过但保留测试失败；工具额度耗尽；无效程序→修复；候选程序超时→修复**。最终评分始终在交互停止后执行，不进入后续 policy prompt。完整记录分别位于 raw 下的对应场景目录。

训练集共有 119 条公开断言和 272 条终态断言。`mbpp:799` 的终态区域含 1 条上游重复断言，原样保留并计数；dev 为 42/84，test 为 257/519。断言条数不能解释为独立样本数。所有断言都来自历史公开数据，“保留”仅指本执行协议中的可见性隔离。

## 原始文件与完整性

归档 **126 份未改写的 JSON/JSONL，共 3,297,936 bytes**，来自三个 GitHub artifact：

| Artifact | ID | ZIP SHA256 |
|---|---|---|
| phase30-repair-cpu-evidence | 15922325577 | `3eba5d806a173f8550ad7c8ce5af1fdd42a6cff8929c955e7972474bc46cf9cc` |
| phase0-python-3.11 | 15922290433 | `cac00a41e7b740696d7582e46602c0bf34db04468f11ce53f76b02fa8768d5b5` |
| phase0-python-3.12 | 15921514686 | `821b3feb5c7ad53a6300f5f9b65fe3eaf2930127762540edbf751c16d207f39d` |

下载时逐个核对 GitHub 提供的 ZIP digest 和大小，三个均匹配。每个 ZIP 成员的路径、大小、SHA256 及归档状态见 [zip_member_index.json](zip_member_index.json)。其他五个 job 的成功状态与 artifact digest 保留在 GitHub 元数据中，未重复复制其已有阶段的大量原始报告。

本 Git 归档排除了两个非 JSON 成员：随机小模型的 `model.safetensors`（144,920 bytes）和 `chat_template.jinja`（184 bytes）。完整 ZIP 在该 Actions run 的保留期内可下载。raw 归档足以核对执行账本与摘要，不能独立重跑模型生成或重新渲染全部 tokenizer 标签；这项限制不会被 `token_supervision_verified` 字段消除。

可直接查看：

- [25 项云端验收](raw/phase30-repair-cpu-evidence/repair_check.json)
- [119 题逐回合执行记录](raw/phase30-repair-cpu-evidence/train_reference_run/episodes.jsonl)
- [与终态结果分离的公开轨迹](raw/phase30-repair-cpu-evidence/train_reference_run/public_traces.jsonl)
- [最终目标样本导出](raw/phase30-repair-cpu-evidence/train_reference_export/repair_sft_examples.jsonl)
- [真实模型两轮原始 token](raw/phase30-repair-cpu-evidence/tiny_run/episodes.jsonl)
- [实际监督掩码与独立交叉熵记录](raw/phase30-repair-cpu-evidence/supervision_check.json)

## 独立复核与复现

独立脚本仅使用标准库，不调用生产控制器判断是否通过。它重算 episode/file 哈希、公共消息连续性、预算、完整任务覆盖、终态调用次数和样本权重，核对 CI 保存的交叉熵与标签计数。它**不从缺失的权重重新计算 loss**。

```bash
python scripts/audit_phase30_artifacts.py \
  --artifact-dir evidence/phase3_0-2026-12-05/raw/phase30-repair-cpu-evidence \
  --output outputs/phase30-independent-audit.json
```

已执行 **14/14 项检查通过**；完整下载目录与 raw JSON 目录的检查结果、指标、114 份输入文件的总 fingerprint 一致。结果见 [independent_audit.json](independent_audit.json)。运行完整云端验收需要 hash-locked CPU 环境、准入 MBPP 数据及真实 Docker：

```bash
python scripts/check_code_repair.py \
  --admission datasets/mbpp_sanitized_v1/admission_manifest.json \
  --output-dir outputs/code-repair
```

## 尚未得到的研究证据

本轮没有训练生产多轮 SFT，没有接通 TRL/verl 在线多轮 RL rollout，也没有行为 logprob 或原始 token 连续性保证。随机模型本轮没有解决任务；参考程序成功率不能替代模型分数。完整 Qwen3.5-2B GPU 实验、同预算策略对照、新鲜任务与多训练种子结果仍需另行执行。
