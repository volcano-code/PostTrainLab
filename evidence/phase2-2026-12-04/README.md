# 2026-12-04：Phase 2.0 云端软件验收

**v0.4.0 的 5 个 GitHub Actions job 全部通过。** 本归档保存 31 份原始 JSON/JSONL，合计 800,442 字节。下载的 5 个 artifact ZIP 全部与 GitHub API 提供的 SHA256 digest 匹配；归档保持报告原始字节，不重写时间、路径、源码 SHA 或失败字段。

- 被验收的源码：[39d378d278b96922f15893246ca87fd95901be56](https://github.com/volcano-code/PostTrainLab/commit/39d378d278b96922f15893246ca87fd95901be56)
- 原始运行：[GitHub Actions 47277621542](https://github.com/volcano-code/PostTrainLab/actions/runs/47277621542)
- 机器可读汇总：[summary.json](summary.json)
- GitHub run/job/artifact 元数据：[github_metadata.json](github_metadata.json)

证据归档提交在这份源码之后；原始报告内的 commit 应保持为被实际运行的 `39d378d…`，不能改成归档提交。

## 实际结果

| 检查 | 实测结果 | 证据边界 |
|---|---|---|
| Python 3.11 / 3.12 | 各 280 项契约测试通过；干净 checkout | 软件契约，不是模型成绩 |
| Docker 隔离 | 26 项通过：25 个容器程序用例与 1 个宿主 canary 检查 | 包含返回值、退出码伪装、资源限制、truthiness 和清理 |
| 完整训练集参考程序 | 119/119，391/391 条断言通过 | 只消费 train；dev/test 内容未打开 |
| 完整测试集参考程序 | 257/257 通过 | 参考程序验证评分器，不能当模型 pass@1 |
| CPU SFT | 2 次优化器更新、16 个 LoRA 张量变化；38 个训练输入 token、8 个监督 token | 随机微型 Qwen2 软件 fixture |
| SFT 独立重载 | 新解释器；16 个可训练张量字节/shape/dtype 一致；所选 logits 最大误差 0.0 | 与保存前原始训练模型探针对比；不等于 optimizer 续训 |
| 错误探针负例 | 在孤立副本上将参考 logits 改为 +1.0 并重绑哈希，重载器仍拒绝 | `ok=false` 是此负例的预期结果，不能删除或改写 |
| CPU 生成 | 3 个任务 × 2 次真实生成，token ID 一致；长度 8/8/2 | 不执行这些随机生成内容，不计能力分数 |
| 参数精度回归 | bf16 基座上保存并加载实际 float32 LoRA，16 个张量字节保持一致 | CPU 诊断；Hub lookup 由本地 fixture 替代，PEFT 加载和前向真实执行 |
| CPU + Docker GRPO | 实际生成 16 个程序，Docker 判为 11 passed / 5 assertion_failed；2 次 Adam 更新、16 个 LoRA 张量变化 | 随机模型与两个整程序 token 的受限词表 fixture；不是自然代码能力实验 |
| 采样 / loss 概率核对 | TRL fused support logprob 与相同支持集的显式 log_softmax 最大误差 `5.960464477539063e-08` | 只验证 fixture 的支持集一致性，不验证 GPU/异步采样 |
| GRPO 保存后重载 | 同一进程中新建基座与 adapter，logits 最大误差 0.0 | 明确 `fresh_process=false`；生产 GRPO 独立重载仍待实现 |
| 生产输入门禁 | 完整基模/SFT/dev 实验与 train-only GRPO 的 check-only 通过 | 没有执行真实 Qwen 权重或 CUDA |

GRPO 的两个奖励组分别是 6/8 和 5/8 个成功样本；这里只核验真实训练链，**没有训练奖励提升结论**。实际优化器训练阶段（含生成与 Docker 奖励）耗时约 5.36 秒，随机微型模型的该数值不能用于估算 Qwen3.5-2B 吞吐或显存。

## 优先查看的原始报告

- [GRPO 全链 smoke](raw/phase2-grpo-cpu-evidence/smoke_result.json)
- [GRPO 训练详情](raw/phase2-grpo-cpu-evidence/training/grpo_result.json)、[实际 rollout](raw/phase2-grpo-cpu-evidence/training/rollouts.jsonl)、[奖励 ledger](raw/phase2-grpo-cpu-evidence/training/rewards.jsonl)、[loss forward 对应关系](raw/phase2-grpo-cpu-evidence/training/loss_forwards.jsonl)
- [SFT 独立重载](raw/phase1-cpu-evidence/outputs/sft-cpu-smoke/reload_verification.json)、[错误探针的预期失败](raw/phase1-cpu-evidence/outputs/sft-cpu-smoke/negative_reload_verification.json)
- [生成与参数精度](raw/phase1-cpu-evidence/outputs/generation-cpu-smoke/smoke_result.json)
- [训练奖励与全部 119 条参考检查](raw/phase2-isolated-evaluation/train-rewards/reward_check.json)、[119 条参考 reward ledger](raw/phase2-isolated-evaluation/train-rewards/full_train_references/reward_ledger.jsonl)
- [26 项隔离检查](raw/phase2-isolated-evaluation/sandbox-report.json)、[257 条测试参考检查](raw/phase2-isolated-evaluation/reference-test/reference_check.json)
- [Python 3.11](raw/phase0-python-3.11/phase0-report.json)、[Python 3.12](raw/phase0-python-3.12/phase0-report.json)

`summary.json` 列出每个原始文件的 SHA256、字节数、所属 artifact ID 与 ZIP member。还校验了 GRPO 结果到 reward/rollout/loss 文件、训练参考报告到 ledger、测试评测 manifest 到逐题结果的文件摘要关联。

## 本轮解决的实质问题

1. **奖励输入与实际采样绑定。** Qwen response parser 可以返回额外的 `reasoning_content`；本项目的单轮代码任务改为直接评分实际生成 token 解码后的全部原文，并在梯度更新前核对 task、token、文本、reward 的 ledger 关联。
2. **参数精度保持。** 生成加载不能在 PEFT 恢复后对整个模型执行 `to(bfloat16)`，否则可能把已验证的 float32 LoRA 再次舍入。生产路径保留加载后的参数 dtype，并记录与数值探针一致的 CUDA autocast 策略。
3. **全量训练数据兼容。** 训练任务 737、787、794 返回 `re.Match`。只在断言真假值上下文请求容器内转换，普通 value/相等比较继续保留原协议；全部 119 条任务保留。
4. **文件身份复核。** bundle 验证对象必须与绑定摘要时的读取对象一致；SFT 初始化的完整目录和 probe 在 GRPO 结束时重新校验，防止新文件绕过旧路径清单。
5. **超时清理。** 实验阶段使用受控进程组，在强制终止前给执行器清理时间；超时报告不宣称容器已经清理成功。

这些修改已经进入同一次源码运行，没有依靠跳过失败任务、替换固定 seed 或修改原始结果让 CI 通过。

## 仍待实际完成

当前没有真实 Qwen3.5-2B 权重的 GPU 更新、显存与成本、基模/SFT/GRPO 保留集分数；没有 optimizer 断点续训验证。DPO、多轮工具、GRPO 生产级独立重载与生成评测适配仍待实现。手动 GPU workflow 是执行入口，不能证明已配置可用的云 GPU runner。

软件 fixture、参考程序、真实模型能力是三种不同证据。MBPP 也仍是历史公开数据，不能因为训练框架更新就称为新鲜无污染评测。后续能力实验需要冻结选择规则、匹配预算、新保留任务与多训练种子。
