# Phase 1.5 云端验证归档

本目录保存 [GitHub Actions run 47111216515](https://github.com/volcano-code/PostTrainLab/actions/runs/47111216515) 的原始报告。被验证的源码为 **[`51bf7cf6c9e7f7c8f3f1068fffc282edfcf618bb`](https://github.com/volcano-code/PostTrainLab/commit/51bf7cf6c9e7f7c8f3f1068fffc282edfcf618bb)**，四个 job 全部成功。归档在验证后提交；报告内保留执行时的源码 SHA，不把归档提交冒充被测源码。

四份构建附件的 ZIP 字节均先与 GitHub API 返回的 SHA256 比较，随后原样保存报告文件。[summary.json](summary.json) 记录 artifact ID、ZIP 哈希、每份报告的字节哈希、对应源码和工作流。归档共有 18 份通过运行的报告文件，并保留两份先前失败记录；汇总文件与本说明单独生成。

## 实际通过的检查

| 检查 | 实际结果 | 报告 |
|---|---|---|
| 基础契约 | Python 3.11、3.12 各 **198 项通过**，源码工作区干净 | [3.11](contracts-python-3.11.json)、[3.12](contracts-python-3.12.json) |
| 隔离与失败处理 | **20/20**：19 个实际容器用例及 1 个宿主 canary 检查 | [sandbox-report.json](sandbox-report.json) |
| 完整参考实现执行 | **257/257** 个测试任务通过；冻结 verifier 包含 **776** 条断言 | [reference-check.json](reference-check.json)、[逐题结果](evaluation/results.jsonl)、[评测身份](evaluation/evaluation_manifest.json) |
| 真实 CPU SFT 软件集成 | 2 次 optimizer 更新，16 个 LoRA 张量变化；adapter 重载 logits 最大绝对差为 **0.0** | [sft-smoke.json](sft-smoke.json)、[sft-result.json](sft-result.json) |
| 实际训练消费计数 | train：4 次样本暴露、38 个输入 token、8 个监督 token；dev：1 次暴露、9/2 个 token | [sft-result.json](sft-result.json) 的 `cost` |
| 真实 CPU 生成软件集成 | 3 个任务各生成两次；两次 token IDs 一致；每次新 token 数为 `[8,8,2]`，终止方式为 length/length/EOS | [generation-smoke.json](generation-smoke.json)、[generation-manifest.json](generation-manifest.json) |
| 固定 Qwen tokenizer | 完整 119 train / 42 dev 的模板、前缀与长度检查通过 | [tokenizer-result.json](tokenizer-result.json) |
| 固定 Qwen 生成元数据 | greedy 配置解析通过；文档结束 token 248044 与对话结束 token 248046 均进入 EOS 集合 | [qwen-generation-metadata.json](qwen-generation-metadata.json) |

776 是对哈希匹配的原始 verifier 文件逐条计数得到的断言数量，`summary.json` 保存了该文件摘要。全量执行没有更改参考实现、断言或任务集合。评分采用本项目公开函数签名的派生协议；参考实现检查的 `evidence_level` 为 `reference_code`，`fixture=true`，`model_quality_evaluated=false`。它验证执行器兼容性，不构成预训练模型的 benchmark 分数。

CPU 训练和生成使用随机微型模型，报告标记 `software_fixture`。Qwen 元数据检查只下载固定 revision 的 JSON，tokenizer 检查只验证分词与模板。真实 Qwen3.5-2B 的 GPU 权重加载、训练、独立重载、基模/SFT 能力差值、显存适配以及后续 RL 实验仍需实际执行。

## 完整验证发现并修复的问题

| 运行 | 观测 | 后续修复 |
|---|---|---|
| [47108999693](https://github.com/volcano-code/PostTrainLab/actions/runs/47108999693) | 输出洪泛已触发字节限额，但 attach 背压导致强制删除容器超时；SFT fixture 继承默认 Hub kernel 状态 | 先断开并回收 attach，再删除容器；fixture 从首次加载到重载都显式禁用 Hub kernels |
| [47109908852](https://github.com/volcano-code/PostTrainLab/actions/runs/47109908852) | 原 18 项隔离检查通过；完整参考程序执行为 255/257，任务 88 的 Counter 和任务 126 的同名 `sum` 失败 | 容器内将精确 Counter 编码为普通字典；公开签名冻结候选名称，并优先于内置函数解析 |
| [47111216515](https://github.com/volcano-code/PostTrainLab/actions/runs/47111216515) | 四个 job 全部通过，20 项隔离检查及全部 257 个参考程序通过 | 固定本目录的最终软件验证证据 |

先前原始失败报告分别保存在 [initial-sandbox-report.json](failures/initial-sandbox-report.json) 和 [first-full-reference-check.json](failures/first-full-reference-check.json)。修复没有放宽输出/资源上限，没有跳过失败任务。名称解析规则通过 `candidate_name_resolution` 进入协议哈希；执行器与 worker 的实际文件哈希也进入评测身份，旧语义不能无声混入后续对比。

## 复核与边界

按根 README 与 [代码评测文档](../../docs/code_evaluation.md) 重跑。使用 Linux Docker runner 和明确拉取的固定镜像；候选代码始终在容器内执行。镜像、控制器与 worker 的实际身份见隔离报告。容器共享宿主内核，当前范围为受控研究与 CI。

本目录保存元数据和逐题状态，不包含训练任务原文、参考程序、候选生成文本、模型权重或 optimizer 二进制。报告中的路径是当时 GitHub runner 的路径，用于追踪来源。重新生成数据与模型产物需要运行相应脚本；单独复制这些报告不会产生一个已执行的模型实验。
