# Phase 2.1 云端软件验收：GRPO 独立重载与产物评测

**日期：2026-12-04（Asia/Shanghai）；版本：v0.5.0。**

源码提交：[3ec4c8a392f20e18d33dac0043e2cf8ce7e48398](https://github.com/volcano-code/PostTrainLab/commit/3ec4c8a392f20e18d33dac0043e2cf8ce7e48398)。对应 [GitHub Actions 47286064717](https://github.com/volcano-code/PostTrainLab/actions/runs/47286064717) 的 **5 个 job 全部成功**。本目录随后单独提交，因此归档提交与被验证的源码提交不同。

保存 **50 份原始 JSON/JSONL、895,724 字节**，逐字节复制自这次运行的 5 个 Actions artifact。全部 ZIP 的 SHA256 与 GitHub API `digest` 一致，再计算每个归档文件的 SHA256。机器可读清单与指标在 [summary.json](summary.json)，运行、job、artifact 元数据在 [github_metadata.json](github_metadata.json)。没有将本地注入奖励后端的诊断输出混入归档。

## 本轮实际验证

| 检查 | 实测结果 | 证据含义 |
|---|---|---|
| Python 3.11 / 3.12 | 每个版本 **313 项**契约测试通过 | 配置、阶段失败传播、产物身份、数据与协议约束 |
| Docker 隔离 | **26 项**检查通过 | 实际容器限制、候选失败分类与宿主 canary |
| 完整 train 参考程序 | **119/119**，**391/391** 断言 | 训练奖励 verifier 能处理完整已准入 train；不读取 dev/test 内容 |
| 完整 test 参考程序 | **257/257** | 隔离评分软件回归；输入是参考答案，不是模型输出 |
| SFT 回归 | 2 次 Adam 更新；16 个 LoRA 张量变化；独立重载误差 0.0；坏探针拒绝 | 单独的随机微型模型 SFT 软件验收 |
| GRPO 训练 | 2 个 group × 8 次真实生成；Docker 判定 11 次通过、5 次断言失败；2 次 Adam 更新；16 个 LoRA 张量变化 | 实际采样、奖励与优化集成，仍是受限词表随机微型模型 |
| GRPO 独立重载 | 新解释器；16 个 LoRA 张量 bytes/shape/dtype 完全一致；1 个训练 rollout probe、7 个 selected logits；最大误差 **0.0** | 与最终模型保存前的原始探针对比 |
| GRPO 数值负例 | 将 probe logits 加 1.0 并重绑文件 hash；参数仍一致，logits 最大误差 **1.0**，正确拒绝 | 检查确实比较原始数值，而非仅检查文件存在或自哈希 |
| GRPO 产物消费 | 两个实际磁盘策略 × 3 个固定 synthetic dev 任务，**6 次真实贪心生成**；严格同协议比较通过 | 保存、独立重载、生成、隔离评分与比较能连接起来 |
| 失败报告门禁 | 无效 reload 在创建推理输出目录前被拒绝 | 不允许数值验证失败后继续生成 |
| 生成精度回归 | bf16 base 上的 16 个 fp32 LoRA 张量保持字节不变 | CPU 数值诊断，不代表 CUDA 已验证 |
| 三策略生产输入预检 | 119 个 train 任务、来源、verifier、配置和运行身份通过 | `check_only=true`，没有加载预训练权重或执行三策略模型实验 |

### 独立重载与训练来源

GRPO 的训练进程 PID 为 **2694**，正例验证 worker PID 为 **4453**，负例 worker PID 为 **4463**；报告还保留不同的进程实例 UUID。每个 probe 绑定实际 rollout ID、完整序列摘要、有界输入前缀及 next token 摘要，并在 `loss_forwards.jsonl` 中确认该 rollout 参与了实际 loss forward。最终 trainable 参数摘要与探针、模型文件清单一起核对。

正例使用 float32 的 `atol=1e-6`、`rtol=1e-5`；本次观测误差为零。参数检查要求 bytes、shape 和 dtype 相同。有限 probe 不能证明所有可能输入上的数值等价；这也不是 optimizer 断点续训验收。

- [原始 GRPO 训练结果](raw/phase2-grpo-cpu-evidence/grpo-cpu-smoke/training/grpo_result.json)
- [保存前探针输入](raw/phase2-grpo-cpu-evidence/grpo-cpu-smoke/training/reload_probe/inputs.json)
- [独立重载正例](raw/phase2-grpo-cpu-evidence/grpo-cpu-smoke/reload_verification.json)
- [数值负例](raw/phase2-grpo-cpu-evidence/grpo-cpu-smoke/negative_reload_verification.json)
- [GRPO smoke 汇总](raw/phase2-grpo-cpu-evidence/grpo-cpu-smoke/smoke_result.json)

### 生成和评分结果的解释

训练 fixture 的两个普通词表 token 分别表示完整正确/错误程序，训练采样与 policy logprob 使用一致支持集。下游生成恢复完整 fixture 词表，两个策略均每题生成一次、最多 1 个新 token，并使用同一批预先声明的三个 synthetic dev 任务。

随机 base 实际生成 PAD，三个解码结果都是空字符串，在候选语法检查时记为失败；这三条没有进入容器运行。GRPO adapter 在三个任务上均实际生成 `add_one` 函数，三个程序进入真实 Docker：一个符合接口且通过，另两个因接口不匹配产生 runtime error。所有六个结果都保留，没有按预测筛选任务或修复输出。

因此，原始报告中的 **0/3 与 1/3** 是软件测试夹具结果，不能解释成大模型能力提升，更不能写成提升 33.3 个百分点。配对报告明确为 `fixture=true`、`model_quality_comparison=false`。

- [产物消费链汇总](raw/phase2-grpo-cpu-evidence/grpo-generation-cpu-smoke/smoke_result.json)
- [同协议配对报告](raw/phase2-grpo-cpu-evidence/grpo-generation-cpu-smoke/comparison.json)
- [基模生成记录](raw/phase2-grpo-cpu-evidence/grpo-generation-cpu-smoke/base_generation/predictions.jsonl)
- [GRPO 生成记录](raw/phase2-grpo-cpu-evidence/grpo-generation-cpu-smoke/grpo_generation/predictions.jsonl)
- [GRPO 实际评分记录](raw/phase2-grpo-cpu-evidence/grpo-generation-cpu-smoke/grpo_evaluation/results.jsonl)
- [三策略生产输入预检](raw/phase1-cpu-evidence/outputs/grpo-experiment-preflight.json)

## 尚未得到的证据

本轮实现了生产三策略的 17 阶段入口，但 CPU smoke 分别验证 SFT 和从随机 base 开始的 GRPO。**尚未实际完成预训练 Qwen3.5-2B 的 SFT → GRPO 继续训练和三策略 GPU 实验**，没有正式 MBPP 模型分数、显存适配、吞吐、优化器续训、多训练 seed 或能力提升结论。DPO 和多轮工具训练也不在本轮交付中。

三策略入口默认使用全部 42 条 dev、每题一次、512 个新 token，并记录三组未做多重比较校正的配对结果。它要求已准备好的 GPU runner；workflow 文件的存在不表示已有硬件资源。真实模型实验应按 [完整实验文档](../../docs/experiments.md) 执行。

## 原始文件与历史记录

`raw/` 文件没有改写时间、路径、PID、结果或数据摘要。报告中的失败字段有三种预期来源：SFT 故意坏探针、GRPO 故意坏探针，以及拒绝消费无效 reload 的生成报告；这些负例的 `ok=false` 是成功测试所需的结果。

此目录的哈希清单证明归档与下载字节一致，不是对任意外部报告的密码学认证。原始权重和 probe tensor 文件没有加入本报告归档；它们由可复现 smoke 生成，真实 GPU workflow 则上传训练 adapter 与完整 probe 产物。

此前 [Phase 2.0](../phase2-2026-12-04/README.md) 和 [Phase 1.5](../phase1_5-2026-12-03/README.md) 的结果保持原样。本轮没有回写历史 GRPO 的 `fresh_process_reload=false`，而是通过新源码与新 CI 运行提供新的证据。
