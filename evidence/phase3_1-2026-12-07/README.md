# Phase 3.1 云端验收：多轮修复 SFT

2026-12-07，v0.9.0。源码 commit：[`79a036826d027d3c840d33efb57ee1781519d122`](https://github.com/volcano-code/PostTrainLab/commit/79a036826d027d3c840d33efb57ee1781519d122)。源码 tree：`0fb5fd170affca0dd9feb290b4b23f8e2673ed11`。

[GitHub Actions 47780324909](https://github.com/volcano-code/PostTrainLab/actions/runs/47780324909) 的 **8/8 jobs 成功**。本目录保留这次已提交源码的真实云端产物，和本地开发时产生的测试输出分开。所有模型验收均为显式 `software_fixture`；没有完整 Qwen3.5-2B GPU 或模型能力提升结论。

## 实测结果

| 项目 | 云端记录 |
|---|---:|
| Python 3.11.18 / 3.12.16 契约 | 各收集 492 项，491 pass、1 可选训练依赖 skip |
| repair job 的真实依赖契约 | 69/69，通过上述被保护的 tokenizer 检查 |
| 多轮 SFT 集成检查 | 16/16 |
| 完整准入 | 119 train repair examples / 42 原单轮 dev |
| 全量 train 序列 | 154,011 tokens，其中 135,829 masked / 18,182 supervised |
| 最长序列 / 拒绝记录 | 1,876 tokens / 0 |
| 实际优化器更新 | 2 steps，实际消费 2 条 train episode |
| 实际 train 前向 | 2,680 输入 / 341 监督 tokens |
| 实际 dev 前向 | 42 条，9,535 输入 / 6,037 监督 tokens |
| train loss | 5.568857431411743 |
| dev 单轮 teacher-forced loss | 5.559882164001465 |
| 两次梯度范数 | 0.12464484572410583 / 0.15450172126293182 |
| 发生变化的 LoRA 张量 | 16 |
| 独立重载 | 16/16 张量字节一致；2 个 probe 的 logits 最大绝对/相对误差均为 0.0 |
| 完整 token/labels 重建 | 保存 tokenizer 在新进程重新准备并匹配，通过 |
| 重写所有 variant 并重哈希 | 正确拒绝为 `validation_failed` |
| 保存后的策略生成 | 2 次真实模型调用；输入 866→1025、输出 8+8 tokens |

捕获与验证进程 PID 分别为 41882 和 41902，并有不同的进程 UUID。跨机器梯度范数允许浮点微差；本目录只记录云端实际值，不声称与开发机器逐位相同。

119 条成功修复来自明确标记的参考脚本策略，其来源轨迹经过前置 Docker 验收。它们证明完整训练输入和控制器路径可运行，不是模型自主修复成功率。训练后两次生成之间使用显式合成反馈，public Docker/final grader 调用均为 0。原始 dev loss 不是多轮修复指标。

## 可直接阅读的证据

- [摘要与实际成本](summary.json)
- [完整 16 项集成结果](reports/phase31-repair-sft-cpu-evidence/smoke_result.json)
- [真实训练结果、梯度、曝光和产物哈希](reports/phase31-repair-sft-cpu-evidence/training/sft_result.json)
- [全量最终回答标签检查](reports/phase31-repair-sft-cpu-evidence/token_supervision_audit.json)
- [独立进程重载](reports/phase31-repair-sft-cpu-evidence/reload_verification.json)
- [重哈希降级负例](reports/phase31-repair-sft-cpu-evidence/negative_reload_verification.json)
- [保存策略的真实生成](reports/phase31-repair-sft-cpu-evidence/saved_policy_generation.json)
- [云端 jobs / artifact 元数据](github_metadata.json) 与 [上游近期核查](upstreams.json)

## 完整产物长期保存

[`ci_artifacts.tar.xz`](ci_artifacts.tar.xz) 内包含 **3 份原始 GitHub ZIP，91 个原始文件，合计 4,619,765 bytes**。其中新增训练 artifact 自身有 89 个文件、4,452,597 bytes。两份 CPU artifact 各保留完整 `phase0-report.json`。

这次保存了完整随机 base 权重、LoRA、tokenizer/chat template、Adam/调度器 checkpoint、probe safetensors、正负训练报告、完整修复轨迹和原始数据准入快照，没有删去二进制权重。外层使用标准 xz 压缩以减少重复字节，恢复后的原始 ZIP 与 GitHub 公布的 SHA256 完全相同。10 份常用 JSON 另有逐字节一致的可读副本；逐文件哈希与位置见 [artifact_index.json](artifact_index.json)。

| 原始 ZIP | 字节 | SHA256 |
|---|---:|---|
| phase31-repair-sft-cpu-evidence.zip | 747,931 | `04cab187c721b2273d5fca4ac134868c9c7745ed033e3310d056d78e1882079e` |
| phase0-python-3.11.zip | 14,193 | `aeaafa346a8b2256c45812ea174dc7af86a0217108ecfc36f3b057f9f015702e` |
| phase0-python-3.12.zip | 14,193 | `c4d133a0864552793e4e29d66f2dc41ffc18924ffae02311d4fb2feee952e4be` |

外层 tar.xz 为 477,180 bytes，SHA256：`3e5f3f087bd074eaf651ec4621b3c4e5985e717ea11dc00d54aec2f2eb596830`。

在仓库根目录运行标准库复核：

```bash
python evidence/phase3_1-2026-12-07/verify_archive.py
```

它读取每份原始 ZIP、91 个成员和 10 份可读副本并核对字节与哈希，不加载 optimizer pickle、不执行模型，也不重新宣称测得数值误差。复核脚本通过只说明归档内容完整，训练数值仍来自上述真实 CI。

恢复原始 ZIP：

```bash
mkdir -p outputs/phase31-restored
tar -xJf evidence/phase3_1-2026-12-07/ci_artifacts.tar.xz -C outputs/phase31-restored
```

归档中的路径和进程 ID 是原 CI 的执行记录。fixture base 的绝对路径也参与原产物绑定，不能仅移动目录并把身份字段改写成新的运行证明。推荐使用同一源码、哈希锁和 [Phase 3.1 命令](../../docs/repair_sft.md) 重新运行，以获得当前环境的新证据；原保存文件用于独立检查与追踪。

未完成：完整预训练 Qwen3.5-2B 的 GPU 更新/显存验收、真实多轮 dev/test 能力比较、多训练种子、在线多轮 GRPO 的原始 token/logprob 连续性。历史 MBPP 数据也不能作为新鲜无污染基准。
