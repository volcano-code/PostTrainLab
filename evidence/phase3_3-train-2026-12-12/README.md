# Phase 3.3 · 有多少训练样本真的需要纠错历史

**119 题中只有 1 题提供了合格的纠错历史。** 2026 年 12 月 12 日复用 [Phase 3.2 的 16 步 LoRA](../phase3_2-dev-2026-12-12/replay.json)，在本地 RTX 5090 D 上做贪心推理。采集使用提交 `1eb0932`，诊断使用 `f675755`。训练题来自 [MBPP Sanitized](../../docs/data_mbpp.md) 的项目划分。此处只描述 TRAIN，不评估泛化。本轮没有向模型输入 DEV 或 TEST 题目。

| 上一轮单轮 SFT 实际使用情况 | 题数 | 首轮成功 | 首轮公开失败 | 先错后对 | 公开过而终判失败 | 耗尽三轮 |
|---|---:|---:|---:|---:|---:|---:|
| 使用过 | 64 | 31 | 29 | 1 | 4 | 28 |
| 未使用 | 55 | 32 | 21 | 0 | 2 | 21 |
| 全部 | 119 | 63 | 50 | 1 | 6 | 49 |

首轮公开失败是恢复率的分母，包含 41 个断言错误、4 个运行错误和 5 个无法解析的程序。首轮公开通过的 69 题中有 6 题终判未过。其余 50 题在可见反馈下继续修订，最终仅恢复 1 题，恢复率 2%。两组按既有训练日志分层，55 题仍属于训练集。不能从这两行推断训练的因果效果。

原导出允许全部 64 个成功样本。排除 63 个首轮成功样本后仅有 `mbpp:604`。它把返回的单词列表改成了空格分隔的字符串。该题已参与上轮 SFT。H0 只提供初始输入，H1 还提供首轮错误与公开反馈，分别掩码 180 和 256 个上下文 token，最终监督的 29 个 token 逐个一致，包含模板结尾。沿用 16 步、每步 4 次样本曝光的方案会重复同一题 64 次。因此本轮保留配对和排除清单，延后 E4 双 LoRA 训练。

## 重复提交与公开提示诊断

99 次重试中，90 次的前后程序都能解析，其中 84 次程序文本完全相同。50 道重试题中 45 道每轮都可解析，其中 40 道全程未改变程序。程序相同按提取 Python 源码后的 SHA-256 判断，无效输出未计作有效修改。共 5 题、15 次生成触及每轮长度上限。这和 49 道耗尽轮次是不同口径。

看到上述现象后追加了一项探索。只用前两轮均公开失败、非空程序相同且实际派发第三轮的 41 道训练题。保留原第三轮结果作为对照，在第二条反馈末尾附加 [固定修订提示](probe.json)，提示上次重复提交并要求检查公开断言。沿用相同模型、历史模板和生成上限。新增分支只检查公开断言，无终判，也不进入训练集。

- 41 对输入 token 序列全部不同，每次多输入 25 个 token。两组第三轮输出在 41 对中逐 token 完全相同。两组都只有 `mbpp:608` 改了上一轮的程序，都没有通过公开检查。
- 此结果只覆盖当前 SFT、贪心解码、这条英文提示和这批题。下一步先在 TRAIN 上比较可执行的失败定位信息或不同的修订策略。独立记录程序修改、公开检查通过及按原协议完成终判的恢复数。
- 主采集共 218 次生成，70,822 个输入和 19,744 个输出 token，205 次公开沙箱调用、115 次终判沙箱调用。不可解析程序直接判错。额外诊断只新增 41 次生成和 41 次公开检查，输入 20,020、输出 2,774 个 token。原第三轮成本已计入主采集。

## 如何复核

[主报告](analysis.json) · [逐题表](outcomes.csv) · [诊断汇总](probe.json) · [诊断输入输出指纹](probe.csv) · [分词器复核](tokens.json)

逐题表的空白表示无法比较。诊断表对实际 token ID 列表的规范 JSON 做 SHA-256。公开文件不包含模型生成的程序、训练题面或保留断言。`python -m unittest discover -s tests -p 'test_phase33_evidence.py'` 从逐题表复核指标、样本曝光数和配对指纹。完整本地轨迹另行保存。

### 复现入口

在已安装项目及固定 CUDA 依赖、有 Docker、已准入数据及已完成 Phase 3.2 重载的仓库中执行。生成配置须由 `scripts/prepare_paired_dev.py` 导出并保留其引用的原始文件。分析只需 CPU 和本地缓存的固定分词器。所有运行目录须新建。

```bash
admission=datasets/mbpp_sanitized_v1/admission_manifest.json
config=runs/paired-dev-inputs/generation.json
d=runs/repair-train
posttrainlab prepare-rl-tasks --admission "$admission" --protocol configs/mbpp_code_eval_v1.json --output-dir "$d/source"
posttrainlab prepare-code-repair --source-bundle "$d/source/rl_manifest.json" --protocol configs/mbpp_repair_v1.json --output-dir "$d/bundle"
posttrainlab repair-code --config "$config" --bundle "$d/bundle/repair_manifest.json" --run-dir "$d/train"
python scripts/analyze_repair_train.py --run "$d/train/repair_run.json" --config "$config" --admission "$admission" --output-dir "$d/analysis"
# 以下为可选的额外 GPU 诊断
python scripts/probe_repeated_repair.py --run "$d/train/repair_run.json" --config "$config" --admission "$admission" --output-dir "$d/probe"
```

手动 GPU 工作流新增默认关闭的 `run_train_audit`，仅在 `canary_only=false`、`run_paired_dev=true` 时生效。它在 DEV 流程之后采集并分析 TRAIN，不自动运行追加提示诊断。仍须在主分支配置自托管 GPU 才能使用。云端常规 CI 负责软件验收和公开证据复算。

当前验证仅覆盖贪心试跑。上轮 BF16 缓存与完整前向的逐项 logits 检查未通过。这里没有据此启动随机采样、DPO、GRPO 或冻结终测。
