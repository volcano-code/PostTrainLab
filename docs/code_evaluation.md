# 冻结代码评测与配对比较

本阶段实现的是可复核的单次代码生成评测：固定任务与公开接口，生成阶段只读取公开题目，候选程序在受限 Docker 容器中运行，预期结果由容器外的受限 AST 验证器比较，最后按同一任务 ID 比较两个策略。它为基模、SFT 和后续 RL 对照提供统一评测入口。

实际能力分数只能来自真实模型生成及完整的隔离执行。参考答案的容器检查、随机模型生成或单元测试均单独标记为软件验证，不能当作模型能力提升。

## 冻结后的任务协议

协议文件是 `configs/mbpp_code_eval_v1.json`，名称 **`mbpp-sanitized-signatures-v1`**。它以已准入的 MBPP sanitized 划分为基础，在题目中增加公开函数接口，因此不是未经修改的官方 MBPP 协议。

准备过程验证 admission 自身摘要、选中划分的实际字节、verifier sidecar 字节、任务 ID、条数、来源 revision、许可、split 和 fixture 标签。默认完整 test 257 条；可明确选择 dev 42 条。没有取前几题、跳过不支持题目或成功后重新选择子集的路径。

公开接口只保留断言实际调用的顶层函数名及参数：

- 丢弃参考函数体、decorator、annotation、辅助函数和实现 imports。
- 默认参数值替换为 `...`，不向模型暴露参考实现中的表达式。
- 保留原始题面，要求模型输出完整 Python 实现和必要的标准库 imports。
- 实际断言及预期结果只进入独立的 verifier 文件。
- 协议显式声明 `candidate_name_resolution=frozen-public-signatures-first-v1`。从公开签名冻结每题 `candidate_names`，验证器中的同名调用优先进入候选程序。例如公开 `def sum(a, b)` 就调用该函数；没有公开 `sum` 时，`sum([value(), 2])` 仍使用控制器内置求和。

准备结果如下：

| 文件 | 内容 |
|---|---|
| `public_tasks.jsonl` | 每题 `task_id`、`task_family`、`split`、公开 prompt 与 task SHA256 |
| `verifiers.jsonl` | 每题断言、测试 imports、split 和冻结的候选函数名；不包含参考函数体 |
| `bundle_manifest.json` | 完整任务列表、数据来源、协议、预算、公开/私有文件哈希和 bundle identity |

`load_eval_bundle(..., include_private=False)` 不打开 verifier 文件，私有文件不在当前机器上时也可验证并读取公开任务。生成器使用此路径。完整文件指纹在执行评测前才独立验证。

## 命令与执行顺序

首先完成 [真实数据准入](data_mbpp.md)。在仓库根目录准备冻结任务：

```bash
posttrainlab prepare-code-eval \
  --admission datasets/mbpp_sanitized_v1/admission_manifest.json \
  --protocol configs/mbpp_code_eval_v1.json \
  --output-dir datasets/mbpp_eval_test_v1
```

开发集使用另一个新目录和显式 `--split dev`。报告始终保留实际 split，不会把开发集结果标记为测试成绩。

生成阶段只需公开 bundle 和相应模型配置：

```bash
posttrainlab generate-code \
  --config configs/qwen35_2b_generation.json \
  --bundle datasets/mbpp_eval_test_v1/bundle_manifest.json \
  --run-dir runs/base-code-generation
```

生成器输出 `predictions.jsonl` 与 `generation_manifest.json`。适配器模型使用单独、已冻结的模型配置；基模和 SFT 应保持同一基础模型 revision、tokenizer、模板、解码预算、dtype 和执行后端。

确认 Docker 环境与固定镜像已就绪，然后执行：

```bash
posttrainlab sandbox-doctor --protocol configs/mbpp_code_eval_v1.json
posttrainlab evaluate-code \
  --bundle datasets/mbpp_eval_test_v1/bundle_manifest.json \
  --predictions runs/base-code-generation/predictions.jsonl \
  --generation-manifest runs/base-code-generation/generation_manifest.json \
  --output-dir runs/base-code-evaluation
```

正式生成和评测要求干净、已提交的源码；运行目录必须是新目录。数据、模型、报告各有独立 identity。CI 的参考答案或 fixture 验证需要显式 `--allow-fixture`，报告仍保持 `model_quality_evaluated=false`。

## 单次尝试与失败处理

评测前必须满足以下条件：完整任务集合恰好各一条预测；模型 policy、bundle、公开题目、单题 prompt 和协议哈希一致；实际 prompt/completion token 计数在冻结预算内。真实模型生成还必须记录源码 revision、实际 completion token IDs 和已执行模型推理的状态。缺题、多题、重复 ID、另一次尝试、预算越界或输入修改都会拒绝整个运行。

代码提取只接受原始可解析 Python，或恰好一个完整 Python Markdown code fence。没有从多段答案中挑选成功片段、自动修复、重试、best-of-k 或失败后删除题目的行为。

执行结果分为两类：

| 情况 | 处理 |
|---|---|
| 语法错误、断言失败、运行异常、超时、输出超限 | 作为该题失败，保留在完整分母中 |
| Docker 不可用、隔离预检失败、验证器不支持、执行器返回不一致结果、输入或代码变化 | 整次结果无效，`metrics=null`，不生成能力指标 |

成功运行保存 `results.jsonl` 和 `evaluation_manifest.json`。结果按冻结 task ID 顺序写入，包含实际成功状态、失败类型、生成 token 成本和代码执行时间，不重复保存候选代码或测试内容。验证器实际镜像 ID 与执行器/AST 验证器/worker 的实现哈希保存在报告中。

## 验证器独立性

执行器说明见 [sandbox.md](sandbox.md)。模型代码只获得被调用函数名与输入值；断言源码、预期返回值和最终成功计数不发送给候选进程。容器中的程序返回受限、带类型的 JSON 值，由控制器的受限 AST 解释器比较；控制器不使用 Python `eval`/`exec` 或 pickle 处理这些值。

因此候选代码退出为 0、打印伪造成功消息、篡改自身 Python 的 assertion/builtins，都不能直接成为“全部测试通过”的证据。完整 Docker 隔离仍共享宿主内核；当前实现是受限实验执行环境，不是对任意强对抗恶意代码的隔离证明。没有 Docker 时不会退回普通宿主 Python 子进程。

## 基模与 SFT 的配对比较

两次评测完成后：

```bash
posttrainlab compare-code-eval \
  runs/base-code-evaluation/evaluation_manifest.json \
  runs/sft-code-evaluation/evaluation_manifest.json
```

比较器重新校验两份完成报告和结果文件，不直接信任报告中的汇总分数。要求：

- 完整任务集合一致，逐题 prompt 指纹和 task family 一致。
- 原始数据、bundle、协议和生成预算一致；实际解析后的完整 GenerationConfig 指纹也一致，包括 checkpoint 的 EOS 等默认值。
- 基础模型 revision、tokenizer revision 和聊天模板一致，两个策略的 policy 指纹不同。
- 生成 runtime 配置一致，包括 dtype、设备类别、后端与记录的库版本。
- 实际 Docker 镜像、验证器实现哈希一致；控制器 Python 主次版本、实现、架构及指针宽度一致。
- 证据类型一致；fixture/reference 和真实模型结果不能混为一组比较。

输出以 **右侧减左侧** 为方向，包括两者通过率、共同成功/失败、右侧新增成功/新增失败、配对 bootstrap 95% 区间和 exact McNemar 双侧 p 值。bootstrap 对整对任务结果重采样，不将两个通过率当作独立样本。默认 10,000 次重采样和固定随机种子只保证统计计算可复现，不等于多个训练种子实验。

MBPP 内部存在重复题面及相关任务，独立性没有得到证明。因此这些区间与 p 值标记为条件性的任务级描述统计；它们不能替代按任务组分析、训练种子方差、新鲜保留集或算法因果归因。当前比较器不据此声明训练算法显著优越，也不宣称 latency speedup。

## 证据边界

SHA256 与 manifest identity 绑定字节内容，但不是数字签名或第三方执行证明。使用者仍需核验报告来源、对应源码与真实 CI/运行记录。原始 MBPP 是历史公开数据，拆分 verifier 文件不会消除预训练污染，也不会使互联网公开测试变为秘密测试。

本阶段的参考答案完整执行用于检查验证器覆盖、数据测试兼容性和环境约束；通过或失败应如实保留，不能修复参考答案后仍沿用原协议声称标准 MBPP 成绩。真正的基模/SFT 结果需要相应模型实际生成，并通过同一冻结评测入口产生。
