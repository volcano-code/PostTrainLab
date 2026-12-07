# Phase 3.0：有预算约束的多轮代码修复

后续 **Phase 3.1（2026-12-07）** 已将本页导出的最终回答样本接入真实训练、独立重载和保存模型生成，详见 [多轮修复 SFT](repair_sft.md)。本页保留 Phase 3.0 执行环境的协议与历史验收范围。

2026-12-05。本阶段把已有单次代码生成与隔离判分扩展为**完整程序提交 → 公开测试反馈 → 再次生成程序 → 终态评分**。实现覆盖数据冻结、执行状态机、真实 Hugging Face 模型接口、运行证据审计，以及成功轨迹的 SFT 样本导出。生产配置固定为 Qwen3.5-2B；本阶段没有执行该预训练模型的 GPU 修复实验，因此没有修复能力提升或多轮训练收益结论。

这是纯文本的完整程序修复协议。每次 assistant 消息必须是可解析的完整 Python 程序，或恰好一个 Python 代码围栏；该程序替换前一版本。控制器自动执行测试并以 user 消息提供公开反馈。当前没有模型自行选择函数的原生 tool-call 协议，也没有接通 TRL 的在线多轮 GRPO。实现与限制分别见 [执行控制器](../src/posttrainlab/repair.py)、[模型接口](../src/posttrainlab/repair_policy.py) 和 [SFT 导出](../src/posttrainlab/repair_sft.py)。

## 1. 冻结任务与反馈边界

输入是已有完整的 `frozen_rl_train_bundle` 或 `frozen_code_eval_bundle`。前者保留 train，后者保留 dev/test；同一次修复运行只消费一个固定 split。任务数量、顺序、原始问题和函数签名保持不变，不因任务难度、测试结果或测试数量不足而静默删题。

每个任务的原测试按原顺序分区：

- 第一条 assertion 是公开测试，连同公开问题、函数签名和测试 imports 进入模型初始上下文。
- 剩余 assertions 只由控制器持有，在交互停止后，对最后一份候选进行一次终态判分。
- 任一任务不足两条 assertion，整个 bundle 构建失败。公开 assertion 若在终态分区中再次出现相同字符串，也整体拒绝。
- 终态分区内部原有的重复 assertion 保留，并记入 `partition.final_duplicate_assertions`。不同字符串不代表语义独立，重复测试也不增加独立证据数量。

公开运行反馈采用固定白名单：`status`、`tests_passed`、`tests_total`、`first_failing_public_assertion`。其中失败 assertion 的序号只针对已向模型展示的公开测试。控制器不把 stderr、异常 traceback、主机路径、RPC 返回值或终态判分文本转为下一轮消息。

**这里的“保留测试”是执行时对策略不可见，不意味着数据原本未公开。** MBPP 问题及 assertions 是历史公开数据，可能已经出现在模型预训练语料中。本协议是派生评测，不是未修改的官方 MBPP 分数，也不提供无污染或任务独立性保证。数据来源、revision、哈希、许可和准入规则见 [MBPP 配置](../configs/datasets/mbpp_sanitized.json) 与 [数据准入说明](data_mbpp.md)。

固定源文件经既有准入后，实际分区统计如下；这些是数据结构统计，不是模型分数。

| Split | 任务数 | 公开 assertions | 终态 assertions | 终态内额外重复 assertions |
|---|---:|---:|---:|---:|
| train | 119 | 119 | 272 | 1 |
| dev | 42 | 42 | 84 | 0 |
| test | 257 | 257 | 519 | 0 |

train 的一条重复来自 `mbpp:799`：原 `test_list` 第 3、4 条同为 `assert left_rotate(99,3) == 792`，均位于终态分区。它们原样保留；全量 119 个 train 任务没有因此缩水。该记录可以按 [固定源配置](../configs/datasets/mbpp_sanitized.json) 的 `url` 和 `sha256` 复核，也会保留在生成 bundle 的 `source/verifiers.jsonl` 中。

`prepare-code-repair` 将原 bundle 的 manifest、public tasks 和 verifier 文件逐字节复制到 `source/`，再生成 `public_tasks.jsonl`、`final_verifiers.jsonl`、`repair_manifest.json`。完整 loader 会重建分区并比较源记录，修改输出测试后仅重算哈希不能绕过该比较。`include_private=False` 只检查公共数据一致性，不打开源或输出的私有测试；这种读取模式无法独立证明分区与私有源字节一致。执行、审计和 SFT 导出均使用完整验证路径。实现见 [repair_data.py](../src/posttrainlab/repair_data.py)。

## 2. 状态机、预算与失败语义

[固定修复协议](../configs/mbpp_repair_v1.json) 的默认预算：

| 字段 | 默认值 | 计量含义 |
|---|---:|---|
| `max_turns` | 3 | 每个 episode 至多生成 3 次完整候选 |
| `max_public_tool_calls` | 3 | 至多发起 3 次实际公开测试执行 |
| `max_new_tokens_per_turn` | 512 | 单次模型生成的原始 token 上限 |
| `max_generated_tokens` | 1536 | 一个 episode 的累计实际生成 token 上限 |
| `max_prompt_tokens` | 4096 | 每次重新序列化完整历史后的输入 token 上限 |
| `max_episode_seconds` | 120 | 交互阶段的下一步操作派发期限 |

生成 token 预算按实际 token ID 计数，包含模型输出中的结束标记；下一次请求会使用剩余累计预算与单次上限的较小值。累计输入 token 数记录每次完整历史重新送入模型的实际输入，因此重复出现的历史会在多次模型调用中重复计费。公开观察只单独记录字符数；当前没有将观察文本独立归因成 token 数。

控制器分别记录生成轮次、模型调用、执行请求、实际公开 Docker 调用、候选函数 RPC 调用和终态 grader 调用。不合法的 Python 代码产生 `invalid_source` 反馈，不启动 Docker；这仍占一次候选生成轮次和执行请求，不能伪造为实际工具执行。

当公开测试通过时，交互终止，`terminated=true`，随后独立执行终态测试。只有最后候选同时通过公开和终态测试，`success` 才为真；终态奖励为 1 或 0。公开通过、终态失败的候选不能获得成功奖励，也不能通过再次修复获取终态信息。

达到轮次、工具调用、生成 token、上下文长度或时间预算时，记录 `truncated=true` 及具体原因，不把预算耗尽伪装成自然终止。已有最后候选时仍可进行终态诊断；截断 episode 的 `terminal_reward` 保持空值，且不进入成功 SFT 导出。若没有生成候选，则不运行终态 grader。

`max_episode_seconds` 是**派发期限**：到期后不再开始下一轮生成或公开执行。正在进行的模型生成或容器清理可能超过这个时刻，它不是对模型进程的硬实时 kill。终态判分在交互停止后独立进行，单独记录耗时；有有效候选时至多实际执行一次。不合法候选只产生未执行的无效结果。各次 Docker 执行仍受来源协议的容器时限和资源约束，详见 [sandbox 说明](sandbox.md)。

候选断言失败、候选运行异常及隔离层确认的候选超时属于候选结果。Docker 不可用、隔离或清理未确认、verifier 不支持、结果字段不一致、输入在运行中变化等基础设施问题会使整个运行失败；不能将这类故障替换为候选奖励 0。失败执行不生成可被训练导出接受的成功运行 manifest。

## 3. 模型接口与 token 证据

[默认模型配置](../configs/qwen35_2b_repair_generation.json) 固定 `Qwen/Qwen3.5-2B` 的 revision，使用 CUDA/BF16、greedy generation、关闭 thinking、SDPA 和现有受控 runtime。默认配置读取固定 checkpoint；这是实验起点，不意味着该 checkpoint 是未经后训练的原始预训练模型。

模型接口还复用已有 SFT/DPO/GRPO 保存产物和独立重载验证：配置中的 `sft_run`/`sft_reload`、`dpo_run`/`dpo_reload`、`grpo_run`/`grpo_reload` 对应同一个已验证策略，不能混用多个训练分支。这里使用经过训练的策略进行推理，不代表本阶段重新训练了这些算法。模型、配置、chat template、adapter inventory 与代码 checkout 受到前后检查；生产执行要求干净的已提交 checkout。产物格式见 [生成说明](generation.md) 和 [重载验证](reload.md)。

每个真实模型动作保存实际输入与输出 token IDs、token 数、结束原因、实际 generation config、EOS 集合和生成耗时。但下一轮会把解码后的对话历史重新交给 chat template 编码，并不会直接续接上一轮原始 token ID 序列。模板检查验证已完成文本历史的前缀稳定性；这不等于证明“解码再编码”与原生成序列完全相同。

因此报告明确保留以下限制：

- `raw_token_continuity_verified=false`：尚未证明跨轮原始 token 连续性。
- `behavior_logprobs` 为空：没有为动作补造行为策略 log probability。
- `rl_training_ready=false`：执行记录不能直接冒充已具备 on-policy GRPO 训练条件的 trajectory。
- `native_tool_calling=false`：控制器文本反馈协议尚未成为模型原生工具调用协议。

软件脚本策略没有 tokenizer 或真实生成调用，token 字段保留空值，模型调用数为 0；它只能从显式 fixture 入口运行。随机缩小模型可以执行真实 `generate` 并记录 token，但仍是 `software_fixture`，不能据此解释代码能力或 2B GPU 行为。

## 4. 从成功 episode 到 SFT 目标

`export-repair-sft` 先完整审计运行及其 bundle 快照，再筛选 **train、自然终止、未截断且最终成功** 的 episode。dev/test 运行直接拒绝；即使某个 held-out episode 最终不会被选中，也不能混入源数据。未成功或被截断的 episode 保留在选择统计中。零个合格 episode 时，导出空文件及 `ok=false`、`status=no_successful_episodes`，不会把它当作成功数据集。

每个合格 episode 只产生一条样本，`episode_weight=1`，目标为最后一个成功的 assistant 程序。此前错误的 assistant 程序及公开 user 反馈都只作为上下文，不作为正确答案重复监督。样本仅包含公开消息与必要身份字段；终态测试、终态结果文本、原始 grader 错误及内部执行结果不进入消息正文。用终态成功筛选 train 样本是一项明确的训练数据选择规则，不表示该规则已经提高模型能力。

导出本身只生成 `repair_sft_examples.jsonl` 与 `repair_sft_manifest.json`，不进行 tokenization 或优化器更新。Python API `prepare_repair_sft_rows(records, tokenizer, max_length)` 使用给定 tokenizer 的真实 chat template，要求生成 prompt 是完整对话 token 的严格前缀；前缀全部标为 `-100`，只监督最后 assistant 内容及模板产生的结束标记。超长、前缀不一致或没有目标 token 时整体拒绝，禁止静默截断，也不混合 fixture 与真实样本。

这条多轮预处理 API 与现有单轮 `run_sft` 相互独立。当前没有把导出样本接入生产 SFT 优化器、重载验证和独立质量评测，也没有多轮 GRPO loss、重要性采样比率或 credit assignment 的训练结论。token mask 正确性仅是后续训练接入的必要条件。

## 5. 可运行命令

所有命令在仓库根目录执行；输出目录必须尚不存在。数据准备只需基础 Python 包。真实策略执行另外需要 [CUDA 环境](gpu_readiness.md)、Docker 和模型资源；当前研发阶段没有据此启动或租用 GPU。全局 `--output` 如需使用，必须放在子命令之前。

### 准备原始数据和完整 train 修复任务

已有准入数据及 RL bundle 时，可以从最后一条命令开始。否则执行：

```bash
posttrainlab fetch-data \
  --source configs/datasets/mbpp_sanitized.json \
  --destination datasets/raw/sanitized-mbpp.json

posttrainlab prepare-data \
  --source configs/datasets/mbpp_sanitized.json \
  --raw datasets/raw/sanitized-mbpp.json \
  --destination datasets/mbpp_sanitized_v1

posttrainlab prepare-rl-tasks \
  --admission datasets/mbpp_sanitized_v1/admission_manifest.json \
  --protocol configs/mbpp_code_eval_v1.json \
  --output-dir datasets/mbpp_rl_train

posttrainlab prepare-code-repair \
  --source-bundle datasets/mbpp_rl_train/rl_manifest.json \
  --protocol configs/mbpp_repair_v1.json \
  --output-dir datasets/mbpp_repair_train
```

### 单独冻结完整 dev/test 修复任务

冻结 held-out 评测任务是独立操作，不是 train bundle 准备过程的依赖。下面分别生成 42 个 dev 和 257 个 test 任务；不能将这些运行交给 SFT 导出。

```bash
for split in dev test; do
  posttrainlab prepare-code-eval \
    --admission datasets/mbpp_sanitized_v1/admission_manifest.json \
    --protocol configs/mbpp_code_eval_v1.json \
    --split "$split" \
    --output-dir "datasets/mbpp_eval_$split"

  posttrainlab prepare-code-repair \
    --source-bundle "datasets/mbpp_eval_$split/bundle_manifest.json" \
    --protocol configs/mbpp_repair_v1.json \
    --output-dir "datasets/mbpp_repair_$split"
done
```

### 有实际模型资源时执行、审计和导出

先按 [sandbox 说明](sandbox.md) 准备固定镜像和 Docker 隔离环境，并按 [GPU 检查](gpu_readiness.md) 检查实际运行环境。以下生产命令不会将无 GPU 或无 Docker 的环境自动降级为脚本结果：

```bash
posttrainlab repair-code \
  --config configs/qwen35_2b_repair_generation.json \
  --bundle datasets/mbpp_repair_train/repair_manifest.json \
  --run-dir runs/qwen35-repair-train

posttrainlab audit-code-repair \
  --run runs/qwen35-repair-train/repair_run.json

posttrainlab export-repair-sft \
  --run runs/qwen35-repair-train/repair_run.json \
  --output-dir datasets/repair_sft_train
```

执行结果目录含 bundle 完整快照、`episodes.jsonl`、`public_traces.jsonl`、`repair_run.json`。`episodes.jsonl` 保存控制器完整证据；公开 trace 则省略终态结果和原始执行结果。哈希用于检查产物的一致性和输入是否变化，不是对运行者或任意重写全部源文件的密码学认证。

对软件构造的 source bundle，`prepare-code-repair` 必须显式加 `--allow-fixture`。对明确标记为 fixture 的运行，审计和导出也必须显式加该参数；它不会把 fixture 提升为真实训练或质量证据。生产 `repair-code` 不提供脚本策略切换选项。

### CPU 软件验证

不加载模型的契约验证可直接运行：

```bash
PYTHONPATH=src python -m unittest discover -s tests -p 'test_repair*.py'
```

安装 [CPU 哈希锁](../requirements/train-cpu.lock) 的环境可以运行以下真实小模型推理检查：

```bash
python scripts/smoke_repair_policy.py --output-dir outputs/repair-policy-smoke
```

这个独立脚本保存并重载随机小型 Qwen2，通过两轮真实 generation 检查文本历史与 token 记录；它使用声明的合成公开反馈，不执行 Docker，也不宣称模型修复成功。Docker 环境和完整控制器的验证范围必须依据各自运行报告判定，不能由这条命令替代。

## 6. 后续研究需要补齐的证据

本阶段可检验的假设是：在相同任务、模型起点和明确计算预算下，公开执行反馈有机会减少无效重试，提升最终通过率；最终成功目标的单 episode 权重可避免将一次成功重复扩张为多份正样本。这些是假设，当前代码和软件 fixtures 尚未证明它们。

后续需完成真实模型的单轮与多轮对照，公开测试过拟合的 bad case 分析，以及实际输入/输出 token、工具执行和耗时成本比较。之后才能接入多轮 SFT 训练、独立保存重载和 held-out 评测。若继续接入在线 Agentic RL，还需明确原生动作接口、跨轮 token 对齐、真实行为 log probabilities、截断 bootstrap 或排除规则、采样与更新策略版本、奖励归因及 episode 权重，并以固定上游版本的实际训练检查验证。当前不以热门接口名称代替这些已执行证据。
