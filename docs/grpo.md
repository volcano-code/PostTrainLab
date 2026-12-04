# Phase 2：可核验奖励驱动的同步 GRPO

本阶段实现实际的 `model.generate()` → 隔离代码判分 → 组内优势 → GRPO backward → Adam 更新 → LoRA checkpoint。正式入口使用完整的训练集冻结 bundle，模型和 tokenizer 固定到同一个不可变 revision。模型是否变强，仍需独立保留集的对照实验；梯度、参数变化和 checkpoint 只证明训练链执行了。

适配器基于 **TRL 1.19.0、Transformers 5.25.1、PEFT 0.22.0** 的实际安装源码。TRL 基准提交为 `39c749ed9ce139c594b4e8540fecd0b3cbcf19c9`；接口及损失说明见 [固定版本 GRPOTrainer 文档](https://huggingface.co/docs/trl/v1.19.0/grpo_trainer) 和 [固定提交源码](https://github.com/huggingface/trl/blob/39c749ed9ce139c594b4e8540fecd0b3cbcf19c9/trl/trainer/grpo_trainer.py)。这里没有沿用 0.x 版本的旧参数。

## 输入、奖励与模型边界

`prepare-rl-tasks` 从准入结果中读取 **train 记录及 train verifier**，生成 `public_tasks.jsonl`、`verifiers.jsonl` 与 `rl_manifest.json`。dev/test 只有声明的摘要被保留；GRPO 不打开它们的内容。完整性、来源、许可、题目 ID、公开函数签名和断言对应关系见 [训练奖励文档](rl_rewards.md)。

训练 Dataset 仅包含公开 prompt 与 task ID。私有训练断言保留在 `VerifiedCodeReward` 内，通过实际 Docker sandbox 判分，不能进入 chat template。奖励只有完整通过的 `1.0` 和模型失败的 `0.0`；基础设施、隔离、清理、校验器或文件完整性故障会中止训练。语法无效的模型输出可以直接作为模型错误计 0，但不会执行到宿主 Python。没有 Docker 时，不会切换到宿主执行。

奖励对实际 sampled token 直接 `batch_decode`，只跳过 tokenizer 的 special token，关闭空格清理，不根据 `reasoning_content` 等解析字段删改输出。即使模型在 thinking 关闭时仍然生成推理文本，这些文本也按代码格式规则判分，不会因为 assistant 字典多了字段就中断为基础设施故障。每条 reward ledger 的 task ID、token 摘要、完整解码文本摘要与 reward 都由训练器再次逐一核对。

每条公开 prompt 都使用真实 chat template，关闭 thinking，逐条检查 token 长度。任意一条超限都会拒绝整个输入，不做自动截断或筛选。TRL 运行时再次核对实际 tokenized prompt 与预先验证的 token ID 完全相同。由于 TRL 的分组 sampler 可能丢弃不足一个批次的末尾，适配器要求每次生成所需的不同题目数能整除整个训练集条数；当前正式配置每次生成只需要一道题，119 条训练题都保留在 sampler 中。

短 pilot 不等于完整遍历训练集。报告分别记录全部准入 ID、真正采样过的 ID 及次数、真正进入 loss forward 的 ID 及次数。没有被采到的题目不会计入训练消费。

正式模型通过 `AutoModelForCausalLM` 文本路径加载 safetensors，`trust_remote_code=false`、`USE_HUB_KERNELS=NO`、`use_kernels=false`、SDPA。每个 LoRA target 必须命中实际模型模块；报告保留完整命中列表。Qwen 的文档 EOS 和 tokenizer 对话结束 EOS 取并集，二者都结束采样。

## 冻结的优化与采样约束

`configs/qwen35_2b_grpo_train.json` 是可执行配置；早期带 `planned_unvalidated` 的 planning 配置不作为训练输入。可执行配置的 `grpo` 对象必须显式声明全部支持的字段，未知字段也会被拒绝，防止配置写了却没有生效。

| 项目 | 当前正式 pilot | 原因与证据边界 |
|---|---|---|
| 模型 | Qwen3.5-2B，固定 revision | 尚需真实权重及 CUDA 实测 |
| 采样 | Transformers 同步生成，temperature=1、top_p=1、top_k=0 | 全词表采样，训练 log probability 与采样分布一致 |
| 每题样本 | 8 | 对同一道训练题生成 8 个实际样本 |
| 微批次 / 梯度累计 | 2 / 4 | 一组 8 个样本对应一次优化器更新 |
| 更新预算 | 16 steps | 固定预算，不根据评测结果择优延长 |
| 损失 | DAPO，token importance sampling | 明确按有效 token 数归一化，不依赖 TRL 默认值 |
| 奖励归一化 | group | 使用实际组内均值与标准差；保留零方差组计数 |
| beta / num_iterations | 0 / 1 | 不引入 KL reference model；每次同步采样只更新一次 |
| LoRA | r=16、alpha=32、dropout=0 | 避免训练 dropout 改变 rollout policy |
| 截断策略 | `mask_truncated_completions=true` | 达到长度上限而未输出 EOS 的样本不贡献 loss token，仍保留其生成与奖励记录 |
| 上限 | prompt 2048、completion 512 | 实际 prompt 不截断，并验证总预算不超过模型上下文 |
| 学习率 | 1e-5，constant scheduler | AdamW，weight_decay=0，梯度范数上限 1 |
| 环境 | 单进程、单设备、bf16、activation checkpointing | 未声称显存上限、吞吐或 GPU 兼容性已经验证 |

这条入口也支持显式选择 `grpo` 和 `dr_grpo` 损失，以及 `group`、`batch`、`none` 奖励缩放。当前入口拒绝 top-k/top-p 过滤、非 1 温度、多次复用 rollout、自定义 rollout 回调、异步训练和 vLLM；扩展这些功能需要单独建立采样分布、旧策略概率与更新对齐的证据。

生成参数从固定 Transformers 版本的完整 `GenerationConfig` 默认集构造，再设置本项目明确允许的采样参数，并保存全部解析结果及 SHA256。不会继承模型仓库中未记录的强制 token、beam search、stop string 或 repetition 规则。训练时关闭 dropout，entropy bonus 为 0。

**零奖励不等于系统故障，零梯度也不等于完成了有效优化。** 每个组记录真实 rewards、样本方差、advantages、零方差标记与全零奖励标记。所有组无学习信号、所有 completion 都被截断屏蔽、梯度非有限、参数未改变、Adam 状态未更新或实际更新步数不符合预算，都会形成失败报告，不能标成成功的训练结果。

## 从冻结 train bundle 启动

先完成正式数据准入，再使用干净且已提交的源码 checkout。下面的 check-only 只验证输入，不导入 torch、不加载模型、不启动容器、不创建 run 目录。

```bash
posttrainlab prepare-rl-tasks \
  --admission datasets/mbpp_sanitized_v1/admission_manifest.json \
  --protocol configs/mbpp_code_eval_v1.json \
  --output-dir datasets/mbpp_rl_train

posttrainlab check-grpo-config configs/qwen35_2b_grpo_train.json

posttrainlab --output outputs/grpo-preflight.json grpo \
  --config configs/qwen35_2b_grpo_train.json \
  --bundle datasets/mbpp_rl_train/rl_manifest.json \
  --run-dir runs/qwen35-grpo-pilot --check-only

posttrainlab grpo \
  --config configs/qwen35_2b_grpo_train.json \
  --bundle datasets/mbpp_rl_train/rl_manifest.json \
  --run-dir runs/qwen35-grpo-pilot
```

正式训练先验证 Docker 隔离和不可变镜像，再加载模型。输出目录必须是新路径，已有运行不会被覆盖。CUDA 环境应按实际硬件安装对应 PyTorch wheel；`requirements/train-cpu.lock` 只用于 Python 3.12 CPU 软件集成，不能作为 CUDA 环境锁。

### 从已核验 SFT adapter 继续

可以同时提供 `--sft-run` 和 `--sft-reload`。前者必须是成功的真实数据 SFT launcher 报告；后者必须是与之匹配的独立进程数值重载报告。缺少任何一项、模型 revision 不一致、adapter 文件清单不完整、LoRA 配置不同、chat template 不同、重载报告对应其他运行、重载与继续训练的 device/dtype 不同或输入中途发生变化，均拒绝启动。

```bash
posttrainlab grpo \
  --config configs/qwen35_2b_grpo_train.json \
  --bundle datasets/mbpp_rl_train/rl_manifest.json \
  --sft-run runs/qwen35-sft/training_run.json \
  --sft-reload outputs/qwen35-sft-reload.json \
  --run-dir runs/qwen35-sft-grpo
```

这个路径以 `is_trainable=true` 加载已有 LoRA，继续更新相同 adapter，不叠加一个随机新 adapter。原 SFT 训练报告、重载报告、模型目录全部文件及 probe 文件都进入本次不可变输入清单，结束时复核。

## 独立进程重载与生成消费

完成最后一次 Adam 更新后、导出最终 `model/` 之前，GRPO 从真正进入 policy loss forward 且具有有效 completion loss token 的 rollout 中，选择至多两个不同训练题作为数值 probe。输入来自当时实际 prompt token 与 generated completion token；不使用参考答案，也不再次采样替代原始轨迹。

probe 保存至多 256 个输入 token、最后一个位置上的至多 64 个原始模型 logits，以及全部最终 trainable parameter 的字节摘要、shape、dtype。每条 probe 同时绑定原始 rollout ID、完整 token 序列摘要及有界前缀摘要。核验器检查 rollout 记录的 canonical ID、前缀与原始 token 摘要、实际 `loss_forwards.jsonl` 消费引用和三份训练 ledger 的文件摘要。因此只生成而未进入 loss 的样本、dev/test 样本、在重绑 probe 文件 hash 后替换的上下文都不能通过来源核验。

```bash
posttrainlab verify-grpo-reload \
  --training-run runs/qwen35-sft-grpo/training_run.json \
  --report runs/qwen35-sft-grpo/reload_verification.json \
  --device cuda --dtype bfloat16
```

该命令真正启动全新 Python interpreter，只读取原始固定 revision 基座、最终 safetensors adapter、tokenizer 和数值证据。它要求全部 trainable tensor bytes/shape/dtype 精确相同，并按固定容差比较保存前原始 logits。bf16 基座上的 fp32 LoRA 参数保留原 dtype，不能通过 `.to(dtype=...)` 偷换为舍入后的 adapter。

核验同时检查外层 launcher、内层 trainer、顶层 `initial_sft_adapter` 的模型、源码、RL bundle 与 SFT 来源是否一致；初始 SFT adapter 的库存摘要也必须与其独立重载和训练报告摘要一致。成功报告标记 `grpo_reload_verification` / `real_data_grpo`。后续 generation 配置必须同时提供 `grpo_run` 与 `grpo_reload`，并保持核验过的 device/dtype；详见 [重载契约](reload.md)、[生成入口](generation.md) 和 [统一实验](experiments.md)。

## 实际 CPU + Docker 集成

`scripts/smoke_grpo.py` 创建并保存一个随机微型 Qwen2，随后重新加载同一个离线基座。WordLevel tokenizer 有两个普通的代码 token，分别解码为完整的 `x+1` 与 `x-1` Python 函数。fixture 仅允许采样这两个代码 token，并把同样的 token support 传给 TRL fused LM head；因此损失中的 log probability 也在相同集合内重新归一化。

这项 fixture 限制只存在于显式 `software_fixture` 的注入 API，正式 launcher 无法启用。它用一个 token 表示整段代码，不能证明自然代码生成能力。其价值是用非常小的 CPU 模型，验证实际采样、实际成功与失败奖励、真实梯度、更新、保存及重载是否联通。

```bash
docker pull python@sha256:1475c4f5b6bcb7d35e57661d6f5d7429ec4041275633c15f2b49350ac898276d
python scripts/smoke_grpo.py --output-dir outputs/grpo-cpu-smoke
```

脚本的 seed **预先固定为 17**，group=8，执行两次更新。没有根据结果寻找 seed，没有固定 rollout，没有直接提供奖励向量，也不改变实际 Docker 的判分。若这个既定运行没有产生有效组或梯度，脚本失败；不自动换 seed。

fixture 的 completion 上限为 1 token，明确设置 `mask_truncated_completions=false`：完整程序由这一个普通 token 解码，随后因为预算耗尽而结束，没有伪造 EOS。`termination=length` 及被保留的有效 loss token 都进入报告。这个特例不能迁移到正式自然语言代码训练的截断处理。

额外数值核验直接比较 TRL 的 restricted-support log probability 与显式 `log_softmax`。固定 TRL 源码即使给定 support 仍报告**全词表 entropy**；报告明确保留这一含义，entropy bonus 关闭，因此它不会改变 fixture 的奖励梯度。

smoke 检查实际 Adam step、有限非零梯度、改变的参数字节、完整 adapter safetensors 及 optimizer checkpoint，然后在全新 Python interpreter 中加载已记录的原始基座与最终 adapter，对照保存前数值 probe，核对全部 trainable tensor 字节和 selected logits。成功后明确标记 `fresh_process_reload=true`。另一个复制工件把原始 probe logits 加 1.0 并同步更新文件摘要；独立比较必须仍然数值失败。两个独立报告分别保存为 `reload_verification.json` 和 `negative_reload_verification.json`。这是 CPU 软件持久化验证，不是真实 Qwen3.5 的 GPU 或泛化效果结果。

CI 的 `grpo-cpu` job 使用哈希锁依赖与实际 Docker。只有该 job 实际完成后，其 `smoke_result.json` 才是完整软件集成证据。本地没有 Docker 时，仅可做 stdlib 合同验证或显式标记的注入基础设施诊断；这类诊断不能作为真实执行奖励证据。

## 每次训练留下什么

| 产物 | 可核查内容 |
|---|---|
| `training_run.json` | 配置原始字节、源码 commit、环境、bundle、可选 SFT 与重载证据的组合身份；训练前后输入复核 |
| `grpo_result.json` | 模型/模块信息、完整生成参数、全部准入 ID、实际任务消费、组内优势、梯度、参数字节改变、实际 Adam 状态、成本与限制 |
| `rewards.jsonl` | 按实际样本追加的奖励与执行结果、源码/镜像/协议身份、完成文本与 token 摘要、链式记录摘要 |
| `rollouts.jsonl` | 真正生成的 token ID、长度、结束原因、reward、advantage、有效 loss token、完整序列与有界前缀摘要、对应 reward 记录摘要及 rollout ID |
| `loss_forwards.jsonl` | 实际完成的每次 loss forward 引用的 rollout ID 与对应优化器 step |
| `model/` | LoRA safetensors、adapter config、tokenizer 等完整模型目录；报告包含全部文件 SHA256 |
| `reload_probe/` | 保存前最终模型的有界 token 输入、原始 selected logits、实际消费的 rollout 绑定、最终 trainable 参数字节/shape/dtype |
| 独立重载报告 | 新 interpreter 的数值比较结果、精确参数核对、原始 probe/model/训练报告身份、环境与输入复核 |
| `checkpoint-N/` | 真正保存的 optimizer、scheduler、Trainer state 与 checkpoint 文件摘要 |

成本按实际生成与成功完成的 policy loss forward 统计，包含生成次数、样本次数、prompt/completion token、逐题暴露次数、训练 wall time、奖励执行 wall time，以及 CUDA 实测峰值显存。它不是 FLOPs、硬件无关吞吐或并发压测结果。

原生 `run_grpo` 的 `checkpoint_reload_verified=false` 保持不变：训练进程只捕获 probe，独立报告才证明重载成功。正式独立重载、artifact 生成消费和固定保留集比较入口现已接通；真实 Qwen3.5 权重、CUDA 运行及其保留集分数必须由实际 GPU 实验产生，CPU fixture 不能代替。当前 119 条历史训练题也不足以支持算法泛化结论；公开 MBPP 拆分不会消除预训练污染风险。
