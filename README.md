# PostTrainLab

**Budget-aware post-training for verifiable multi-turn agents.**

面向大模型算法研究的可复现实验项目：在固定生成 token、工具调用和训练计算预算下，研究后训练如何提升多轮任务成功率、失败恢复与泛化能力。

## Phase 3.7 · 多种子对照与训练题采样

三组 SFT 配对中，降低学习率后 DEV 平均通过率从 46.03% 变为 47.62%。两组在线 GRPO 对照中，用历史 TRAIN 奖励筛题使非零梯度步数从 13/32 增至 24/32，DEV 平均通过率从 41.67% 变为 44.05%。两项通过率差的区间都包含零。等候选数的偏好采样回放将可配对题数从 49 增至 60。详见[逐题对照、开销和复现说明](evidence/phase3_7-ablation-2026-12-13/README.md)。

## Phase 3.6 · CUDA FP32 偏好训练与开发集对照

119 道 TRAIN 题采样 476 次，得到 49 组有效偏好。分别完成 SFT、DPO 与在线 GRPO 的 16 步小预算实验。同一批 42 道 DEV 上，原始检查点通过 21 题，三个训练版本均通过相同的 18 题。原生 BF16 缓存检查仍未通过。详见[逐题结果、训练信号与复现方式](evidence/phase3_6-fp32-2026-12-13/README.md)。

## Phase 3.5 · 结构化反馈与偏好信号

13 道短程序 TRAIN 首败题的四组对照均未恢复成功。局部替换增加了程序变动和运行错误。两份 LoRA 的分块 FP32 计算在 26 个 CPU 缓存检查位置均通过原容差。原生 BF16 和 GPU 随机采样仍待解决。详见[对照实验、缓存数值与采集预检](evidence/phase3_5-train-2026-12-12/README.md)。

## Phase 3.4 · 公开执行反馈与重复提交

50 道首轮失败题中，10 道可提供返回类型差异或异常类别。固定首答的 CPU FP32 对照中，新增反馈使 3 道题的输出发生变化，两组均未修好题目。另一项规则重放在 41 道连续重复题上只适用 1 道，恢复总数保持在 1/50。详见[两项实验、精度诊断及复现方式](evidence/phase3_4-train-2026-12-12/README.md)。

## Phase 3.3 · 真实纠错轨迹审计

对 119 道训练题做最多三轮的完整程序修复。64 道最终成功里，63 道首轮就成功，仅 1 道由失败转为成功。41 道连续重复提交题追加修订提示后，第三轮输入全部变化，输出逐 token 一致。已验证同题同答案的历史配对，因只有 1 道合格题，暂缓双 LoRA 训练。详见[分组统计、逐题指纹和复现命令](evidence/phase3_3-train-2026-12-12/README.md)。

## Phase 3.2 开发版 · 固定实验与配对修复

在同一题面、同一首答和相同重试上限下，具体的公开检查结果能多修好几道题？新增 `repair-paired` 和 `compare-repair`，分别运行与复核成对反馈实验。首轮生成和公开判分共享，失败后才分叉。保留所有失败与预算截断，分别核算两组逻辑成本和去重后的实际调用。

运行 `python scripts/check_phase32.py --output outputs/phase32-plan.json` 可离线检查 13 个固定输入和计划预算。详见 [开发与验收说明](docs/phase32.md)。软件验收、设备单步检查和正式模型结论分别报告。

**2026-12-12 开发集实测**　Qwen3.5-2B 起点单轮通过 22/42，16 步 LoRA SFT 通过 19/42。另在首轮展示一条公开断言的修复协议中，同一 SFT 收到通用失败提示或公开状态提示均通过 22/42。两组各自的 19 道首败题均未恢复，18 道题反复提交相同代码。详见 [逐题结果、成本与局限](evidence/phase3_2-dev-2026-12-12/README.md)。这些结果来自单次贪心开发集试跑，原始 BF16 逐项缓存检查仍未通过。

## Phase 3.1 基线：多轮修复 SFT 训练、独立重载与保存模型生成

**Phase 3.1 / v0.9.0（2026-12-07）** 将多轮成功轨迹接入真实 TRL/PEFT 优化器：最后一次成功 assistant 回答参与损失，先前错误回答和反馈保持为上下文。训练入口回溯完整修复记录，与原 admission 的 train/dev 和 train verifier 精确绑定，保存可重新验证的输入快照；脚本参考策略只能作为软件 fixture。新变体 `repair_final_assistant` 贯穿训练、保存、独立重载和生成，不能通过重写标签冒充普通单轮训练。

实际 CPU 集成已通过 **16/16 检查**：119 条修复样本全部验证真实 token/mask，2 次 LoRA 更新实际消费 2 条 train 样本、2,680 输入 / 341 监督 tokens，42 条原始单轮 dev 完成 loss 计算。16 个 LoRA 张量变化；独立进程重载参数字节一致、保存前后探针误差 0，并使用保存的 tokenizer 重建完整训练序列与 labels。已保存的 adapter 随后完成两次真实生成，输入 866→1025 tokens、输出各 8 tokens。生成中的反馈是明确标记的合成消息，不是自主修复成功证据。

生产入口 `repair-sft`、GPU pilot 配置与保存模型 `repair-code` 配置已经接通。**完整 Qwen3.5-2B GPU 更新、显存实测、多轮能力增益与在线多轮 GRPO 仍未验收。** 原始 dev loss 仅是单轮 teacher-forced 诊断。来源、命令与证据边界见 [多轮修复 SFT](docs/repair_sft.md)。

**2026-12-07 云端验收：8/8 jobs 通过。** Python 3.11/3.12 各收集 492 项契约，真实依赖 repair job 的 69 项测试全部通过。三份原始 ZIP 的 **91 个文件**已完整归档，包含随机 base、LoRA、optimizer、模板、轨迹与输入快照，另有 10 份可读 JSON 和标准库字节复核脚本。来源 CI、实际成本和限制见 [Phase 3.1 归档](evidence/phase3_1-2026-12-07/README.md)。

### Phase 3.0：执行环境与样本导出

**Phase 3.0 / v0.8.0** 新增真实模型驱动的完整程序修复入口：每轮生成代码、在 Docker 中执行公开测试、将白名单反馈放入下一轮上下文，停止交互后仅执行一次保留测试评分。119 / 42 / 257 个 train / dev / test 任务完整冻结，不筛掉困难任务。公开首条断言与终态其余断言分开保存并绑定原始数据来源；这些断言在上游本就公开，不能包装成新鲜或无污染 benchmark。

环境分别计量生成回合、真实模型 token、实际 Docker 调用、verifier RPC 与时间。正常终止、预算截断和基础设施失败各自保留语义。成功 train episode 可以导出一条最终 assistant 目标；历史错误答案和公开反馈只作上下文，实际 tokenizer 检查所有历史标签为 `-100`。Phase 3.0 完成执行、导出和 token mask 准备，Phase 3.1 在其上实现实际训练。命令、协议和证据边界见 [多轮代码修复](docs/code_repair.md)。

**2026-12-05 云端验收：8/8 jobs、25/25 多轮集成检查通过。** 完整 119 题参考程序各经历两轮修复，实际执行 238 次公开 Docker 检查和 119 次终态评分。随机 tiny Qwen2 完成两次真实生成，输入 785→963 tokens、输出各 8 tokens，两轮均为无效 Python，未进入 Docker。最终目标标签检查得到 1009 总 tokens / 976 屏蔽 / 33 监督；真实模型 loss 与独立交叉熵差为 0。Python 3.11/3.12 各收集 450 项契约，依赖保护跳过的真实 tokenizer 项在 repair job 的 27 项训练依赖测试中通过。**126 份原始 JSON/JSONL、三个 ZIP digest 和 14 项独立复核**见 [Phase 3.0 归档](evidence/phase3_0-2026-12-05/README.md)。参考程序和随机模型均为软件证据。

此前 v0.7.0 在 **TRL v1.19.0 的 SFT / DPO / 同步 GRPO** 链路上增加 **Qwen3.5 混合架构验证、CUDA 哈希锁与真实模型单步执行检查**。固定的已验证 SFT 在完整 train 上真实采样，Docker 执行结果决定 chosen/rejected；DPO 与 GRPO 都从同一个 SFT checkpoint 开始。DPO 参考策略使用该版本 TRL 复制的冻结 SFT adapter，实测 completion-only mask、实际 loss、参考参数稳定性、梯度与 Adam 更新。训练产物通过保存前探针和新进程数值重载后，才能进入同任务评测。

统一入口支持 base、SFT、SFT→DPO、SFT→GRPO **25 个阶段、6 组配对报告**。四策略共用完整 dev 与固定推理预算；偏好采集和两种算法的训练计算成本分别记录，**不声明训练成本相同或算法已提升模型能力**。DPO 是必要的经典偏好基线，不以版本新旧冒充算法新颖性。多轮训练接口、新鲜保留集和多训练种子研究继续按路线图推进。

MBPP sanitized 427 条原始任务经过固定规则准入后，得到 **119 train / 42 dev / 257 test**。CPU 集成测试通过实际 SFTTrainer 对微型随机 Qwen2 执行 **2 次优化器更新**，验证梯度、参数变化、Adam 状态和同一基座上的适配器重载；生成 smoke 使用真实 `model.generate()` 检查预算与重复运行。隔离评测 CI 执行全部 257 条测试任务的参考程序，并检查容器限制与故障分类。这些是软件证据。**Qwen3.5-2B 完整权重训练、基模/SFT 实际分数和 RTX 5090 D 显存适配仍待 GPU 实测。**

SFT、DPO 与 GRPO 均支持**新解释器与保存前探针对比**，同时检查全部可训练参数的字节、形状和精度。GRPO 从训练集冻结公共任务与私有 verifier，真实采样代码并在隔离容器中打分；执行器故障使训练中止，错误程序得到 0 分。记录原始 completion token、奖励、advantage、梯度、参数变化、优化器状态与实际成本。微型模型的受限词表只用于软件验收；生产路径使用完整词表。

**Phase 2.3 / v0.7.0：**新增真实 8 层 Qwen3.5 架构的 SFT→Docker 偏好→DPO 验收，观察非重入 checkpoint 下 DeltaNet 的实际反传，验证 67-token 跨分块缓存与独立重载；新增 69 包 CUDA 哈希锁、`gpu-doctor` 和完整 Qwen 单步 canary。**7 个云端 job 全通过**，Python 3.11/3.12 各 **387 项**契约；Qwen3.5 SFT/DPO 各两次更新，偏好 6 正 / 2 负，独立重载误差均为 0，缓存误差约 `1.49e-8`。**193 份原始 JSON/JSONL**和独立数值/字节复核见 [本阶段归档](evidence/phase2_3-2026-12-04/README.md)。2026-12-04 已登录页面检查显示仓库无自托管 Runner，完整 2B GPU 四策略实验仍未执行。设计、命令和边界见 [Phase 2.3](docs/gpu_readiness.md)。

**2026-12-04 / Phase 2.2 云端验收通过：**6 个 CI job，Python 3.11/3.12 各 **377 项**契约测试。新增链路从真实 tiny SFT 的 2 次更新开始，独立重载后固定采样 8 个候选，Docker 判为 4 正 / 4 负并选择 1 pair；DPO 完成 2 次更新、16 个 LoRA 张量变化，43 个基座及参考张量保持不变。独立 DPO 重载最大误差 **0.0**，改动 1.0 后重新绑定哈希的探针被数值拒绝。保存的 base/SFT/DPO 完成 **9 次生成**，其中 6 个有效 Python 候选实际进入 Docker 评分，3 个语法失败保留在分母。**129 个原始 JSON/JSONL 文件**、六个 ZIP digest 与独立复核见 [Phase 2.2 验证归档](evidence/phase2_2-2026-12-04/README.md)。这些是软件证据，完整 Qwen 四策略 GPU 实验尚未完成。

**2026-12-04 / Phase 2.1 云端验收通过：**5 个 CI job；Python 3.11/3.12 各 **313 项**契约测试、**26 项**隔离检查、全部 **119 条 train 参考程序 / 391 条断言**和 **257 条 test 参考程序**通过。GRPO 实际采样 16 个程序、由 Docker 判分并完成 2 次 Adam 更新；16 个 LoRA 张量在独立进程重载后字节完全一致，保存前探针 logits 最大误差 **0.0**，数值负例误差 **1.0** 被拒绝。保存的基模和 GRPO adapter 又完成 **6 次实际生成**、冻结 synthetic dev 的隔离评分与同协议比较。**50 份原始报告**和哈希见 [Phase 2.1 验证归档](evidence/phase2_1-2026-12-04/README.md)。这些数值属于软件集成与参考程序验收；完整预训练模型 SFT→GRPO 三策略实验仍待 GPU 执行。

上一阶段的 280 项契约测试、GRPO 训练与 SFT 独立重载证据保留在 [Phase 2.0 验证归档](evidence/phase2-2026-12-04/README.md)。

此前 Phase 1.5 的四个 CI job、198 项契约测试及原始评测报告完整保留在 [2026-12-03 验证归档](evidence/phase1_5-2026-12-03/README.md)，没有用本轮结果覆盖历史记录。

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

## 真实训练软件验证（Python 3.12 / CPU）

```bash
python3.12 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install --require-hashes -r requirements/train-cpu.lock
python -m pip install --no-build-isolation --no-deps -e .
posttrainlab doctor --training
python scripts/smoke_sft.py --output-dir outputs/sft-cpu-smoke
python scripts/smoke_generation.py --output-dir outputs/generation-cpu-smoke
```

测试在本地生成随机小模型与 fixture 数据，不下载预训练权重；通过同一个 SFT 适配器执行训练、保存和数值重载，报告明确标记 `software_fixture`。CPU 锁文件包含完整传递依赖、wheel 哈希和 PyTorch CPU 下载源，**不能用于 CUDA 环境或 Python 3.11**。重新执行时请使用新的输出目录。

## 已实现的能力

| 模块 | 实际行为 | 不能由此证明的事 |
|---|---|---|
| `fetch-data` / `prepare-data` | 固定 URL、SHA256、许可署名；跨划分 prompt/AST 重复隔离；verifier 与 SFT 数据分离 | MBPP 是历史公开基线，不能排除预训练污染 |
| `gpu-doctor` / GPU canary | 锁定版本、后端策略、设备/BF16/空闲显存；实际 CUDA loss、单步 Qwen 更新/独立重载/缓存检查入口 | CPU CI 仅验证拒绝与诊断；真实 GPU canary 及完整实验待执行 |
| `sft` | 真实 TRL/PEFT 优化；回答标签；LoRA 实际命中；梯度、参数变化和 optimizer checkpoint | 2B/GPU pilot 仍需实际设备运行；没有能力提升结论 |
| `repair-sft` | 完整 train 修复来源与 admission 绑定；最终 assistant-only 优化；输入快照、variant 与全序列/labels 独立重建；保存 adapter 实际生成 | CPU 参考轨迹和随机模型是软件证据；单轮 dev loss 不是修复成功率，尚未完成在线多轮 GRPO |
| `smoke_sft.py` | CPU 实际更新小模型，保存 Adam 状态、重载相同基座与 adapter、比较 logits | 软件数值集成，不是预训练模型实验 |
| `check_sft_tokenizer.py` | 固定 Qwen tokenizer；全量 train/dev 模板、前缀和长度检查 | 不验证模型 forward、CUDA 或任务完成率 |
| `prepare-code-eval` | 验证数据准入，冻结完整 dev/test 集、函数签名、提示词、独立 verifier 与协议哈希 | 历史公开数据的训练流程隔离不等于消除预训练污染 |
| `generate-code` | 固定基座 revision；完整 SFT/DPO/GRPO adapter 文件清单；DPO/GRPO 必须有独立重载证据；一次贪心生成，记录实际 token 与结束原因 | 随机微型模型 smoke 不等于真实 Qwen 推理或任务提升 |
| `evaluate-code` | 候选程序在无网络、只读、限资源容器内执行；断言与评分留在控制器；执行器故障使整轮无效 | 容器共享宿主内核；参考答案通过不等于模型通过率 |
| `compare-code-eval` | 同任务、预算、实际解码设置、运行环境和执行器的严格匹配；逐题胜负、配对 bootstrap 和 McNemar | 单次固定测试集的区间不代表训练种子方差或算法因果优势 |
| `prepare-rl-tasks` / `VerifiedCodeReward` | 仅消费全量 train；固定公共签名和私有断言；Docker 二值奖励、哈希链 ledger；基础设施故障立即中止 | 训练奖励不是保留集分数；不排除奖励漏洞或预训练污染 |
| `collect-preferences` | 固定已验证 SFT、全量 train、每题 K 次真实采样；Docker 二值评分；保留所有候选、无法成对覆盖与奖励 ledger | 受限微型 fixture 验证软件；生产偏好覆盖率须实际模型采样 |
| `dpo` | 从同一 SFT 继续训练，冻结初始 SFT 参考；官方 sigmoid loss；实际 token/mask、参考参数、梯度和 optimizer 核验 | 单一经典基线；没有模型质量、GPU 显存或同计算成本优势结论 |
| `grpo` | 真实 TRL 同步采样、组相对优势、policy loss 和 LoRA 更新；采样分布与训练概率一致；显式截断与零方差统计 | `loss_type=dapo` 不等于完整 DAPO 论文复现；未完成 GPU 或能力验收 |
| `verify-sft-reload` / `verify-dpo-reload` / `verify-grpo-reload` | 新进程重载固定基座和 safetensors adapter，比较保存前探针与所有可训练张量；GRPO/DPO 探针绑定实际被 loss 消费的 rollout / preference pair | 不等于 optimizer 断点续训，有限探针不证明全输入数值等价 |
| `experiment` | 独立进程执行基模/SFT/可选 DPO、GRPO 分支；完整 dev 默认；产物与输入逐阶段核对；四策略六组对照保留全部结果 | 入口、check-only 和编排单测不等于真实 GPU 实验完成；六次比较不构成整体显著性结论 |
| SFT 成本与产物身份 | 实际成功前向的样本暴露次数、输入/监督 token、阶段耗时和保存文件哈希；有 CUDA 时记录峰值显存 | CPU 报告的 GPU 数值为空；不推算 2B 的显存或训练速度 |
| `data-audit` | 流式 JSONL、来源/许可标签、文件哈希、全文件 ID、prompt 和任务组跨 split 泄漏检查 | 语义近重复清除、许可证法律结论、真实数据质量 |
| `trajectory-audit` | token/role/loss mask/logprob 对齐；工具观察排除；终止/截断；上下文变换声明；episode 去重 | 实际 tokenizer 对齐或行为策略概率来源真实 |
| `summarize-eval` | 每题一次尝试、统一模型/协议、pass@1、Wilson 区间、任务族宏平均、token/工具成本 | 模型运行完成或种子间方差；本模块只汇总输入记录 |
| `plan` | 配置、模型 revision、数据、协议、Git SHA、环境版本组成不可变身份 | 计划已经执行、数据经过语义审查、训练可装入显存 |
| `doctor` | CPU 基础能力；按需检查训练导入、CUDA 设备 | 梯度更新正确性、模型性能、显存峰值 |

数据中的 `synthetic` 表示内容是否合成，`fixture` 表示是否仅供软件测试，两者含义不同。测试样例必须用 `--allow-fixture` 才能生成计划，产物始终标记为 fixture。

## 如何使用真实数据

已接入固定来源的 MBPP sanitized。以下命令在已提交且干净的源码 checkout 中运行，数据和输出目录已加入 Git 忽略规则：

```bash
posttrainlab fetch-data \
  --source configs/datasets/mbpp_sanitized.json \
  --destination datasets/raw/mbpp-sanitized.json
posttrainlab prepare-data \
  --source configs/datasets/mbpp_sanitized.json \
  --raw datasets/raw/mbpp-sanitized.json \
  --destination datasets/mbpp_sanitized_v1
posttrainlab --output outputs/sft-preflight.json sft \
  --config configs/qwen35_2b_sft_pilot.json \
  --admission datasets/mbpp_sanitized_v1/admission_manifest.json \
  --run-dir runs/qwen35-2b-sft-pilot --check-only
python scripts/check_sft_tokenizer.py \
  --config configs/qwen35_2b_sft_pilot.json \
  --admission datasets/mbpp_sanitized_v1/admission_manifest.json \
  --output-dir outputs/qwen35-tokenizer
```

`--check-only` 校验来源、文件、配置和源码身份，不下载模型、不运行训练。tokenizer 检查只下载同一固定模型 revision 的分词器与模板；它不加载权重，也不读取测试集内容。完整 GPU 命令与验收见 [SFT 文档](docs/sft.md)，数据来源与隔离规则见 [MBPP 文档](docs/data_mbpp.md)。

## 隔离评测与基模/SFT/DPO/GRPO 对比

评测使用单独的 `mbpp-sanitized-signatures-v1` 派生协议：只提供任务描述和被测试函数的签名，每题一次、最多 512 个新 token、关闭 thinking。分数不能冒充 MBPP 官方标准提示下的成绩。开发阶段使用 dev，测试集在模型与配置冻结后评测。

在 Linux 本地 Docker 环境中准备镜像与任务；容器服务和生成设备可以位于受控云端：

```bash
docker pull python@sha256:1475c4f5b6bcb7d35e57661d6f5d7429ec4041275633c15f2b49350ac898276d
posttrainlab sandbox-doctor --protocol configs/mbpp_code_eval_v1.json
posttrainlab prepare-code-eval \
  --admission datasets/mbpp_sanitized_v1/admission_manifest.json \
  --protocol configs/mbpp_code_eval_v1.json \
  --output-dir datasets/mbpp_eval_dev --split dev
```

在 GPU 环境执行基模生成，候选内容不直接执行于推理进程：

```bash
posttrainlab generate-code \
  --config configs/qwen35_2b_generation.json \
  --bundle datasets/mbpp_eval_dev/bundle_manifest.json \
  --run-dir runs/qwen35-base-generation
posttrainlab evaluate-code \
  --bundle datasets/mbpp_eval_dev/bundle_manifest.json \
  --predictions runs/qwen35-base-generation/predictions.jsonl \
  --generation-manifest runs/qwen35-base-generation/generation_manifest.json \
  --output-dir runs/qwen35-base-evaluation
```

完成 `runs/qwen35-2b-sft-pilot` 的真实 SFT 后，以 `configs/qwen35_2b_sft_generation.json` 重复生成、评测，输出目录分别使用 `runs/qwen35-sft-generation`、`runs/qwen35-sft-evaluation`。该配置的 `sft_run` 相对配置文件目录解析，要求真实训练记录与 `model/` 并列且所有文件哈希一致。随后比较：

```bash
posttrainlab --output outputs/base-vs-sft.json compare-code-eval \
  runs/qwen35-base-evaluation/evaluation_manifest.json \
  runs/qwen35-sft-evaluation/evaluation_manifest.json
```

这里的命令定义可复核运行步骤；仓库尚未提供真实基模/SFT 分数。CI 的 `check_code_eval.py` 使用公开参考答案验证完整执行链，产物明确标记 `reference_code`、`fixture=true`、`model_quality_evaluated=false`。没有 Docker 时直接拒绝执行，不降级到宿主 Python。

## 一次运行完整开发实验

已准备准入数据、CUDA 训练环境和 Docker 时：

```bash
posttrainlab experiment --config configs/qwen35_2b_posttrain_experiment.json --run-dir runs/qwen35-base-sft-dpo-grpo-dev --check-only
posttrainlab experiment --config configs/qwen35_2b_posttrain_experiment.json --run-dir runs/qwen35-base-sft-dpo-grpo-dev
```

此入口先完成固定起点模型与 SFT 的评测，再由固定 SFT 采样 train 偏好并训练 DPO，最后从原始 SFT 单独训练 GRPO。每种已训练策略都独立重载后评测。四种策略共用全部 **42 条 dev**、每题一次、最多 **512 个新 token**，保留六组配对统计、全部日志、哈希和实际成本。`qwen35_2b_sft_experiment.json`、`qwen35_2b_dpo_experiment.json`、`qwen35_2b_grpo_experiment.json` 分别保留二/三策略入口。

云端 GPU 手动 workflow 默认先执行独立单步 canary；`canary_only=false` 时通过检查后继续完整四策略实验，要求已配置的受控 runner。自动 CPU CI 新增实际 tiny SFT→独立重载→固定采样/Docker 偏好→DPO→独立重载→下游生成评测，产物明确标记为 `software_fixture`。详见 [完整实验文档](docs/experiments.md)、[偏好采集](docs/preferences.md) 与 [DPO 实现](docs/dpo.md)。

同步 GRPO 的真实数据入口：

```bash
posttrainlab prepare-rl-tasks --admission datasets/mbpp_sanitized_v1/admission_manifest.json --protocol configs/mbpp_code_eval_v1.json --output-dir datasets/mbpp_rl_train
posttrainlab grpo --config configs/qwen35_2b_grpo_train.json --bundle datasets/mbpp_rl_train/rl_manifest.json --run-dir runs/qwen35-grpo-pilot --check-only
```

实际训练去掉 `--check-only`。从 SFT 继续训练时，额外提供 `--sft-run` 与 `--sft-reload`，分别指向真实训练记录和独立重载报告；已有 LoRA 权重继续优化。完成后运行 `verify-grpo-reload`，再由同时声明 `grpo_run` 与 `grpo_reload` 的生成配置消费产物。完整实验入口自动传递这些路径。参数、限制与验收见 [GRPO 文档](docs/grpo.md)。原有 `qwen35_2b_grpo_pilot.json` 是 Phase 0 的研究计划配置，执行训练使用 `qwen35_2b_grpo_train.json`。

自有数据则按 [数据与轨迹契约](docs/data_contracts.md) 生成 JSONL；以下是通用审计与计划接口示例，文件应由实际数据流程提供：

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
- 当前 SFT API 环境：[Transformers v5.25.1](https://github.com/huggingface/transformers/releases/tag/v5.25.1)、PEFT 0.22.0、datasets 5.2.0；完整 CPU 依赖见锁文件，CUDA 独立验证。
- 规模化候选：verl **v0.9.1**，未来独立环境验证，避免混用 main 的迁移中 API。
- 评测参考：lm-evaluation-harness，接入标准任务时冻结 task config、数据和版本。
- 单卡候选：Qwen3.5-2B；4B 为迁移验证。旧 Qwen3-1.7B 仅作历史 dense 对照，不能称为最新模型。
- 本地默认同步 GRPO。TRL AsyncGRPO 采用独立训练/生成 GPU，作为可选远程多 GPU 路径。
- TraceCredit 是研究假设，未声称新算法或有效性；我们将检验信用分配和轨迹权重在等预算条件下的作用。
- MBPP 是用于调通数据与训练链的历史基线。后续研究将加入新鲜保留集与多轮工具环境，不能因训练库较新，就将旧数据集称为前沿评测。

所有上游 Star、许可证、日期和 commit 见 [上游表](UPSTREAMS.md) 和 [机器可读快照](evidence/upstreams-2026-12-01.json)。本仓库没有把八个框架全部集成，也未重新包装其代码。

## 文档

- [2026-12-04 Qwen3.5 混合架构与 CUDA 前置检查归档](evidence/phase2_3-2026-12-04/README.md)
- [2026-12-04 真实 SFT→Docker 偏好→DPO 与下游消费归档](evidence/phase2_2-2026-12-04/README.md)
- [2026-12-04 GRPO 独立重载、产物生成与配对评测归档](evidence/phase2_1-2026-12-04/README.md)
- [2026-12-04 同步 GRPO、独立重载与训练奖励实测归档](evidence/phase2-2026-12-04/README.md)
- [2026-12-03 隔离评测、生成与成本实测归档](evidence/phase1_5-2026-12-03/README.md)
- [2026-12-03 云端实测报告归档](evidence/phase1-2026-12-03/README.md)
- [SFT 实现、运行与验收](docs/sft.md)
- [固定 SFT 偏好采集与完整覆盖审计](docs/preferences.md)
- [DPO 参考策略、实际 loss 与续训验收](docs/dpo.md)
- [同步 GRPO 与采样概率一致性](docs/grpo.md)
- [训练任务与可验证奖励](docs/rl_rewards.md)
- [独立 SFT/DPO/GRPO 重载与数值证据](docs/reload.md)
- [Qwen3.5 架构验证与 CUDA 执行准备](docs/gpu_readiness.md)
- [完整四策略实验与云端 GPU 入口](docs/experiments.md)
- [冻结任务、独立评分与配对统计](docs/code_evaluation.md)
- [真实生成、adapter 核对与成本](docs/generation.md)
- [Docker 隔离边界与故障处理](docs/sandbox.md)
- [MBPP 来源、去重与准入协议](docs/data_mbpp.md)
- [2026-12-01 技术与招聘审计](docs/technology_audit_2026-12-01.md)
- [架构与研究问题](docs/architecture.md)
- [阶段路线与可核验交付](docs/roadmap.md)
- [数据与轨迹契约](docs/data_contracts.md)
- [训练环境和显存预算](docs/compute.md)

## 开源说明

自有代码使用 Apache-2.0。依赖、模型、数据分别遵守各自许可证；详见 [NOTICE](NOTICE) 与上游证据。开源贡献必须基于真实复现、定位和修改，不以 Issue/PR 数量代替质量。

