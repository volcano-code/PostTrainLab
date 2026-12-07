# 从 Phase 0 到可展示研究结果

基准日期 2026-12-01，面向 2027 年春节后实习投递。日期是研发目标，数据质量与硬件成本由真实测量修正。

## 2026-12-04 实际进度

Phase 0 已完成。Phase 1 已接入固定 revision 的 MBPP sanitized 数据，完成实际下载、去重隔离和准入（119 train / 42 dev / 257 test），实现真实 TRL SFT/LoRA 适配器与训练身份绑定。CPU 随机小模型已实际完成 2 次优化器更新、16 个 LoRA 张量变化、Adam 状态读取和同一基座重载；真实 Qwen3.5 tokenizer 已在全量 train/dev 上验证模板前缀及长度。GitHub Actions 包含这些可复核的软件检查。

Phase 1.5 已实现隔离代码执行、完整 257 条 test / 42 条 dev 的冻结评测输入、真实模型生成适配器、基模/SFT 的严格配对比较，以及实际样本/token 成本和模型产物哈希。GitHub Actions 增加 Docker 隔离检查与完整测试集参考程序执行。生成 smoke 对随机小模型调用实际 `generate()`；参考程序执行只验证软件，不计为模型成绩。

Phase 1.5 云端软件验收已通过：Python 3.11/3.12 各 198 项测试、20 项实际隔离检查、257/257 个参考程序，以及 CPU 训练/生成与固定 Qwen 元数据检查。原始报告和此前失败定位过程见 [验证归档](../evidence/phase1_5-2026-12-03/README.md)。

Phase 2.0 已实现同步 TRL GRPO、全量 train-only 奖励任务、实际 Docker 二值奖励和失败中止、逐 rollout token/reward/advantage 与梯度/优化器记录。SFT 另增加保存前数值探针与独立解释器重载。统一实验入口执行基模/SFT/dev 配对链路，手动 GPU workflow 可继续已验证 SFT 的 GRPO。

2026-12-04 云端软件验收通过：5 个 job；Python 3.11/3.12 各 280 项契约测试；26 项隔离检查；119/119 条训练参考程序、391 条断言与 257/257 条测试参考程序；实际 Docker 奖励的 16 次生成与 2 次 GRPO 更新；独立 SFT 重载及错误探针拒绝。31 份原始报告见 [Phase 2.0 归档](../evidence/phase2-2026-12-04/README.md)。

Phase 2.1 / v0.5.0 补齐 GRPO 保存前探针、独立进程 checkpoint 重载和严格产物消费。统一入口从已验证 SFT 继续 GRPO，并在同一完整 dev 任务、固定生成预算和执行环境下保留 base/SFT、SFT/GRPO、base/GRPO 三组配对结果。自动 CPU/Docker 验收覆盖 GRPO 产物的实际重新加载、生成与隔离评分；生产三策略预训练模型实验需 GPU 执行。

Phase 2.1 云端验收通过：5 个 job、Python 3.11/3.12 各 313 项契约测试、全部隔离与参考程序回归；GRPO 独立进程验证 16 个 LoRA 张量和保存前探针，最大 logits 误差 0.0，数值负例误差 1.0 被拒绝。两个磁盘策略完成 6 次真实生成及 synthetic dev 的实际评分和比较。50 份原始报告见 [Phase 2.1 归档](../evidence/phase2_1-2026-12-04/README.md)。CPU 的两个独立 SFT/GRPO 验收不是已完成 SFT→GRPO 三策略模型实验。

Phase 2.2 / v0.6.0 实现固定 SFT 偏好采样、真实 Docker 判分和标准 DPO 分支：参考适配器固定为初始 SFT，保留每个候选与无法成对任务，记录实际 completion mask、loss、梯度、Adam 状态、参数和 token 成本；DPO checkpoint 新进程重载后才能进入生成评测。统一配置将 base/SFT/SFT→DPO/SFT→GRPO 连接成 25 阶段、六组配对实验。DPO 与 GRPO 共享 SFT 初始化，尚未匹配训练计算预算。新增 CPU/Docker 验收从一次实际微型 SFT 开始验证 DPO 续训，不能代替预训练模型能力实验。

Phase 2.2 云端验收通过：6 个 job、Python 3.11/3.12 各 377 项契约；真实 tiny SFT 2 次更新后独立重载，固定采样 8 个候选经 Docker 得到 4 正 / 4 负与 1 pair，DPO 再执行 2 次更新。16 个策略张量变化、43 个基座及参考张量不变，独立 DPO 重载误差 0、数值阴性 1.0 被拒绝；下游三个磁盘策略完成 9 次生成，6 条有效 Python 实际进入容器执行。129 个原始 JSON/JSONL 文件见 [Phase 2.2 归档](../evidence/phase2_2-2026-12-04/README.md)。

Phase 2.3 / v0.7.0 增加真实 Qwen3.5 缩小混合架构的 SFT→DPO 集成、DeltaNet 实际反传、非重入 checkpoint、67-token 跨分块 cache；69 包 CUDA hash lock、严格 GPU 环境检查和单步完整模型 canary 已接通。云端 7 个 job 全通过，Python 3.11/3.12 各 387 项契约；Qwen3.5 SFT/DPO 两次更新、实际 Docker 6 正 / 2 负、独立重载误差 0、跨块 cache 误差约 1.49e-8。193 个原始 JSON/JSONL 和 10 项独立复核见 [Phase 2.3 归档](../evidence/phase2_3-2026-12-04/README.md)。GPU Runner 在 2026-12-04 核查时为空，完整模型实验仍阻断于执行资源。见 [研发说明](gpu_readiness.md)。

Phase 3.0 / v0.8.0 提前实现完整程序的多轮代码修复环境、公开反馈与终态评分隔离、独立 token/工具/时间计量，以及成功 train episode 的最终 assistant-only SFT 样本导出和真实模板标签准备。数据保持全部 119/42/257 个任务；保留测试在上游本就公开，不能当作新鲜无污染基准。HF base/已验证 SFT/DPO/GRPO adapter 可以使用新执行入口，但其全历史文本重新编码尚未满足在线 GRPO 的原始 token/logprob 轨迹要求。详见 [多轮代码修复](code_repair.md) 和 [2026-12-05 上游接口核查](../evidence/phase3_0-upstreams-2026-12-05.json)。

本阶段源码云端 CI 8/8 jobs 通过，新增 25/25 集成检查、119 题双轮参考修复（238 次公开执行 / 119 次终态评分）、真实小模型两轮生成和最终目标标签/loss 检查。126 份原始 JSON/JSONL 与 14 项独立复核见 [Phase 3.0 归档](../evidence/phase3_0-2026-12-05/README.md)。小模型本轮输出均无效，参考解修复成功不代表模型提升。

Phase 3.1 / v0.9.0（2026-12-07）实现多轮修复最终回答的真实 SFT 优化器、完整来源准入与输入快照、保存模型的独立重载和全序列/labels 重建。CPU 集成完成 2 步真实 LoRA 更新、42 条单轮 dev loss 和已保存 adapter 的两次实际生成，16/16 检查通过；全部属于明确标记的软件 fixture。详见 [多轮修复 SFT](repair_sft.md)。

尚未完成的模型验收项：Qwen3.5-2B 预训练权重的 GPU 更新和独立重载、实际显存与成本、真实 base/SFT/DPO/GRPO 分数。因此不将 Phase 1/2 标记为完整模型实验完成，也没有可写入简历的能力提升百分比。在线多轮 rollout 的原始 token/logprob 对齐、新鲜保留集和多训练种子实验仍待实现；微型随机模型的真实优化只证明软件路径。六组未校正的配对统计不能直接解释为整体显著性优势。

| 阶段 | 目标时间 | 具体交付 | 验收证据 |
|---|---|---|---|
| Phase 0 | 2026-12 第一周 | 近期来源、上游 commit、数据与轨迹契约、计划身份、CPU CI | 本仓库软件测试和 CI 报告 |
| Phase 1 | 12 月上半月 | 真实公开任务准入、固定模型/模板、单卡完整环境、SFT adapter | 真实参数更新、checkpoint 重载、基础评测和显存记录 |
| Phase 1.5 | Phase 1 内并行推进 | 代码隔离、固定生成协议、成本记录、严格配对比较 | 完整任务集参考实现与对抗失败检查；模型质量需另做真实推理 |
| Phase 2 | 12 月下半月 | SFT 与 DPO/同步 GRPO 分支对照 | 相同预算/任务划分的独立结果 |
| Phase 3.0 | 2026-12-05 提前建设 | 多轮代码修复执行、终态评分隔离、最终目标样本与 token mask | 完整参考集 Docker 验收和真实小模型接口；不代表能力增益 |
| Phase 3.1 | 2026-12-07 提前建设 | 多轮最终回答 SFT、来源快照、独立数值/token/labels 重建与磁盘策略生成 | 完整 119 条准入、2 次真实更新和软件验收；预训练模型能力待测 |
| Phase 3.2+ | 2027-01 | 在线 rollout 接口、过程信用与轨迹权重消融 | 新任务成功率、失败恢复、成本和 bad cases |
| 首个求职版本 | 2027-01 末 | 一条完整可复现训练研究链、模型或 adapter、简历材料 | 第三方能够复现实验，允许报告负结果 |
| Phase 4 | 2—4 月 | 单教师/多教师 OPD、可选远程异步、4B 迁移 | 同成本对照、至少 3 个训练种子和局限分析 |

## 优先级

必须：数据来源/隔离、SFT、DPO 单一偏好基线、同步 GRPO、可验证奖励、多轮失败恢复、严格预算和独立评测。

随后：score centering 与训练/采样失配分析、episode 权重、在线蒸馏、上下文压缩训练。先单变量改动再组合。

阅读与候选：IPO/ORPO/KTO、PPO value baseline、DAPO/GSPO/SAPO 等；并非每个算法都独立开一个模块。`loss_type` 的选项不等于完整论文复现。

资源允许再做：多卡异步、MoE、FSDP/Megatron、大规模 reward model、多模态轨迹。遥远的模型规模不列为已经支持。

## 能力验收与软件验收分开

- 软件：契约、失败处理、重现身份、实际 CI。
- 训练：真实梯度更新、checkpoint 重载与实际续训分别验证、无无声 mask/logprob 错误。
- 算法：冻结测试、匹配预算、清晰对照与消融；报告每个训练 seed 和失败案例。
- 简历：只写已完成部分；改进值必须出自可复核的实际记录。

Wilson 区间表示单次测试的二项比例不确定性，不替代多训练种子方差。固定 base model 和 test set，报告 paired task 结果；当前代码评测比较器已经实现逐题胜负、配对 bootstrap 与精确 McNemar。它要求完整匹配的任务集、提示词、模型基座、解码设置、执行环境和执行器；相关任务组的统计推断与多训练种子仍需后续实验补充。

