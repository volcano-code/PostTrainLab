# 技术与招聘审计：2026-12-01

## 判断

项目基于高关注度、仍活跃的训练生态，方向适合大模型后训练算法求职。旧方案覆盖了基础，但只列 SFT/DPO/GRPO、PRM、Agentic RL 无法证明追踪了最近几个月。本次将近期变化落实为可核验的版本、数据契约、研究对照和延期边界。

范围：重点 2026-09-01 至 2026-12-01；查阅官方 GitHub 仓库/API/Release、官方招聘 JD、模型卡、论文页面。不是全市场统计或穷尽式文献综述。论文摘要中的结果属于作者报告，本项目尚未复现。

## 近期招聘的直接证据

- [百度 J107371，2026-11-18](https://talent.baidu.com/jobs/detail/INTERN/179ca572-c5bb-48fc-a7d8-8335235aa745)：岗位覆盖多步工具任务的 RL、奖励、后训练和实验闭环，相关加分项含 Agentic RL/OPD 和持续开源贡献。
- [上海 AI Lab 后训练实习，2026-11-03](https://www.shlab.org.cn/joinus/detail/7684102366311942427?mode=campus)：明确面向多轮长期任务，关注信用分配、稀疏反馈、过程奖励、轨迹筛选、失败恢复和稳定性。

这是两个岗位样本，不能用于推断招聘数量、薪资或全市场占比。项目应证明对这些研究问题的解决能力，而不是算法名称覆盖数量。

## 最近三个月的实质变化

| 日期 | 官方证据 | 我们的决定 | 当前状态 |
|---|---|---|---|
| 11-25 | [TRL v1.19.0](https://github.com/huggingface/trl/releases/tag/v1.19.0)：多教师和有状态环境蒸馏 | 主训练 API 固定这个 Release；单教师 OPD 后扩展多教师 | 选型与依赖入口，尚未运行训练 |
| 11-13 | [TRL v1.18.0](https://github.com/huggingface/trl/releases/tag/v1.18.0)：AsyncGRPO stable，陈旧度约束和采样概率处理 | 保留异步路径；完整记录策略和采样信息 | 单卡默认同步，异步未实现 |
| 09-17 | [Score Centering](https://arxiv.org/abs/2609.20807) | 将训练/推理失配列为主要正确性和消融问题 | 论文/上游核验，未复现 |
| 11-12 | [Outcome-Mass Alignment](https://arxiv.org/abs/2611.16816) | episode 与训练 row 区分，显式记录轨迹身份与目标归一化 | episode 去重已实现；优化目标尚未实现 |
| 11-22 | [DFPO](https://arxiv.org/abs/2611.29193) | 单轨迹局部反馈作为信用分配候选对照 | 研究观察；未核验成熟高 Star 实现 |
| 10 月出版 | [ZipRL，EMNLP 2026 Findings](https://aclanthology.org/2026.findings-emnlp.1614/) | 后续研究压缩后的训练信号与重放 | 变换元数据检查已实现，压缩算法尚未实现 |
| 11-04 | [AReaL v2.1.1](https://github.com/areal-project/AReaL/releases/tag/v2.1.1) | 参考过程奖励、蒸馏和截断轨迹接口 | 实现参照，不是依赖 |
| 10-09 | [slime v0.4.0](https://github.com/THUDM/slime/releases/tag/v0.4.0) | 参考统一训练入口、持久化 rollout 和恢复设计 | 实现参照，不是依赖 |
| 11 月 News | [verl main](https://github.com/verl-project/verl/blob/main/README.md) | 主线改为 V1，旧异步代码移入 recipe；后续适配固定版本 | 规模化候选，不混用旧教程 |
| 11-27 | [OpenRLHF v0.12.0](https://github.com/OpenRLHF/OpenRLHF/releases/tag/v0.12.0) | 对照其优势估计、终止状态和多轮示例的修复 | 实现参照 |

特别注意：AsyncGRPO stable 不代表 OpenEnv/Harbor harness 或 AsyncDistillation 全部 stable；发布说明仍把后者列为 experimental。

## 基础方法仍保留，但日期不能混淆

SFT、DPO、PPO、GRPO 是必要基础。DAPO、CISPO、GSPO、SAPO 等可以作基线，但不称为 2026 年秋季的新方法。不能把 TRL 中一个 loss_type 选项等同于完整论文实验、动态采样和分布式实现。

| 技术 | 安排 |
|---|---|
| SFT、DPO、同步 GRPO/RLVR | 主线 |
| 多轮工具轨迹、可验证奖励、失败恢复 | 主任务 |
| 轨迹归一化、训练/推理概率差异、策略陈旧度 | 必须记录，后续实测 |
| OPD、Agent 蒸馏、多教师路由 | 单教师先行，再做多教师 |
| 上下文压缩、过程反馈、预算控制 | 后续单因素研究 |
| PRM/ORM、rubric 辅助评价 | 按任务需要引入；优先独立程序验证 |
| MoE、MTP、FP8/FP4、多机大规模 RL | 阅读与可选扩展；未实现 |
| 多模态、VLA、Diffusion RL、多 Agent 协作 | 观察清单，不改变首个文本任务范围 |
| RAG、MCP、通用 Agent Harness | 接口或任务背景；AetherOS 承担主要系统研发 |

## 高 Star 与实际依赖

完整数量和不可变 SHA 见 [UPSTREAMS.md](../UPSTREAMS.md) 及 [API 快照](../evidence/upstreams-2026-12-01.json)。Star 是累计关注度，不是近期增速或质量评分。LlamaFactory 很受关注但本轮最新 Release 日期较早，不据此假定其主分支停止维护。

主训练栈只选 TRL v1.19.0；verl 是独立的后续规模化候选；lm-evaluation-harness 是标准任务评测参照。其他框架的“参考”不写成“集成完成”。不复制整个框架重命名，也不把上游算法归为自研。

## 模型时效与资源

[Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) 和 [4B](https://huggingface.co/Qwen/Qwen3.5-4B) 是 2026-03-02 小模型批次，Apache-2.0；模型卡与 [官方系列发布记录](https://github.com/QwenLM/Qwen3.8/blob/main/README.md) 核对了这一日期。它们不是近三个月发布，但被当前训练栈支持，适合作为待验证候选。

带视觉塔的混合 Gated DeltaNet/Attention 架构不能直接套旧 dense 模型的 LoRA 配置。本项目将先验证 text-only 路径、视觉塔冻结、LoRA target、训练/采样概率与梯度，才声称适配完成。

[NVIDIA Dory1.0-4B](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory1.0-4B-BF16) 为 2026-10-16 发布的循环/潜在递归架构，OpenMDW-1.1；列入近期开源模型观察表。未验证其后训练兼容性、中文任务效果或本机资源，不作为默认模型。

## 对原规划的五个修正

1. 不再把“列到所有热门名词”等同于项目完整性；保留可查日期的跟踪表。
2. 不把 Qwen3-1.7B 当新模型，也不凭模型命名猜测小尺寸新权重已经发布。
3. 单卡同步 RL 先实现；异步多 GPU 独立，不用 2×B200 示例推导 32GB 性能。
4. TraceCredit 的加权 reward 本身不是新颖性证明；与近期相关工作对照后提出可证伪假设。
5. CPU 测试、真实梯度、独立能力提升分别报告，避免空模型和假成绩。

工作流：来源审计与实验规划；实际检查官方网页/API与模型卡，无模型训练。本次完成后的下一项是数据和 GPU 适配验证，后续升级需复查日期与版本。

