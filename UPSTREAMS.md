# 上游依据与选型

全表来源核验日期：2026-12-01，北京时间；集成状态更新至 2026-12-04。Star 为 API 查询时快照，不代表最近增长率。仓库和依赖不是同一概念，下面明确实际使用状态。

| 项目 | Stars | 最近稳定 Release / UTC 日期 | 许可证 | 项目角色 |
|---|---:|---|---|---|
| [huggingface/trl](https://github.com/huggingface/trl) | 19,876 | [v1.19.0](https://github.com/huggingface/trl/releases/tag/v1.19.0) / 2026-11-25 | Apache-2.0 | 主训练 API；SFT/LoRA、同步 GRPO、执行奖励已接入；真实训练软件集成见各阶段证据 |
| [verl-project/verl](https://github.com/verl-project/verl) | 24,420 | [v0.9.1](https://github.com/verl-project/verl/releases/tag/v0.9.1) / 2026-09-20 | Apache-2.0 | 后续规模化候选，独立环境 |
| [hiyouga/LlamaFactory](https://github.com/hiyouga/LlamaFactory) | 76,340 | [v0.9.5](https://github.com/hiyouga/LlamaFactory/releases/tag/v0.9.5) / 2026-05-30 | Apache-2.0 | SFT 配方和数据实现参考 |
| [OpenRLHF/OpenRLHF](https://github.com/OpenRLHF/OpenRLHF) | 10,193 | [v0.12.0](https://github.com/OpenRLHF/OpenRLHF/releases/tag/v0.12.0) / 2026-11-27 | Apache-2.0 | 优势估计与多轮 RL 参考 |
| [THUDM/slime](https://github.com/THUDM/slime) | 8,895 | [v0.4.0](https://github.com/THUDM/slime/releases/tag/v0.4.0) / 2026-10-09 | Apache-2.0 | 异步训练/恢复架构参考 |
| [areal-project/AReaL](https://github.com/areal-project/AReaL) | 5,943 | [v2.1.1](https://github.com/areal-project/AReaL/releases/tag/v2.1.1) / 2026-11-04 | Apache-2.0 | Agent RL/蒸馏/轨迹参考 |
| [alibaba/ROLL](https://github.com/alibaba/ROLL) | 3,461 | [v0.4.0](https://github.com/alibaba/ROLL/releases/tag/v0.4.0) / 2026-09-29 | Apache-2.0 | Agentic RL 对照参考 |
| [EleutherAI/lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) | 14,565 | [v0.4.13](https://github.com/EleutherAI/lm-evaluation-harness/releases/tag/v0.4.13) / 2026-08-31 | MIT | 标准评测接入候选 |

## 主训练来源固定

2026-12-04 单独复核主训练上游：TRL 为 **19,899 stars**，最近推送 `2026-12-04T03:52:08Z`；稳定 release 仍为 v1.19.0。此值是本次 [GitHub 仓库 API](https://api.github.com/repos/huggingface/trl) 和 [latest release API](https://api.github.com/repos/huggingface/trl/releases/latest) 的即时快照，已保存 [本次核验记录](evidence/trl-recheck-2026-12-04.json)。上表其余项目继续保留 12 月 1 日查询值，不声称全部重新查询。固定版本文档与安装源码均用于本阶段 GRPO 适配。

TRL v1.19.0 commit：`39c749ed9ce139c594b4e8540fecd0b3cbcf19c9`。
`pyproject.toml` 的 train extra 固定 `trl==1.19.0`、`peft==0.22.0` 和相关直接版本；完整 Python 3.12 CPU 传递依赖见 `requirements/train-cpu.lock`。核心 CPU 包不依赖训练栈。
上游源码未 vendoring，也未将其代码重新署名。其他框架仅作参考或后续候选。

## 时效与维护

AReaL 现为 `areal-project/AReaL`，旧 `inclusionAI/AReaL` 会重定向。
当前主分支可能包含 breaking changes；Release 与 main 的差别记录在机器快照。
完整 head、日期、tag 对象、peeled commit 和来源 API URL 见 [JSON](evidence/upstreams-2026-12-01.json)。
若后续更换上游，记录新 commit 和兼容性测试；不得把 main 分支名当不可变版本。

## 评测与科研引用

算法方法归原作者所有。高 Star 不等于适合本项目，刚提出的方法也不必具备高 Star。近期论文作为研究候选独立列出，见 [技术审计](docs/technology_audit_2026-12-01.md)。
