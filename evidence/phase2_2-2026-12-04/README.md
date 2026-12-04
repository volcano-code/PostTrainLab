# Phase 2.2 / v0.6.0：真实 SFT 续训、Docker 偏好与 DPO 软件验收

**2026-12-04，源代码 CI 的 6 个 job 全部成功。** 本归档保留该次运行的 129 个原始 JSON/JSONL 文件，共 **1,259,529 bytes**；六个下载 ZIP 均先核对 GitHub artifact digest，解压后的内容没有重新格式化或改写。

- 源提交：[3b226b822ef657f11abab26b38978685603ca90d](https://github.com/volcano-code/PostTrainLab/commit/3b226b822ef657f11abab26b38978685603ca90d)
- 源 tree：`790f7f1835fa2fadf7b2586564ac37f508c4408b`
- 云端运行：[47318847554](https://github.com/volcano-code/PostTrainLab/actions/runs/47318847554)
- [机器可读汇总](summary.json)、[GitHub 原始元数据](github_metadata.json)、[ZIP member / 文件哈希清单](zip_member_index.json)
- [DPO 链路独立复核](dpo_evidence_audit.json)、[全部归档字节独立复核](archive_integrity_audit.json)

**证据范围是随机微型模型的软件集成和参考程序执行。** 本归档没有 Qwen3.5-2B 预训练权重的 GPU 更新、四策略真实模型成绩、显存适配或算法优越性结论。DPO 的受限 whole-program 词表只用于偏好采样 fixture；DPO loss 本身计算完整词表概率，生产采样也使用完整词表。

## 云端回归结果

| 检查 | 实测 |
|---|---:|
| Python 3.11 契约测试 | 377 / 377 |
| Python 3.12 契约测试 | 377 / 377 |
| 实际隔离检查 | 26 / 26 |
| 全量 train 参考程序 | 119 / 119；391 条断言通过 |
| 全量 test 参考程序 | 257 / 257 |
| 既有 SFT、生成、GRPO 与重载回归 | 通过 |
| 四策略真实数据只读 preflight | 通过；119 train / 默认 dev；没有执行模型实验 |

上面的 377 项是契约测试数量。下文的实际训练、Docker 执行和离线审计分别计数，不能将它们合并宣称为同一类测试。

## 本阶段完成的实际 DPO 链路

固定 seed 为 **17**，没有尝试其他 seed 寻找有利结果。流程从一次真实 tiny SFT 开始：SFT 保存并独立重载 → 固定 SFT 实际采样 → Docker 判分 → DPO 更新 → 保存前探针 → 新解释器重载 → 同协议生成与隔离评分。

| 环节 | 结果 |
|---|---|
| SFT | 2 次实际 optimizer updates；独立重载最大绝对误差 0.0 |
| 偏好采样 | 8 次真实生成，4 个通过、4 个断言失败；保留所有候选 |
| 偏好选择 | 严格选择采样顺序中的第一正例与第一负例，得到 1 pair |
| 初始策略 | 采样、DPO 初始化、reference 均绑定同一实际 SFT artifact |
| DPO | 2 次 optimizer updates、2 次真实 loss calls、2 次 pair exposures |
| Loss | 0.6931471824645996 → 0.6839969754219055 |
| 梯度 L2 | 0.1105736494064331、0.1381126046180725 |
| 策略变化 | 16 个 LoRA 张量变化，训练参数总数 1,792 |
| 冻结参考 | 43 个共享基座及 `ref` 张量前后 hash 一致；reference logits 不变 |
| Mask 与公式 | 每次真实 batch 的 completion-only mask、序列和官方 sigmoid loss 均核验通过 |
| Token 成本 | policy 16 input / 4 completion；reference 同为 16 / 4；诊断 forward 另记 |
| DPO 独立重载 | 16 个可训练张量字节一致；最大绝对和相对 logits 误差均为 0.0 |
| 数值阴性验证 | 原始 probe 加 1.0 并重新绑定 hash，参数仍匹配，但数值验证失败 |

DPO 的 capture process ID 为 2627，正例验证进程为 3560，负例为 3569；process instance 也分别记录并不同。独立审计从保存的 policy/reference completion logprob 重算 DPO loss，最大绝对差为 **2.9187506855876677e-08**，并交叉检查实际 consumed pair、两份 ledger、所有曝光和成本。

这里的训练 loss 变化只验证更新路径，不能解释为真实任务泛化提升。训练报告中 `checkpoint_reload_verified=false` 保留训练阶段原始状态，独立重载证据另存在 `reload_verification.json`，没有反写旧报告。

关键原始文件：

- [DPO 完整 smoke](raw/phase2-dpo-cpu-evidence/dpo-cpu-smoke/smoke_result.json)
- [固定 SFT 偏好 manifest](raw/phase2-dpo-cpu-evidence/dpo-cpu-smoke/preferences/preference_manifest.json)
- [全部真实候选](raw/phase2-dpo-cpu-evidence/dpo-cpu-smoke/preferences/candidates.jsonl)、[偏好 pair](raw/phase2-dpo-cpu-evidence/dpo-cpu-smoke/preferences/pairs.jsonl)、[Docker 奖励链](raw/phase2-dpo-cpu-evidence/dpo-cpu-smoke/preferences/rewards.jsonl)
- [DPO 训练结果](raw/phase2-dpo-cpu-evidence/dpo-cpu-smoke/training/dpo_result.json)、[实际 loss forwards](raw/phase2-dpo-cpu-evidence/dpo-cpu-smoke/training/loss_forwards.jsonl)
- [独立重载](raw/phase2-dpo-cpu-evidence/dpo-cpu-smoke/reload_verification.json)、[数值阴性报告](raw/phase2-dpo-cpu-evidence/dpo-cpu-smoke/negative_reload_verification.json)

## 保存产物的下游消费

磁盘上的 base、SFT、DPO 分别对同三道预声明 synthetic dev 任务进行一次不限制词表的 greedy generation，合计 **9 次实际生成、9 个 tokens**。DPO 生成器绑定了初始 SFT、最终 DPO artifact 和独立 reload 的身份。

| 策略 | fixture 结果 | 候选实际执行 |
|---|---|---|
| Base | 0 / 3；3 个 syntax_error | 语法解析失败，候选未进入容器执行 |
| SFT | 0 / 3；1 个 assertion_failed、2 个 runtime_error | 3 个候选通过真实 Docker 路径 |
| DPO | 1 / 3；1 个 passed、2 个 runtime_error | 3 个候选通过真实 Docker 路径 |

因此，9 次模型生成不等于 9 次候选容器执行。本次实际执行的候选为 6 条。全部失败保留在评分分母，`base_vs_sft` 与 `sft_vs_dpo` 两份配对统计经独立复算完全一致；二者 McNemar 双侧 p 均为 1.0，SFT/DPO 的描述性 bootstrap 差值区间为 [0, 1]。

**这些 0/3、1/3 是软件 fixture 数字，不能写成模型提升 33.3%。** 两个示例程序、合成题和单 seed 不支持能力或算法结论。

- [生成/评测 smoke](raw/phase2-dpo-cpu-evidence/dpo-generation-cpu-smoke/smoke_result.json)
- [SFT/DPO 配对原始报告](raw/phase2-dpo-cpu-evidence/dpo-generation-cpu-smoke/sft_vs_dpo.json)
- [四策略输入 preflight](raw/phase1-cpu-evidence/outputs/posttrain-experiment-preflight.json)

生产实验已经具备 **25 阶段 / 6 组比较**的入口，所有分支共用已验证 SFT 初始化与固定评测协议。这里归档的是 check-only 和编排契约证据，完整 Qwen 四策略 GPU 实验仍待执行。DPO/GRPO 的训练计算尚未匹配，manifest 明确记录 `training_compute_matched=false`；未完成多训练 seed、多重比较校正或新鲜保留集泛化实验。

## 复核与复现

从仓库根目录运行纯标准库复核，不加载模型、不执行候选代码：

```bash
python scripts/audit_phase22_artifacts.py \
  --training-dir evidence/phase2_2-2026-12-04/raw/phase2-dpo-cpu-evidence/dpo-cpu-smoke \
  --generation-dir evidence/phase2_2-2026-12-04/raw/phase2-dpo-cpu-evidence/dpo-generation-cpu-smoke \
  --expected-commit 3b226b822ef657f11abab26b38978685603ca90d \
  --github-run-id 47318847554 \
  --output outputs/phase22-audit-recheck.json
```

审计会核对当前实现字节与源运行的 SHA256，因此应使用本归档提交对应的源码；后续版本改变实现时应切回正确版本复核。脚本原始字节与审计报告中的 `audit_script_sha256` 一致。

复现实际 CPU/Docker 集成，需要 Python 3.12、哈希锁定训练环境、Linux Docker 和固定镜像：

```bash
python -m pip install --require-hashes -r requirements/train-cpu.lock
python -m pip install --no-build-isolation --no-deps -e .
docker pull python@sha256:1475c4f5b6bcb7d35e57661d6f5d7429ec4041275633c15f2b49350ac898276d
python scripts/smoke_dpo.py --output-dir outputs/dpo-reproduction
python scripts/smoke_dpo_generation.py --dpo-smoke-dir outputs/dpo-reproduction --output-dir outputs/dpo-generation-reproduction
```

原始 archive 不含权重、probe safetensors 或 optimizer 二进制。这里复核的是云端报告、现存原始字节和跨阶段绑定；数值重载 worker 的实际执行发生在已记录的云端 CI，不是在只含 JSON 的归档上再次运行。

`zip_member_index.json` 保留每个原始 ZIP member 的路径、字节数和 SHA256。完整 ZIP 字节不重复提交；在 GitHub artifact 仍可下载时，将六个 ZIP 按 artifact 名放入 `outputs/phase22-artifact-zips/`，并将 `zip_member_index.json` 原样复制为该目录的 `archive-index.json`，可执行 `python scripts/audit_phase22_archives.py` 复核 GitHub digest 与全部 129 个 member。哈希用于一致性校验，不是第三方签名。

本地开发时使用的 injected-backend 诊断没有混入此 raw 归档。历史 Phase 2.0、2.1 证据仍保留，各阶段 source commit 和 CI run 不互换。
