# Phase 3.1：真正训练并重载多轮修复 SFT

2026-12-07，v0.9.0。本阶段将 Phase 3.0 的成功轨迹导出接入共享的 TRL SFTTrainer：运行 optimizer、保存 LoRA 和 Adam 状态、在独立解释器重载，并从保存后的模型执行新的多轮生成。固定生产起点仍是 Qwen3.5-2B 的同一 revision；本阶段的实际数值验收使用随机缩小模型，属于软件证据。完整预训练权重的 GPU 训练和多轮能力增益尚未测得。

## 训练目标与验证含义

训练输入来自完整的 **train** 修复运行。每个正常终止、未被预算截断、最后候选同时通过公开和终态检查的 episode，最多贡献一条权重为 1 的样本。先前 assistant 的错误尝试和 user 形式的公开反馈保留在上下文，所有相应标签为 `-100`。只有最后成功回答及模板实际产生的结束标记参与损失。任一序列超过配置长度、模板前缀不一致或没有目标 token，整个数据准备失败，不删掉困难样本。

dev 使用同一个 dataset admission 的原始单轮问题和参考答案，报告 `dev_objective=admitted_single_turn_teacher_forced`。它是 teacher-forced loss 诊断，不能解释成多轮修复成功率或未见任务 pass@1。train 上的最终测试参与成功样本选择；这不是 heldout 评测。训练准入和训练阶段均不读取 test 内容或 dev/test verifier。

算法方法仍是 `sft`；新配置显式声明 `sft_variant=repair_final_assistant`。普通单轮 SFT 的变体为 `admitted_single_turn`，历史产物缺省值保持兼容。多轮变体从固定实验起点加载一个新的 LoRA adapter，本版本不续训前一轮 SFT adapter，也不实现 replay-based online GRPO。

## 从原始准入到模型产物的来源验证

导出 JSONL 的自述字段不直接构成训练许可。[数据 loader](../src/posttrainlab/repair_sft.py) 会重新验证完整 source repair run，包含未被选中的失败 episode，并重建成功筛选、公开对话、最终回答、样本权重和所有统计。改动数据后仅重算文件哈希不能绕过重建比较。

[训练准入](../src/posttrainlab/repair_training.py) 随后将 source RL bundle 与原 admission 对齐：检查 admission ID 和字节哈希、train/dev 字节、train verifier 字节、全量 train ID 与 dev 分离，以及 dev/test 的声明指纹。它使用原 train 记录和 train verifier 重新生成源公共任务与私有测试，再与修复运行的冻结源比较。因此，仅保留原 admission 哈希声明并改写 prompt 的 bundle 也会被拒绝。

运行目录中的 `repair_inputs/` 包含必要输入的完整冻结副本：导出、轨迹、源任务、train verifier、原始 train/dev 和 admission。快照不会复制 test 或 dev/test verifier 文件。私有 TRAIN 测试只用于控制器准入，进入 dataloader 的字段只有经过白名单导出的公开 messages 与最终回答标签。

生产 `repair-sft` 不接受 scripted/reference fixture。CPU 验收必须显式保留 `software_fixture`，注入真实随机模型和 tokenizer，并提供训练前保存的原始 base。来源类型无法通过把导出标签改成 `fixture=false` 获得升级。

## 保存、独立重载与生成

训练沿用 [共享 SFT 实现](../src/posttrainlab/sft.py)，记录每个成功 loss forward 的实际样本、输入 token、监督 token、梯度、optimizer 步数和可训练张量变化。准入 119 个样本不表示一个两步 smoke 已优化全部 119 个样本，报告分开列出 admitted IDs 与 consumed episode IDs。

保存前从真正完成训练的内存模型采集有限 logits 探针，记录所有最终可训练张量的 SHA256、形状和精度；随后保存 safetensors adapter、tokenizer、optimizer 和 scheduler。重载在新的 Python 解释器执行，校验最终 tensor 字节和探针数值。诊断 logits 使用最多 256 token 的前缀，不能由此声称所有上下文的数值等价。

多轮变体额外绑定完整训练序列和 labels 的哈希、实际消费的 episode/task/source episode 身份。独立进程使用**已保存的 tokenizer**重新准备修复序列，比较整个序列和监督标签，检查探针确实来自这些序列。通过后才写入 `repair_token_reconstruction_verified=true`。variant 贯穿 config、训练结果、launch identity、探针、reload report 和生成 metadata；保留 repair 来源却将所有 variant 重写成单轮也会被拒绝。

下游生成仍使用 `sft_run` / `sft_reload`，但 repair SFT 必须提供独立重载报告。[保存模型生成配置](../configs/qwen35_2b_repair_sft_generation.json) 可直接用于既有 `repair-code`。这一步验证产物能够被真正加载和生成，不等于 optimizer 断点续训。

## GPU 生产执行入口

以下命令在已准备好 CUDA 环境、通过既有 GPU 检查、拥有干净源码 checkout 和真实模型 train repair run 后使用。执行资源和模型文件必须实际可用，仓库中的参考策略验收轨迹不能代替该生产输入。

```bash
posttrainlab export-repair-sft \
  --run runs/qwen35-base-repair-train/repair_run.json \
  --output-dir datasets/qwen35-repair-sft

posttrainlab --output outputs/repair-sft-preflight.json repair-sft \
  --config configs/qwen35_2b_repair_sft_pilot.json \
  --admission datasets/mbpp_sanitized_v1/admission_manifest.json \
  --export datasets/qwen35-repair-sft/repair_sft_manifest.json \
  --source-run runs/qwen35-base-repair-train/repair_run.json \
  --run-dir runs/qwen35-2b-repair-sft-pilot --check-only

posttrainlab repair-sft \
  --config configs/qwen35_2b_repair_sft_pilot.json \
  --admission datasets/mbpp_sanitized_v1/admission_manifest.json \
  --export datasets/qwen35-repair-sft/repair_sft_manifest.json \
  --source-run runs/qwen35-base-repair-train/repair_run.json \
  --run-dir runs/qwen35-2b-repair-sft-pilot

posttrainlab verify-sft-reload \
  --training-run runs/qwen35-2b-repair-sft-pilot/training_run.json \
  --report runs/qwen35-2b-repair-sft-pilot/reload_verification.json \
  --device cuda --dtype bfloat16

posttrainlab repair-code \
  --config configs/qwen35_2b_repair_sft_generation.json \
  --bundle datasets/mbpp_repair_dev/repair_manifest.json \
  --run-dir runs/qwen35-repair-sft-dev
```

`check-only` 不创建训练目录、不下载权重、不运行 optimizer。配置中的 6,144-token 上限和 16 步只是待 GPU 实测的 pilot 预算，不是显存能装下或训练有效的保证。dev bundle 的冻结命令见 [修复环境说明](code_repair.md)。

## CPU / CI 验收

2026-12-07 源码云端 CI 8/8 jobs 通过，16/16 训练集成检查通过；完整原始产物、具体数值及独立字节复核见 [Phase 3.1 归档](../evidence/phase3_1-2026-12-07/README.md)。

[check_repair_sft.py](../scripts/check_repair_sft.py) 在前一阶段完整 119 题参考修复之后执行，使用真实 byte-level tokenizer 和保存后重新加载的 tiny Qwen2。它检查全量标签、两步 LoRA 更新、42 条单轮 dev loss、Adam moments、独立重载、variant 伪装负例，以及从已验证 adapter 的两次真实生成。

```bash
python scripts/check_repair_sft.py \
  --repair-run outputs/code-repair/train_reference_run/repair_run.json \
  --export outputs/code-repair/train_reference_export/repair_sft_manifest.json \
  --admission datasets/mbpp_sanitized_v1/admission_manifest.json \
  --output-dir outputs/repair-sft-cpu
```

两次生成之间的反馈由验收脚本明确构造；这部分不运行 Docker，不宣称模型修复成功。完整参考轨迹来自实际 Docker 验收，但成功程序由参考策略提供，不能计算为模型成绩。软件验收不能替代固定预训练模型的多轮 dev/test 对照、训练种子方差或相同计算预算研究。

## 当前上游与下一步

本实现沿用 [TRL v1.19.0](https://github.com/huggingface/trl/releases/tag/v1.19.0) 与其 [SFTTrainer 文档](https://huggingface.co/docs/trl/v1.19.0/sft_trainer) 的对话 SFT 能力，通过显式准备 token/labels 保留最终回答监督边界。2026-12-07 核查时该版本仍为 latest；对应 release 发布于 2026-11-25 UTC，依赖以仓库哈希锁为准。没有为了日期更新而切换未验收的主分支。

下一步优先处理真实模型的完整多轮 rollout token 连续性、行为策略 logprob 与训练消费对齐，随后进行 base / 单轮 SFT / 多轮 SFT 的同推理预算评测。本阶段没有把纯文本重编码历史宣称为原生 tool calling 或已完成在线多轮 GRPO。
