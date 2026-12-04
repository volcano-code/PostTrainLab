# 训练环境与资源预算

目标硬件来自项目需求：RTX 5090 D，标称 32GB；本轮执行环境未挂载该卡。以下是待验证的配置预算，不是显存预测或速度成绩。

2026-12-03 已完成 CPU 数值集成：在 Python 3.12 和完整哈希锁定的 CPU 环境中，通过真实 TRL/PEFT 执行随机小模型更新与 adapter 重载。`requirements/train-cpu.lock` 包含 torch 2.9.1+cpu、TRL 1.19.0、Transformers 5.25.1、PEFT 0.22.0、accelerate 1.16.0、datasets 5.2.0 及传递依赖。该锁文件只支持当前验证的 Python 3.12 CPU 路径，不用于 3.11 或 CUDA；基础契约测试仍覆盖 Python 3.11/3.12。命令与证据边界见 [SFT 文档](sft.md)。

| 路径 | 初始配置 | 验证目标 |
|---|---|---|
| CPU 云端基础检查 | Python 3.11/3.12，标准库核心 | 数据/轨迹/评测/计划正确性 |
| CPU 数值集成 | Python 3.12、随机微型 Qwen2、LoRA、2 optimizer steps | 已验证实际梯度、16 个参数张量变化、Adam 状态读取、adapter 重载 logits 一致 |
| CPU 生成集成 | 随机微型模型、3 个 fixture 任务、两次贪心生成 | 实际 `generate()`、相同 token ID、EOS/长度终止、每题预算；不代表真实模型质量 |
| Docker 代码评测 | Linux amd64、固定 Python 3.12 镜像；每题 1 CPU、256 MiB、5 秒、32 PID | 隔离限制与失败路径、257 个完整测试任务的参考实现兼容性 |
| 2B SFT pilot | LoRA，batch 1，短上下文；混合模型先核验加载路径和 target modules | 有限 loss/梯度、真实参数更新、重载一致 |
| 2B 同步 GRPO | 新执行配置 group 8、每轮 batch 2 × accumulation 4、prompt 上限 2048、新 token 512、16 步；单轮代码任务 | policy logprob 对齐、有限梯度、峰值显存、零方差组与截断统计；实际显存尚待测量 |
| 4B 迁移 | 在 2B 验收后单独测量 | 算法可迁移性和实际成本 |
| 异步 GRPO | 远程至少分开的训练与生成 GPU | staleness、权重同步、吞吐与样本效率 |

GPU pilot 只证明配置可运行；训练步数和数据量需根据真实成本确定。现有 SFT 报告已经统计成功 forward 的实际样本暴露、输入/监督 token、阶段 wall time 与 CUDA 峰值；生成报告统计实际 token、逐题耗时和可用的 CUDA 峰值。评测另记验证器 wall time。后续多轮 rollout 再补齐工具次数及各环节成本。CPU 报告不填造 GPU 指标；更长上下文、更多 group 或并发模型会改变显存，不能由参数量单独推导。

## 上游约束

[TRL v1.19.0 pyproject](https://github.com/huggingface/trl/blob/v1.19.0/pyproject.toml) 声明 Python >=3.11、torch >=2.6.0、transformers >=4.56.2、accelerate >=1.12.0、datasets >=4.7.0、PEFT extra >=0.18.0。这些是上游下限，不保证支持本项目所选混合模型；尤其 Qwen3.5 需要具备相应模型实现的新 Transformers。

vLLM extra 是 >=0.23.0,<0.35.0。不要在已有科研环境内直接升级所有包。新建独立环境，选择目标 CUDA/PyTorch 组合，解析依赖、完成 API/模型/梯度测试，再保存完整 freeze 和 wheel 来源。

[TRL AsyncGRPO 文档](https://huggingface.co/docs/trl/v1.18.0/async_grpo_trainer)要求分开的生成和训练 GPU，没有单卡 colocate 路径。我们没有把这个配置用于单卡默认，也没有引用其 2×B200 示例来估算 5090 D 性能。

## 下一阶段的真实执行顺序

1. 新建独立 Python 3.12 Linux x86_64 环境，用 `requirements/train-cu128.lock` 安装 69 个固定版本及哈希；依赖解析通过，CUDA 安装和运行尚未实测。
2. 设置 `USE_HUB_KERNELS=NO`，执行 `posttrainlab gpu-doctor` 检查版本、native backend、BF16、设备和空闲显存；不加载模型或推算显存。
3. 执行 `scripts/check_gpu_runtime.py`：实际 CUDA loss 前反向、一轮 Qwen SFT 优化器更新、独立重载与缓存生成。保留原 microbatch/accumulation/LoRA。
4. 核验实际 24 层文本 backbone、6 个全注意力层 / 24 个 LoRA 模块、参数变化与显存；当前 LoRA 不覆盖 DeltaNet 投影。
5. 使用 `experiment` 完成 base/SFT/SFT→DPO/SFT→GRPO 完整 dev 比较。Canary adapter 不作为实验初始化；DPO/GRPO 显存仍需对应阶段实测。见 [experiments.md](experiments.md)。
6. 实际测量决定长训规模；多卡异步是独立实验。

操作和证据边界见 [Phase 2.3](gpu_readiness.md)。2026-12-04 检查时仓库尚无自托管 Runner，手动 workflow 的存在不代表可用 GPU。
