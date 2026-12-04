# Phase 2.3：Qwen3.5 架构验证与 CUDA 前置检查

2026-12-04 / v0.7.0。本阶段补齐真实 Qwen3.5-2B GPU 实验前的具体缺口。**没有执行预训练 2B 权重的 GPU 实验，也没有模型质量提升结论。**

同日通过已登录 GitHub 的仓库 Actions → Runners → Self-hosted runners 页面核验：该仓库没有自托管 Runner；手动 GPU workflow 当时为 0 次运行。因此 `self-hosted, linux, x64, posttrainlab-gpu` 标签尚无执行机器。工作流不会租用 GPU、注册机器或修改主机驱动。当前研发环境也是 CPU，且没有 Docker；实际隔离代码执行由 GitHub-hosted CPU CI 完成。

本阶段云端 7 个 job 全通过，193 个原始 JSON/JSONL、7 个 ZIP 摘要及独立复核见 [证据归档](../evidence/phase2_3-2026-12-04/README.md)。

## 真实 Qwen3.5 混合架构检查

`scripts/smoke_qwen35.py` 使用 Transformers 5.25.1 内置 `Qwen3_5ForCausalLM`，随机初始化 8 层、hidden size 32 模型，保留 `linear, linear, linear, full` 两组结构、tied embeddings、SDPA 和生产配置相同的 q/k/v/o LoRA 目标。

8 层设计验证一个具体风险：LoRA 只加在全注意力层。4 层模型的第一个适配器位于最后一层，无法充分检查两组全注意力之间的 DeltaNet 反传。8 层中第 3 层的适配器必须经过第 4、5、6 层 DeltaNet。探针观察实际模块前向、张量反向和 checkpoint callable，要求非零有限梯度以及 `use_reentrant=False`，不替换 loss、模型、奖励或优化器。

完整路径：真实 SFT 两次更新 → 保存前探针/独立解释器重载 → 67 token 缓存检查 → 固定 SFT 采样 8 个候选/真实 Docker 判分 → DPO 两次更新 → 独立重载及错误 probe 拒绝。缓存检查比较完整 67 token 与 prefill 66 + decode 1，跨过 64-token DeltaNet chunk；另实际生成三个 token，检查两种 cache layer。

固定 seed 17，不搜索种子。只有偏好采样限定两个普通的完整程序 token；DPO 使用完整 fixture 词表。数据、词表和权重均为软件构造，不能将其分数解释为自然语言或代码能力。

```bash
python scripts/smoke_qwen35.py --output-dir outputs/qwen35-cpu
```

无 Docker 环境可加 `--sft-only`，报告明确 `scope=sft_only`、`dpo_executed=false`，不代表完整路径成功。

## CUDA 哈希锁与安装

`requirements/train-cu128.in`、`.lock`、`.metadata.json` 面向 **Python 3.12、Linux x86_64、glibc ≥2.28、Torch 2.9.1+cu128**。69 个包固定版本并保留安装哈希；52 个共享非 Torch 版本与 CPU 锁一致，新增 NVIDIA 运行库和 Triton 3.5.1。

实际依赖解析与 hash-required dry-run 已通过，本阶段没有安装完整 CUDA wheels 或执行 CUDA。索引公布的哈希不等于本地下载字节已核验；安装时 `--require-hashes` 才检查下载内容。`gpu-doctor` 检查安装版本，不对安装文件做完整字节证明。Torch 版本用于保持现有实验依赖可比性，不声称是最新 PyTorch。

在已有 GPU、适配驱动、Python 3.12、Docker 和足够磁盘的独立机器上执行：

```bash
python3.12 -m venv .venv-cu128
.venv-cu128/bin/python -m pip install --require-hashes --only-binary=:all: -r requirements/train-cu128.lock
.venv-cu128/bin/python -m pip install --no-build-isolation --no-deps -e .
.venv-cu128/bin/python -m pip check
export USE_HUB_KERNELS=NO
.venv-cu128/bin/posttrainlab --output outputs/gpu-doctor.json gpu-doctor
```

不覆盖现有 CPU 或科研环境。官方来源：[PyTorch 2.9.1 CUDA 安装入口](https://pytorch.org/get-started/previous-versions/#v291)、[CUDA 12.8 Update 1 release notes](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html)。metadata 记录 driver 570.124.06 为该 Toolkit 对应的保守部署基线，不是所有 CUDA 12.x 场景的理论最低值。目标 GPU 支持和实际 kernel 执行仍需现场验证。

## 约束实际 kernel 后端

`USE_HUB_KERNELS=NO` / `use_kernels=False` 禁用 Hub kernels；Transformers 5.25.1 fallback 装饰器仍可能调用已安装的 `fla` / `causal_conv1d`。CPU 常走 Torch fallback，不能据此推断 CUDA 执行同一代码。本阶段基线排除这些原生包，使用 Torch DeltaNet fallback。`gpu-doctor` 检查锁定版本、平台、CUDA build、原生 BF16、设备和空闲显存，并拒绝意外 native backend；不估算模型能否装入显存。

TRL 1.19.0 的 chunked log-probability 在 CUDA 上另有 Triton 路径。新增诊断使用固定输入、跨词表 chunk 和非整除尾块，实际比较 log-probability、hidden gradient、weight gradient 与 dense FP32 参考。CUDA canary 必须报告 CUDA/BF16 且选择 Triton。CPU CI 的 `scripts/check_gpu_gate.py` 只确认 CPU 环境被拒绝、锁与 metadata 哈希一致、CPU 诊断本身数值正确；明确 `cuda_executed=false`。

## 完整模型的单步执行检查

固定模型为 [Qwen/Qwen3.5-2B 指定 revision](https://huggingface.co/Qwen/Qwen3.5-2B/blob/15852e8c16360a2fea060d615a32b45270f8a8fc/config.json)。文本 backbone 24 层中有 18 个线性、6 个全注意力层。当前 LoRA 仅命中后者的 q/k/v/o，共 **24 个模块**；DeltaNet 投影不做 LoRA。扩大 target modules 需要独立消融。

数据准入完成后，从干净的已提交 checkout 执行：

```bash
.venv-cu128/bin/python scripts/check_gpu_runtime.py \
  --admission datasets/mbpp_sanitized_v1/admission_manifest.json \
  --output-dir runs/gpu-canary
```

顺序为环境检查 → CUDA loss kernel → 真实 Qwen SFT 一次优化器更新 → 新解释器数值重载 → 保存策略的 cached forward/generate。除 `max_steps=1` 外，保留原 SFT 的模型、训练数据、microbatch、gradient accumulation、最大长度、LoRA 和种子；仍检查全部 train/dev 准入与 token 长度，不读取 test 内容。各阶段使用独立进程，超时或取消时清理进程组。

产物记录版本/设备/空闲显存、实际 token/wall time/CUDA 峰值、LoRA 命中、重载误差、缓存比较、生成 token 和日志。BF16 缓存容差预声明为 `atol=.02, rtol=.02`，必须由 GPU 报告验证，本阶段未认证该误差。

`gpu_canary_verified=true` 仅代表以上有界检查成功；不验证 DPO/GRPO 生产 batch、rollout group、长序列显存或四策略质量。Canary adapter 独立保存，完整实验不会读取它；研究 SFT 仍从固定起点重新训练。

## 云端入口

手动 GPU workflow 默认 `canary_only=true`，在新临时虚拟环境安装 hash lock，不改驱动。设为 false 后，也必须先通过 canary，才执行原有完整四策略实验；`run_dpo`、`run_grpo` 保留分支选择。Runner 接入前不启动空等工作流。

完整实验仍需 42 条 dev 的各策略预测、Docker 评分、六组配对比较、偏好覆盖率、实际 token/耗时/显存与 bad cases。单种子及未校正的六组统计不支持整体显著性优势。此阶段不把接口、缩小模型或依赖解析当作这些结果。
