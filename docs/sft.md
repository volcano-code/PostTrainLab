# Phase 1：可核验的 SFT 训练链

本阶段接通真实 TRL 优化器训练，同时区分三种证据：CPU 软件数值集成、真实模型 tokenizer 检查、真实预训练权重与 GPU 训练。前两项不能替代第三项，也不能证明任务能力提升。

## 输入与监督边界

正式入口 `posttrainlab sft` 要求成功的数据准入 manifest、干净且已提交的源码、固定模型 revision。入口校验 manifest 自身摘要和实际 train/dev 字节、条数、来源、许可与 schema；保存 test 声明的指纹，但不打开其内容。独立评测使用测试集时还必须验证该指纹。

`src/posttrainlab/sft.py` 使用同一 revision 加载 `AutoModelForCausalLM` 和 `AutoTokenizer`，`trust_remote_code=false`。Qwen3.5 走文本模型路径。LoRA 对每个 target 检查实际模块匹配，报告完整命中名称；不存在的 target 直接失败。该列表不声称覆盖所有混合注意力层。

每条记录经过真实 chat template，`enable_thinking=false`；显式要求 `return_dict=false` 获取 token ID 列表。完整问答序列必须以 generation prompt 的 token 序列开头，只监督回答及结束 token。prompt labels 为 `-100`，padding 按位置追加 `-100`；EOS 同时作为 PAD 时，真实回答中的 EOS 不会被误屏蔽。

任意一条超长、模板前缀不一致、没有可监督 token，都会拒绝整批输入，保存计数和原因。没有静默截断、静默丢样本或将验证断言拼入输入。TRL 使用已准备的 token 与 labels，关闭再次预处理、packing 和 padding-free 模式。dev 仅用于开发 loss；test 不进入训练器。

## CPU 环境和数值集成

`requirements/train-cpu.lock` 是 **Python 3.12 / CPU** 的完整哈希锁。直接版本为 torch 2.9.1+cpu、TRL 1.19.0、Transformers 5.25.1、PEFT 0.22.0、accelerate 1.16.0、datasets 5.2.0。锁定版本中有依赖要求 Python >=3.12，不能将该文件用于基础包的 3.11 环境或 CUDA 环境。

```bash
python3.12 -m venv .venv-train
source .venv-train/bin/activate
python -m pip install --require-hashes -r requirements/train-cpu.lock
python -m pip install --no-build-isolation --no-deps -e .
python scripts/smoke_sft.py --output-dir outputs/sft-cpu-smoke
```

锁文件声明 PyPI 和 PyTorch CPU 源。若使用 uv 安装同一文件，需要 `uv pip install --index-strategy unsafe-best-match --require-hashes -r requirements/train-cpu.lock`；否则 uv 的首索引规则可能选择到 PyTorch 镜像中的旧传递依赖。wheel 哈希约束仍启用。CI 使用 pip 路径。

CPU smoke 创建随机微型 Qwen2 与 WordLevel tokenizer，使用 fixture 两条 train、一条 dev，通过实际 `SFTTrainer` 执行两次 Adam 更新，检查：

1. 训练与 dev loss 有限；优化器前的梯度有限且至少一次非零。
2. trainable 参数有限，实际字节指纹发生变化。
3. 保存 model/adapter、tokenizer、trainer state、optimizer 和 scheduler。
4. 从保存的 optimizer 文件读取已经更新的 Adam moments。
5. 使用训练前保存的同一个随机基座重载 adapter；保存后的 tokenizer token ID 相同，logits 在 `rtol=1e-5, atol=1e-6` 下相同。

根报告为 `smoke_result.json`，训练详情为 `training/sft_result.json`。报告标记 `software_fixture`、`model_quality_evaluated=false`、`pretrained_qwen35_validated=false`。读取 optimizer moments 与重载 adapter，并不等于已验证中断后的 optimizer 续训；当前不宣称该能力。

## 真实 tokenizer 验证

先按 [数据准入文档](data_mbpp.md) 下载并转换 MBPP，然后运行：

```bash
python scripts/check_sft_tokenizer.py \
  --config configs/qwen35_2b_sft_pilot.json \
  --admission datasets/mbpp_sanitized_v1/admission_manifest.json \
  --output-dir outputs/qwen35-tokenizer
```

脚本先调用 SFT 的 check-only 门禁，再下载固定 revision 的 tokenizer，使用全部准入 train/dev 进行模板、前缀、监督 token 和长度检查。它不加载权重、不产生梯度、不读取测试内容；输出 `tokenizer_result.json`。该检查能发现随机 tokenizer 无法覆盖的真实模板兼容问题，不能验证模型 forward 或显存。

## Qwen3.5-2B GPU pilot

配置 `configs/qwen35_2b_sft_pilot.json` 固定模型 revision、2,048 token、batch 1、gradient accumulation 4、16 optimizer steps、bf16、LoRA r=16。它是待实测的初始配置，不是 32GB 显存承诺。

在独立 GPU 环境安装与硬件匹配的 CUDA PyTorch wheel，再安装 `.[train]` 的直接版本；CPU 锁文件不参与该环境。先记录完整版本和驱动，再执行：

```bash
posttrainlab doctor --training --require-gpu
posttrainlab --output outputs/sft-preflight.json sft \
  --config configs/qwen35_2b_sft_pilot.json \
  --admission datasets/mbpp_sanitized_v1/admission_manifest.json \
  --run-dir runs/qwen35-2b-sft-pilot --check-only

posttrainlab sft \
  --config configs/qwen35_2b_sft_pilot.json \
  --admission datasets/mbpp_sanitized_v1/admission_manifest.json \
  --run-dir runs/qwen35-2b-sft-pilot
```

check-only 不创建 run-dir，正式训练使用新目录并拒绝覆盖。当前适配器只支持单训练进程，使用 PyTorch AdamW；CUDA 路径启用 activation checkpointing。训练输出 `sft_result.json`，正式 launcher 另外保存 `training_run.json`，绑定配置、准入、train/dev 字节、模型、环境和源码 Git SHA。训练后重新核验文件与 checkout；中途修改会使最终报告失效。失败报告和部分 checkpoint 留作定位，不能当作成功运行。

原生 `run_sft` 保存 optimizer checkpoint，但 `checkpoint_reload_verified` 保持 false；本轮数值重载证据来自 CPU smoke 的单独检查。真实 Qwen GPU 验收还需完成独立重载、峰值 allocated/reserved 显存、wall time、样本/token 成本记录和基模对照。当前没有伪造这些指标。

## 尚未完成的能力实验

119 条历史训练任务用于打通数据与训练链，不足以建立算法结论。后续完成安全隔离的代码执行评测、固定函数接口与公开示例协议、基模/SFT 对照、新鲜保留集，再推进 DPO、同步 GRPO 与多轮失败恢复。MBPP 测试本身公开，拆分 verifier 只形成训练流程隔离，不能使其成为私密测试。

本阶段没有 MBPP pass@1、模型提升、吞吐提升或 5090 D 适配结论。这些结论必须来自后续实际报告和对应 commit 的可复核运行。
