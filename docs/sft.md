# Phase 1：可核验的 SFT 训练链

多轮修复的最终 assistant-only 训练现已复用本页的同一优化器、保存和重载实现；其额外准入、输入快照和变体绑定见 [Phase 3.1](repair_sft.md)。本页其余内容描述原单轮 `admitted_single_turn` 分支。

本阶段接通真实 TRL 优化器训练，同时区分三种证据：CPU 软件数值集成、真实模型 tokenizer 检查、真实预训练权重与 GPU 训练。前两项不能替代第三项，也不能证明任务能力提升。

## 输入与监督边界

正式入口 `posttrainlab sft` 要求成功的数据准入 manifest、干净且已提交的源码、固定模型 revision。入口校验 manifest 自身摘要和实际 train/dev 字节、条数、来源、许可与 schema；保存 test 声明的指纹，但不打开其内容。独立评测使用测试集时还必须验证该指纹。

`src/posttrainlab/sft.py` 使用同一 revision 加载 `AutoModelForCausalLM` 和 `AutoTokenizer`，`trust_remote_code=false`，模型权重要求 safetensors。实际 loader 显式关闭可选 Hub kernels，并选择内置 SDPA attention；安装可选包不会因此自动从其他 Hub revision 加载 kernel 代码。Qwen3.5 走文本模型路径。LoRA 对每个 target 检查实际模块匹配，报告完整命中名称；不存在的 target 直接失败。该列表不声称覆盖所有混合注意力层。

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
5. 在新解释器中使用训练前保存的同一个随机基座重载 adapter，核对所有可训练参数的字节、shape、dtype，并与训练结束、保存前采集的有限 logits 探针比较。另把探针故意改坏并重绑哈希，验证真正的数值比较仍会拒绝错误证据。
6. 在实际完成的 loss forward 后统计样本暴露次数和 token；本 fixture 两次更新共消费 4 个训练样本批次项、38 个输入 token、8 个有效监督 token；dev 为 9 个输入 token、2 个监督 token。
7. 对保存的模型目录生成完整文件 SHA256 清单，验证数值结果与产物身份可以关联。

根报告为 `smoke_result.json`，训练详情为 `training/sft_result.json`，独立重载结果为 `reload_verification.json`。报告标记 `software_fixture`、`model_quality_evaluated=false`、`pretrained_qwen35_validated=false`。读取 optimizer moments 与重载 adapter，并不等于已验证中断后的 optimizer 续训；当前不宣称该能力。探针范围、容差和正式入口见 [独立重载文档](reload.md)。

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

原生 `run_sft` 保存 optimizer checkpoint 和绑定模型文件清单的保存前探针，`checkpoint_reload_verified` 保持 false。正式训练结束后使用 `verify-sft-reload --training-run ... --report ...` 启动新解释器验证，由单独报告提供独立数值证据；`experiment` 已按该顺序自动编排。当前仍没有真实 Qwen 的 GPU 运行结果。

## 实际成本与模型产物

`sft_result.json` 区分 `admitted_ids` 与 `consumed_ids`：前者是通过输入检查的记录，后者仅包含实际成功完成 loss forward 的样本。`cost.forwards.train`、`cost.forwards.dev` 保存 forward 次数、样本次数、非 padding 输入 token 和移位后非 `-100` 的监督 token；`cost.example_exposures` 保存逐 ID 暴露次数。它们不把未被训练器采到的记录计作训练消费；也不冒充 FLOPs、backward 次数或不同硬件可直接比较的成本。

报告保存模型加载、训练和 dev 评估的 wall time；训练阶段包含 Trainer 自身的日志、checkpoint 等开销。CUDA 运行还记录当前设备实际峰值 allocated/reserved 与设备容量，CPU 报告的显存字段为空并标记未测量。失败运行也尽量保存已完成 forward 的部分成本，不能当作完整训练结果。

`model_artifact_sha256` 为 `model/` 下全部文件的相对路径与 SHA256，`model_artifact_identity` 是该清单的组合摘要。生成器要求成功的真实 SFT launcher 记录和这个完整清单，再加载 safetensors LoRA adapter。`training_args.bin` 只参与字节哈希，生成器不反序列化它。输出目录整体移动后仍可使用；相对路径和完整清单避免依赖训练机器的绝对路径。

## 尚未完成的能力实验

119 条历史训练任务用于打通数据与训练链，不足以建立算法结论。隔离代码评测、固定函数签名协议、完整基模/SFT 比较及同步 GRPO 训练接口已经实现；仍需用真实权重执行完整对照，并加入新鲜保留集，再推进 DPO 与多轮失败恢复。MBPP 测试本身公开，拆分 verifier 只形成训练流程隔离，不能使其成为私密测试。

本阶段没有 MBPP pass@1、模型提升、吞吐提升或 5090 D 适配结论。这些结论必须来自后续实际报告和对应 commit 的可复核运行。
