# 冻结任务上的基模与 SFT 生成

`posttrainlab generate-code` 为冻结的 public tasks 各生成一个候选。它使用真实 Transformers 因果语言模型，可选加载经过校验的 SFT LoRA adapter。生成完成只证明实际推理与记录完成；代码是否正确由后续独立容器评测判断。

生产加载保留各参数已加载的 dtype：基座按配置加载，PEFT 保留的 float32 LoRA 不会被整模型 `to(bfloat16)` 再次舍入。CUDA bf16 推理采用与训练数值探针相同的 autocast 策略；执行身份同时记录该策略与参数 dtype 处理方式。它保证代码路径意图一致，实际 GPU 数值仍由运行后的独立证据确认。

## 输入与配置

先使用 `prepare-code-eval` 生成评测 bundle。生成入口只读取 `bundle_manifest.json` 与其中固定的 `public_tasks.jsonl`，不会打开 verifier 文件或参考答案。每条 public task 的字段限定为任务 ID、任务族、split、公开 prompt 和内容 SHA256。脚本校验 bundle 自身哈希、公开文件字节哈希、完整任务顺序及条数。不能通过删除失败任务提高分母中的成功比例。

配置例子见 `configs/qwen35_2b_generation.json`，核心字段为：

```json
{
  "schema_version": 1,
  "model": {
    "id": "Qwen/Qwen3.5-2B",
    "revision": "15852e8c16360a2fea060d615a32b45270f8a8fc",
    "trust_remote_code": false
  },
  "generation": {
    "do_sample": false,
    "max_new_tokens": 512,
    "max_prompt_tokens": 2048,
    "enable_thinking": false,
    "seed": 20261203
  },
  "runtime": {"device": "cuda", "dtype": "bfloat16"}
}
```

`generation` 必须与冻结 bundle 中的 generation 配置完全相同。主路径单请求、单候选、greedy、单 beam，无自动重试、修复、best-of-k 或静默截断。真实 chat template 明确使用 `enable_thinking=false`、`return_dict=false`，模板内容哈希也进入报告。实际 prompt 长度超过预算，或 prompt 加生成预算超过模型 context 上限，整个运行失败。

停止 token 使用模型声明的文档结束标记与 tokenizer 声明的对话轮次结束标记的并集。固定 Qwen3.5 revision 的两者不同，不能只取模型的单个 EOS 而忽略 assistant turn end。报告保存合并后的生成默认配置与哈希；逐题总长度随后由 prompt 长度和固定新增 token 预算确定。EOS 是否出现、是否触达 token 上限分别记录，避免把两个事实混为同一种终止原因。

## 基模与 SFT adapter

模型与 tokenizer 从同一个不可变 Hub revision 加载，`trust_remote_code=false`，使用 `AutoModelForCausalLM` 的文本加载路径。基模配置不提供 `sft_run`；SFT 配置另外加入 `sft_run`，指向成功运行的 `training_run.json`，相对路径以配置文件所在目录为基准。

加载明确使用 `use_kernels=false`、`USE_HUB_KERNELS=NO` 与内置 `attn_implementation=sdpa`，防止 Transformers 根据可选安装包自动下载和切换 Hub kernels。运行报告记录这两个执行选择；它们也进入配对比较的 execution 配置哈希。

adapter 必须来自真实数据 SFT，且基模 ID/revision 与当前配置一致。生成器逐文件验证 SFT 报告中的 `model_artifact_sha256`，拒绝缺失、修改、额外文件和 symlink，要求 safetensors LoRA 权重。它从该报告旁的 `model/` 加载，不跟随报告中历史机器的绝对路径。模型目录整体移动后仍可通过文件指纹验证。保存的聊天模板哈希必须匹配当前固定 tokenizer。

正式入口要求干净且已提交的 PostTrainLab checkout。配置、bundle、公开任务、SFT 报告和 adapter 文件在运行结束时重新检查；输入或代码中途改变会使结果标为 `invalidated`。

## 输出、身份和成本

每次使用新的运行目录。成功输出 `predictions.jsonl` 与 `generation_manifest.json`；失败期间的文件使用 `predictions.partial.jsonl`，不能作为完整评测输入。

每条候选记录包括实际生成文本、完整 completion token IDs、包含 EOS 的 token 数、prompt token 数和指纹、终止原因、一次尝试编号、生成时间，以及 task/bundle/protocol/policy/generation 配置哈希。输出为空字符串但产生 EOS 是有效的一次模型尝试，后续会按无代码处理，不能重新采样。

policy 身份绑定 base model、tokenizer revision、template 和可选 adapter 指纹。运行另存 dtype、device、backend 与库版本的 execution 配置哈希，配对比较要求一致。CUDA 报告记录从加载前开始的 process peak allocated/reserved 显存；CPU 对应字段为 null，不伪造显存。逐题时间包含一次请求的 prefill、decoding、输入 tensor 创建及同步，不包含 tokenizer 和模型加载，后两项通过总时长与加载时长另行说明。它不是并发服务吞吐基准。

固定种子和 greedy 设置用于复现。同一硬件软件环境的数值行为由实测确认；不同硬件、精度或算子实现之间不承诺逐比特相同输出。真实任务通过率、统计显著性及模型提升由独立评测和配对对照决定。

## CPU 软件集成

先进行不加载模型权重的真实配置检查：

```bash
python scripts/check_generation_metadata.py \
  --config configs/qwen35_2b_generation.json \
  --output outputs/generation-metadata.json
```

这个检查只下载固定 revision 的 `config.json`、`tokenizer_config.json` 和存在时的 `generation_config.json`，复用正式生成器的默认值合并与停止规则验证。仅在 Hub 明确返回文件不存在时，才从文本模型配置派生 generation 配置；网络或权限错误不能冒充缺失。报告是 `software_metadata` 证据，记录文件哈希、EOS/PAD IDs 与实际合并配置，不加载权重、不执行 forward、不验证 GPU 或模型质量。输出文件必须是新路径。

实际推理的软件集成：

```bash
python scripts/smoke_generation.py --output-dir outputs/generation-cpu-smoke
```

脚本创建微型随机 Qwen2 与 WordLevel tokenizer，对三个公开 fixture 任务实际推理两次，比较 token IDs，检查固定预算、完整任务集合、manifest 与评测消费者契约。它故意不创建 verifier 文件，验证生成阶段只需要公开内容。

模型/tokenizer 注入仅允许明确的 `software_fixture`，不能转成 `model_generation`。随机模型还记录实际权重字节指纹，避免不同初始化共用一个虚构 policy 身份。该集成不执行生成代码，不证明预训练 Qwen3.5、CUDA 或模型质量。真实 GPU 调用与云端检查见根 README 和阶段路线。
