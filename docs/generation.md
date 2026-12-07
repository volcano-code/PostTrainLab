# 冻结任务上的基模、SFT、DPO 与 GRPO 生成

Phase 3.1 的 `repair_final_assistant` SFT adapter 也通过此入口加载，并强制要求 `sft_reload` 的独立数值与完整 token/labels 重建证据。多轮执行可使用同一保存策略调用 `repair-code`，详见 [多轮修复 SFT](repair_sft.md)。

`posttrainlab generate-code` 为冻结的 public tasks 各生成一个候选。它使用真实 Transformers 因果语言模型，可选加载经过校验的 SFT、DPO 或 GRPO LoRA adapter。DPO、GRPO 必须附带最终训练模型在独立 Python 进程中的重载数值证据。生成完成只证明实际推理与记录完成；代码是否正确由后续独立容器评测判断。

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

## 基模、SFT、DPO 与 GRPO adapter

模型与 tokenizer 从同一个不可变 Hub revision 加载，`trust_remote_code=false`，使用 `AutoModelForCausalLM` 的文本加载路径。基模配置不提供 adapter 选择字段；训练后配置选择以下其中一组，相对路径都以配置文件所在目录为基准。

| 策略 | 配置字段 | 必须具备的证据 |
| --- | --- | --- |
| SFT | `sft_run`；可加 `sft_reload` | 已完成真实 SFT optimizer 更新、完整 adapter 文件指纹；提供重载路径后必须通过独立验证 |
| GRPO | `grpo_run` 和 `grpo_reload` | 已完成真实 GRPO optimizer 更新、完整 adapter 文件指纹、原始训练探针的独立重载验证 |
| DPO | `dpo_run` 和 `dpo_reload` | 已完成真实 DPO optimizer 更新、完整 adapter 文件指纹、实际 consumed preference 探针的独立重载验证、初始 SFT 和冻结 reference 来源 |

`*_run` 指向该训练输出的 `training_run.json`，`*_reload` 指向相应 `verify-*-reload` 输出。DPO、GRPO 各自两个字段缺一不可；三种策略选择互斥，也不能跨训练方法替换重载报告。旧 SFT 配置仍然兼容；统一 `experiment` 流程为每种训练策略都传入独立重载路径。带重载证据时，生成的 device/dtype 必须与通过验证的运行精度一致。

加载明确使用 `use_kernels=false`、`USE_HUB_KERNELS=NO` 与内置 `attn_implementation=sdpa`，防止 Transformers 根据可选安装包自动下载和切换 Hub kernels。运行报告记录这两个执行选择；它们也进入配对比较的 execution 配置哈希。

adapter 必须来自对应的真实数据训练，且基模 ID/revision 与当前配置一致。生成器逐文件验证训练报告中的 `model_artifact_sha256`，拒绝缺失、修改、额外文件、symlink 和非普通文件，要求 safetensors LoRA 权重。它从该报告旁的 `model/` 加载，不跟随报告中历史机器的绝对路径。模型目录整体移动后仍可通过文件指纹验证。保存的聊天模板哈希必须匹配当前固定 tokenizer。

独立重载证据还绑定训练报告、模型目录、训练结束且导出前捕获的探针、参数字节、运行精度、原始进程和验证进程。GRPO 探针与实际参与 loss 的 rollout 对应。加载器通过该证据后才加载权重；只有相同 checkpoint 的成功数值验证可以授权相应 GRPO 生成。报告保留 GRPO 初始 SFT adapter 身份，便于追溯 `base → SFT → SFT+GRPO` 的训练来源。

正式入口要求干净且已提交的 PostTrainLab checkout。配置、bundle、公开任务、训练与重载报告、adapter 和 probe 文件在运行结束时重新检查；同时重新枚举完整模型和探针目录，检测运行期间新添的文件。输入或代码中途改变会使结果标为 `invalidated`，不发布完整 `predictions.jsonl`。

DPO 另外绑定实际参与 loss 的 `consumed_pairs.jsonl`、`loss_forwards.jsonl` 与精确曝光次数，核对探针的 chosen 序列及有界 prefix 指纹。报告保留初始 SFT adapter 和冻结 reference 身份；reference 必须是同一初始 SFT 的 TRL cloned adapter，训练前后冻结参数与诊断 logits 保持一致。DPO 与 GRPO 都从已验证 SFT 分支，生成器不会把训练链改成 SFT→DPO→GRPO。

## 输出、身份和成本

每次使用新的运行目录。成功输出 `predictions.jsonl` 与 `generation_manifest.json`；失败期间的文件使用 `predictions.partial.jsonl`，不能作为完整评测输入。

每条候选记录包括实际生成文本、完整 completion token IDs、包含 EOS 的 token 数、prompt token 数和指纹、终止原因、一次尝试编号、生成时间，以及 task/bundle/protocol/policy/generation 配置哈希。输出为空字符串但产生 EOS 是有效的一次模型尝试，后续会按无代码处理，不能重新采样。

policy 身份绑定 base model、tokenizer revision、template、训练阶段和可选 adapter 指纹；DPO、GRPO 另保留初始 SFT adapter 指纹。运行另存 dtype、device、backend 与库版本的 execution 配置哈希，配对比较要求一致。CUDA 报告记录从加载前开始的 process peak allocated/reserved 显存；CPU 对应字段为 null，不伪造显存。逐题时间包含一次请求的 prefill、decoding、输入 tensor 创建及同步，不包含 tokenizer 和模型加载，后两项通过总时长与加载时长另行说明。它不是并发服务吞吐基准。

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

### 已训练 GRPO checkpoint 的消费链

在真实 Docker 可用的 Linux 环境先完成 `smoke_grpo.py`，随后运行：

```bash
python scripts/smoke_grpo_generation.py \
  --grpo-smoke-dir outputs/grpo-cpu-smoke \
  --output-dir outputs/grpo-generation-cpu-smoke
```

这条集成分别从磁盘加载同一微型随机 Qwen2 基座和已独立重载验证的 GRPO adapter，在预先固定的三个 synthetic dev 任务上真实生成，再交由真实 Docker backend 评测并调用正式的配对比较器。两个策略使用相同公开任务、greedy 预算、完整词表、精度和隔离协议。生成阶段不使用训练 fixture 的两 token 采样限制，不注入候选或奖励，成功条件也不要求通过率提升。

独立的 `generate_fixture_artifact_candidates` 软件验收入口要求显式 `software_fixture`、CPU float32 和本地模型文件；它无法输出生产模型证据，也不接受生产 adapter 选择字段。GRPO 分支先校验原始 fixture 训练记录、完整 base/adapter/probe 目录和独立重载证据，再走共享的真实加载、推理及产物检查流程。负例使用已被数值检查拒绝的报告，必须在创建推理目录前被消费者拒绝。

软件集成保存 `base_generation/`、`grpo_generation/` 的实际 token IDs，两个 `*_evaluation/` 目录的隔离执行结果，以及 `comparison.json` 和总报告。比较始终声明 `model_quality_comparison=false`。这验证 checkpoint 能被下游正确消费与公平配对，不代表真实预训练 Qwen 或完整 MBPP 保留集的效果；后者必须由统一 GPU 实验实际执行后产生证据。

### 实际 SFT→DPO checkpoint 的消费链

在真实 Docker 可用的环境完成 `scripts/smoke_dpo.py` 后运行：

```bash
python scripts/smoke_dpo_generation.py \
  --dpo-smoke-dir outputs/dpo-cpu-smoke \
  --output-dir outputs/dpo-generation-cpu-smoke
```

此集成从磁盘分别加载共同微型随机基座、真实更新并重载验证的 SFT、以及从该 SFT 得到的 DPO adapter。三个策略使用同一预声明 dev bundle、完整词表、单候选 greedy 预算与 CPU float32；所有实际候选通过正式 Docker 评测器，再分别严格比较 base/SFT 与 SFT/DPO。无候选、奖励或 sandbox 注入，不以通过率提高作为软件验收条件。

`generate_fixture_artifact_candidates` 现在支持互斥的 `sft_result_path`、`dpo_result_path`、`grpo_result_path`，且训练产物必须同时传入 `reload_report_path`。仍然要求 `software_fixture`，每次运行前后验证完整 base/adapter/probe 库存与重载、lineage 和 ledger 身份。输出保留三组实际生成及评测产物、两份比较报告和上游文件指纹；比较报告明确 `model_quality_comparison=false`。这条微型合成任务链检验软件接口、实际优化器与隔离执行，不能用于声称预训练模型、真实题库或 GPU 的训练效果。
