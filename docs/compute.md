# 训练环境与资源预算

目标硬件来自项目需求：RTX 5090 D，标称 32GB；本轮执行环境未挂载该卡。以下是待验证的配置预算，不是显存预测或速度成绩。

| 路径 | 初始配置 | 验证目标 |
|---|---|---|
| CPU 云端 | Python 3.11/3.12，标准库核心 | 数据/轨迹/评测/计划正确性 |
| 2B SFT pilot | LoRA，batch 1，短上下文；混合模型先核验加载路径和 target modules | 有限 loss/梯度、真实参数更新、重载一致 |
| 2B 同步 GRPO | group 2、总上下文 2048、新 token 512、最多 4 次工具调用作为初始测量预算 | policy logprob 对齐、有限梯度、峰值显存、完成率 |
| 4B 迁移 | 在 2B 验收后单独测量 | 算法可迁移性和实际成本 |
| 异步 GRPO | 远程至少分开的训练与生成 GPU | staleness、权重同步、吞吐与样本效率 |

GPU pilot 只证明配置可运行；训练步数和数据量需根据真实成本确定。GPU 小时、峰值 allocated/reserved、rollout token、工具次数、验证器时间和实际 wall time 均进入运行报告。更长上下文、更多 group 或并发模型会改变显存，不能由参数量单独推导。

## 上游约束

[TRL v1.19.0 pyproject](https://github.com/huggingface/trl/blob/v1.19.0/pyproject.toml) 声明 Python >=3.11、torch >=2.6.0、transformers >=4.56.2、accelerate >=1.12.0、datasets >=4.7.0、PEFT extra >=0.18.0。这些是上游下限，不保证支持本项目所选混合模型；尤其 Qwen3.5 需要具备相应模型实现的新 Transformers。

vLLM extra 是 >=0.23.0,<0.35.0。不要在已有科研环境内直接升级所有包。新建独立环境，选择目标 CUDA/PyTorch 组合，解析依赖、完成 API/模型/梯度测试，再保存完整 freeze 和 wheel 来源。

[TRL AsyncGRPO 文档](https://huggingface.co/docs/trl/v1.18.0/async_grpo_trainer)要求分开的生成和训练 GPU，没有单卡 colocate 路径。我们没有把这个配置用于单卡默认，也没有引用其 2×B200 示例来估算 5090 D 性能。

## 下一阶段的真实执行顺序

1. 在新 GPU 环境解析 `pip install -e '.[train]'`，根据新模型需求锁定 Transformers 等完整版本；先记录依赖，不启动长训。
2. `posttrainlab doctor --training --require-gpu` 验证导入与设备；它不构成训练验收。
3. 冻结模型卡和模型 revision，核验视觉塔冻结、混合层 LoRA 注入与对话模板。不要把旧 `q_proj/v_proj` 列表当通用配置。
4. 对真实准入数据执行 forward → backward → optimizer step → checkpoint → reload；记录 trainable 参数变化与显存。
5. 建立原始模型独立评测后，执行短 SFT 与同步 GRPO pilot；对 rollout 缺失概率、mask 错误、非有限值 fail closed。
6. 真实测量决定长训规模。多卡异步为另一个独立实验，不等待它才能完成单卡研究。

