# Phase 1 云端验证归档

这是 [GitHub Actions run 47069943689](https://github.com/volcano-code/PostTrainLab/actions/runs/47069943689) 的原始 JSON 报告归档。被验证源码 commit 为 **`8abd883008b95ce7c62578ce04b7d0fdbc0a695d`**。本归档随后提交，报告内的源码 SHA 保持原值，不冒充归档提交本身的执行记录。

三个 job 均成功：Python 3.11/3.12 各 116 项契约测试，以及 Python 3.12 的完整 CPU 环境、公开数据准入、实际 SFT 更新与重载、真实 Qwen tokenizer 检查。下载的 ZIP 字节先与 GitHub API 返回的 SHA256 比较，再原样保存其中的 JSON；[`summary.json`](summary.json) 记录 artifact ID、ZIP 哈希和每份报告的字节哈希。

| 报告 | 可核验内容 |
|---|---|
| `contracts-python-3.11.json` / `contracts-python-3.12.json` | 116 项测试、执行源码、干净工作区 |
| `admission_manifest.json` / `source-fetch.json` | 固定上游、原始字节、119/42/257 划分、隔离谱系 |
| `training-doctor.json` / `sft-preflight.json` | 安装版本、真实 API 导入、数据与配置身份、测试集未读取 |
| `sft_result.json` / `smoke_result.json` | 2 次实际更新、16 个 LoRA 张量变化、Adam 状态读取、同一基座重载 logits 最大差值 0.0 |
| `tokenizer_result.json` | 固定 Qwen3.5 tokenizer；119 train/42 dev 均通过；模板哈希、监督 token 计数 |

CPU smoke 明确属于 `software_fixture`；真实 Qwen tokenizer 检查不加载模型权重。这里没有预训练 Qwen3.5-2B 的梯度更新、CUDA 适配、optimizer 续训或代码能力提升证据。报告内路径是当时 GitHub runner 的路径，用于追踪来源，不是供用户直接访问的本地文件路径。

保留原始报告是为了让构建附件过期后仍可核对。本目录不包含训练任务原文、模型权重或 optimizer 二进制文件；重新验证请运行仓库中的对应脚本与工作流。
