# Phase 2.3 / v0.7.0：Qwen3.5 混合架构与 CUDA 执行准备

本阶段源代码 commit：[`1c84d040e06003a903e8a6244b59d6ee06420b64`](https://github.com/volcano-code/PostTrainLab/commit/1c84d040e06003a903e8a6244b59d6ee06420b64)。

实际云端验证：[GitHub Actions run 47329201335](https://github.com/volcano-code/PostTrainLab/actions/runs/47329201335)，**7/7 jobs 成功**。本目录保留该源代码版本的原始产物；后续归档提交不冒充本次训练来源。

## 为什么增加这一阶段

已有随机 Qwen2 软件集成不能覆盖 Qwen3.5 的 DeltaNet、混合 cache、tied embeddings 和激活检查点反传。本轮用真实 `Qwen3_5ForCausalLM` 实现构造 8 层随机模型，并接到现有 SFT→真实 Docker 偏好→DPO→独立重载路径。8 层保留两组 3:1 混合注意力，使第一组全注意力的 LoRA 梯度必须穿过中间 DeltaNet。

同时新增 69 包 CUDA hash lock、严格 `gpu-doctor` 和完整预训练 Qwen 单步 canary 入口。2026-12-04 的已登录 GitHub 页面明确显示本仓库无自托管 Runner，所以没有启动等待执行的 GPU 工作流；未购买算力或执行真实 2B GPU 训练。

## 本次实际结果

| 检查 | 结果 |
|---|---|
| Python 3.11 / 3.12 契约测试 | 各 387 项通过 |
| 原有隔离 / 完整参考程序回归 | 26 项隔离检查；119 条 train / 391 条断言；257 条 test 参考程序通过 |
| Qwen3.5 架构 | 8 层：6 个线性、2 个全注意力层；8 个 LoRA 模块 |
| SFT | 2 次实际 optimizer update；非重入 checkpoint |
| DeltaNet 反传 | SFT/DPO 全部 6 个 DeltaNet 层各记录 2 次非零反传；54 个 DeltaNet 参数张量冻结 |
| 偏好采样 | 固定已验证 SFT，seed 17；实际生成 8 次，Docker 6 正 / 2 负，1 pair |
| DPO | 2 次实际 optimizer update；2,048 个可训练参数，16 个策略张量变化 |
| 冻结基座和参考策略 | 124 个参数张量不变，初始 SFT policy/reference 一致 |
| DPO loss | `0.6931471824645996 → 0.6848680973052979` |
| 独立重算 DPO loss | 最大绝对误差 `2.638171325841654e-08` |
| SFT / DPO 新解释器重载 | 16 个适配器张量匹配，最大 logits 误差均为 `0.0` |
| 重绑定哈希的错误 probe | 参数仍匹配，logits 误差 `1.0` 被拒绝 |
| Hybrid cache | 67 token 完整前向 vs prefill 66 + decode 1；最大误差 `1.4901161193847656e-08` |
| 实际缓存生成 | 3 token；同时存在 `LinearAttentionLayer`、`DynamicLayer` |
| CUDA 环境锁 | 69 包；52 个共享非 Torch 版本不变；解析/dry-run 通过，未安装或执行 CUDA |
| CPU 误用为 CUDA | 正确拒绝 |

两个 DPO loss forward 共消费 2 次 pair：policy 16 input / 4 completion tokens，reference 16 / 4。参考策略诊断 forward 另行记录，不混入优化器训练 token 成本。

CPU standalone chunked-loss 诊断的 log-probability、hidden gradient、weight gradient 最大误差分别为 `4.76837158203125e-07`、`2.9802322387695312e-08`、`1.862645149230957e-09`。其 `triton_selected=false`，不构成 CUDA/Triton 验证。

## 原始证据与独立复核

- `raw/`：**193 个原始 JSON/JSONL，1,599,198 字节**，下载后未修改。
- `github_metadata.json`：本次源 commit、完整 run、7 jobs、7 artifacts 的 GitHub 元数据。
- `zip_member_index.json`：原 ZIP 摘要、原成员名、归档路径、大小和 SHA256。
- `summary.json`：从原始报告导出的汇总。
- `resource_check.json`：已登录页面中 Runner / GPU workflow 状态的人工观察记录，区别于 CI 原始报告。
- `independent_audit.json`：10 项独立复核全通过，包括 ZIP 摘要、JSON 成员全覆盖、逐字节相等、偏好/参考 lineage、DPO loss 重算、架构/cache 报告一致性和数值负例。

新 Qwen artifact 中另有 **41 个非 JSON 文件、597,403 字节**，包括权重、optimizer、模板和 Markdown。本 Git 归档没有复制这些文件；独立审计逐项列出省略项。原 ZIP 的整体 SHA256 覆盖全部原始字节。不能仅凭 `raw/` 重放缺少权重的数值 worker。

原 ZIP 下载到 `outputs/phase23-artifact-zips/` 后，可复核本次归档：

```bash
python scripts/audit_phase23_artifacts.py \
  --output outputs/phase23-independent-recheck.json
```

审计器只读取原始字节和数值报告，从 log-probabilities 重算 DPO loss/暴露/token 成本；它**不会重跑模型、梯度、重载 worker 或 Docker**。完整软件链路重现需按 CPU lock 安装并执行：

```bash
python scripts/check_gpu_gate.py --output-dir outputs/gpu-gate-reproduction
python scripts/smoke_qwen35.py --output-dir outputs/qwen35-reproduction
```

## 可以与不可以得出的结论

已经实测：Qwen3.5 缩小混合架构可经过现有 SFT、DPO、真实奖励隔离、激活检查点和独立产物重载；缓存路径及冻结参考语义具有直接软件证据。固定 2B 配置的 LoRA 设计被明确为 6 个全注意力层的 24 个模块，而非全部 24 层。

尚未实测：预训练 Qwen3.5-2B GPU forward/backward、BF16/Triton、完整模型 canary、32GB 显存适配、DPO/GRPO 完整生产预算、42 条 dev 四策略能力比较、多种子统计或 optimizer resume。loss 下降仅是此随机 fixture 的数值结果，不是简历可用的模型能力提升。

GPU 工作流默认 `canary_only=true`；接入受控 Runner 后，环境锁、实际 CUDA kernel、一轮真实 SFT、独立重载和缓存生成通过，才能继续完整实验。操作见 [GPU 研发说明](../../docs/gpu_readiness.md)。
