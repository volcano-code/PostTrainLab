# Phase 1 真实数据接入：MBPP sanitized

本阶段用真实公开代码任务验证“固定来源 → 数据准入 → SFT → 实验归档”链路。数据来自 Google Research 的 **Mostly Basic Python Problems（MBPP）sanitized 子集**，研究来源为 [Austin et al., 2021](https://arxiv.org/abs/2108.07732)。它是历史基线，规模小，适合先检查训练和评测协议；它不是近期代码能力前沿评测，也不能代替后续多轮工具任务与新鲜保留集。

## 固定来源与署名

机器可读来源配置位于 [`configs/datasets/mbpp_sanitized.json`](../configs/datasets/mbpp_sanitized.json)。

| 项目 | 固定值 |
| --- | --- |
| 上游仓库 | `google-research/google-research` |
| 上游路径 | `mbpp/sanitized-mbpp.json` |
| Git revision | `f82046ba5aabbbb427dbfd38a254d26bff08b533` |
| 原始格式 | 一个 JSON 数组，427 条记录 |
| 原始文件大小 | 255,053 字节 |
| 原始 SHA256 | `ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9` |
| 数据许可 | `CC-BY-4.0` |
| 核验日期 | 2026-12-03 |

署名：**Google Research；Jacob Austin et al.，Mostly Basic Python Problems，sanitized subset**。数据按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 使用；[同一固定 revision 的仓库许可说明](https://github.com/google-research/google-research/blob/f82046ba5aabbbb427dbfd38a254d26bff08b533/README.md) 将数据许可与仓库源代码 Apache 2.0 许可区分。PostTrainLab 所作修改：转为项目 JSONL schema、排除 prompting 区间、隔离跨划分重复记录、分离验证用例。每次准入的 manifest 保留这些署名与修改说明。

数据文件从 [固定 revision 原始地址](https://raw.githubusercontent.com/google-research/google-research/f82046ba5aabbbb427dbfd38a254d26bff08b533/mbpp/sanitized-mbpp.json) 下载。Hugging Face 官方镜像 `google-research-datasets/mbpp` 的 revision `4bb6404fdc6cacfda99d4ac4205087b89d32030c` 仅用于来源交叉核对；准入读取的是上述原始字节，不混用镜像转换后的文件哈希。

## 划分、重复数据与协议名称

遵循 [上游 MBPP 划分说明](https://github.com/google-research/google-research/blob/f82046ba5aabbbb427dbfd38a254d26bff08b533/mbpp/README.md) 的任务 ID 区间，不随机重分配任务，也不把测试答案加入训练集。sanitized 子集并不包含每个区间中的全部整数 ID。

| 划分 | 上游 ID 区间 | 原始条数 | 本协议准入条数 | 用途 |
| --- | --- | ---: | ---: | --- |
| train | 601–974 | 120 | 119 | SFT 监督样本 |
| dev | 511–600 | 43 | 42 | 开发与验证 |
| test | 11–510 | 257 | 257 | 后续冻结评测，训练器不读取 |
| prompt | 1–10 | 7 | 0 | 上游 few-shot prompting 区间，排除 |

本项目协议命名为 **`mbpp-sanitized-official-splits-dedup-v1`**。它改变了原始 train/dev 计数，实验报告必须使用该名称，不把结果标成未经修改的官方 MBPP 成绩。

导入器做两项可复现检查：提示词经 Unicode NFKC、大小写折叠、空白归一化后比较；参考代码经 `ast.parse`/`ast.dump(include_attributes=False)` 去掉排版与源码位置后比较。两类相同哈希连成的传递分量统一按 **test > dev > train** 保留最高优先级划分中的全部记录，较低优先级记录写入 quarantine。规则不依赖输入顺序；同一划分内的重复记录保留并产生警告，不任意选择其中一条。

对固定上游文件的实际结果：

| 处理 | 任务 ID | 原因与保留参考 |
| --- | --- | --- |
| 隔离 dev | 569 | 归一化提示词与 test 104 相同 |
| 隔离 train | 625 | AST 归一化参考代码与 dev 591 相同 |
| 保留并警告 | test 71、141 | 同一划分的归一化提示词重复 |
| 保留并警告 | train 758、779 | 同一划分的 AST 代码重复 |

`quarantine.jsonl` 仅记录任务 ID、来源划分、原因及保留参考 ID。manifest 中同步保存隔离谱系与原始/输出计数。`group_id` 使用任务 ID；它不声称识别出跨任务的语义模板。检查不包括模糊改写、算法等价、变量重命名或预训练语料泄漏。

## 下载与准入

安装项目后在仓库根目录运行：

```bash
posttrainlab fetch-data \
  --source configs/datasets/mbpp_sanitized.json \
  --destination datasets/raw/mbpp-sanitized.json

posttrainlab prepare-data \
  --source configs/datasets/mbpp_sanitized.json \
  --raw datasets/raw/mbpp-sanitized.json \
  --destination datasets/mbpp_sanitized_v1
```

下载器仅接受声明的官方 HTTPS immutable revision 地址，拒绝重定向，限制文件为 16 MiB，完成哈希校验后才以不覆盖已有文件的方式发布。准入器也先验证原始字节 SHA256，然后检查严格 JSON、唯一整数任务 ID、字段类型、代码可解析性及各划分计数；重复 JSON key、布尔值 ID、非标准 JSON 常量等输入均被拒绝。两条命令都拒绝覆盖已存在的目标；要再次运行，请选用新路径。

成功输出包含：

| 路径 | 内容 |
| --- | --- |
| `admission_manifest.json` | 来源、许可、协议、计数、隔离谱系、独立数据审计、文件 SHA256 和 manifest ID |
| `train.jsonl`、`dev.jsonl`、`test.jsonl` | 原始 prompt 与参考 code，加项目 schema 与来源信息 |
| `verifiers/{train,dev,test}.jsonl` | 对应任务的 `test_list`、`test_imports`，与 SFT 记录分离 |
| `quarantine.jsonl` | 被隔离任务的原因与保留参考 ID |

SFT 记录显式标记 `fixture=false`、`synthetic=false`。这些是真实公开数据；单元测试中的临时最小样例与实际准入结果分开。代码将转换后的三个划分交给已有 `data.audit_dataset` 再检查一次，全部通过才写入成功 manifest。失败不会保留新的成功准入结果；已有目标不会被修改。原始任务及转换数据不提交 Git。

manifest 的 `output_files` 记录相对于 manifest 所在目录的路径、字节 SHA256、条数、角色及所属划分；`manifest_id` 是去掉 `manifest_id` 字段后，其余对象按项目 `canonical_sha256` 规则计算的摘要。该摘要绑定内容，不是签名，可信配置和来源核验仍是前提。

## 测试隔离与实验解释

导入过程只解析参考代码的语法树，不运行参考解、测试导入、测试断言或任何生成代码。测试字符串保存在独立 verifier 文件中，导入器不会将其拼接到 prompt/answer，也不会根据它们筛选训练样本。后续 trainer 只能读取 train/dev SFT 文件；测试集内容不参与训练和超参选择。

这一步的 verifier 分离是流程隔离。MBPP 测试本身公开，不能声称它们是互联网不可见的私有测试；模型预训练也可能见过题目与答案。另一些任务提示词未完整声明函数接口，后续执行评测必须单独固定“暴露何种函数签名或公开示例”的任务协议，不能随意把完整测试断言加入模型输入。

119 条训练记录只足以验证数据、mask、优化器、adapter 和归档链路。训练 loss 降低、短程 smoke 成功、AST 检查通过，都不能证明代码通过率或多轮 Agent 能力提升。本阶段不执行 MBPP，因而没有可报告的 pass@1。后续需要隔离执行环境、基模对照、冻结评测协议及新鲜保留集，再讨论真实提升。
