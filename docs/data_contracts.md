# 数据、轨迹与评测契约

## 指令数据 JSONL

每行一个对象，字段如下。数据文件由真实准入流程产生；仓库示例标记 fixture。

| 字段 | 类型与要求 |
|---|---|
| id | 非空、全文件集合唯一 |
| task_family | 非空任务类别 |
| split | train / dev / test |
| prompt、answer | 非空 UTF-8 字符串 |
| source | uri、revision、license 三个非空字符串 |
| synthetic | bool，是否教师或程序生成 |
| fixture | 可选 bool，默认 false；是否仅供软件测试 |
| group_id | 可选非空字符串，同一任务族实例/仓库/模板来源组应只属于一个 split |

全局检查 ID，NFKC/casefold/空白归一化 prompt 哈希和 group_id。不同答案不能消除 prompt 泄漏。同 split prompt 重复为 warning；语义近重复和生成模板泄漏还需要 Phase 1 的额外审查。任务组身份必须由数据源定义，不能随机给每行不同 ID 绕过隔离。

source revision 是实际数据源版本；文件 SHA256 对实际字节计算。不允许将未验证 source 字段当真实出处证明。许可证 allowlist 只是准入规则，不替代原始条款核验。数据哈希覆盖 train/dev/test，测试答案不可传给训练与 rollout 侧；Phase 0 仅在离线审计中读取全部划分。

## 完整 Agent 轨迹

一行是一个完整 episode，不是一次工具调用。必需字段：

- `trajectory_id`、`group_id`、`task_id`：非空字符串。
- `policy_revision`：40 位不可变模型/adapter 提交。
- `token_ids`：非负整数列表；`roles`：等长 system/user/assistant/tool 列表。
- `loss_mask`：等长 bool 或整数 0/1；非 assistant token 必须为 0，至少一个有效动作。
- `behavior_logprobs`：等长列表；有效动作位置为有限且 <=0 的数，其他位置可为 null。
- `terminated` 与 `truncated`：独立 bool，不能同时 true；不能把预算截断当自然终止。
- `terminal_reward`：有限数，只有未终止时允许 null。
- `context_transforms`：列表，允许空；kind 为 identity/compaction/retokenization，每项记录 input_sha256/output_sha256，并明确 alignment_verified=true。
- `rollout_policy_version`：可选非负整数。

`alignment_verified` 是生产者的声明，结构校验器无法证明它。Phase 1 必须用真实 tokenizer 与 policy 检查。后续扩展需新增 reward 分量、教师 ID/revision、temperature/top-p/top-k 支持集、环境 revision、终止原因和逐步验证记录；这些目前未由该最小 schema 全部强制要求。

## 独立评测结果

每行字段：`task_id`、`task_family`、`success`（bool）、`completion_tokens`（非负整数）、`tool_calls`（可选非负整数，默认 0）、`split="test"`、`model_revision`（40 位）、`protocol_sha256`（64 位）。

每道题只允许预先指定的一次尝试；任何重复 task_id 都拒绝。输入必须来自同一模型和协议。不要先从多次结果中选最好的一次，再交给汇总器冒充 pass@1；该选择必须在采样前固定，并保留原始轨迹。

汇总器不执行推理。遇到坏行时不跳过，不输出成绩。通过后输出总体 pass@1、任务族宏平均、Wilson 95% 区间、平均 token 与工具次数。Wilson 不表示跨训练种子变化；分组任务相关性和配对比较另做统计。

## 实验计划

`plan` 绑定配置、全部数据文件原始 SHA256、评测协议 SHA256、代码 commit、已安装包版本。相同内容不同路径身份不变；字节、协议或配置变化会改变身份。工作区需干净。

计划状态始终是 `planned`，`training_executed=false`；需要真实实验另写 run result，引用 manifest_id、checkpoint 哈希、采样轨迹、结果与 GPU 实测。fixture 必须显式允许，始终不能支持模型能力结论。

