# 代码执行隔离与独立验证器

本模块用于执行模型生成的 Python 函数并判断固定断言。它只支持 **Linux 本地 Docker daemon + 已显式拉取的不可变镜像**；缺少 Docker、资源限制或 seccomp 时返回基础设施错误，不会改为在宿主机执行候选代码。

## 评分器与候选程序分离

传统的“将候选代码与测试断言拼成 Python 文件，退出码为零就算成功”会受到 `os._exit(0)`、修改内置函数或伪造结果输出的影响。本项目采用不同的进程边界：

1. 宿主控制器解析测试的 AST，通过受限解释器计算断言，不对测试字符串调用 `eval` 或 `exec`。
2. 容器 worker 接收候选代码，以及函数名和参数；**不接收断言源码或预期输出**。
3. worker 返回受限类型的值。控制器在容器外比较实际值与预期值；退出码、`success=true` 字段和候选程序的自述不是判定依据。

传输使用带类型标签的 JSON，支持有限的 `None`、bool、int、有限 float/complex、str、list、tuple、set、frozenset、dict。宿主机不反序列化 pickle，也不根据返回值调用任意构造器、属性或方法。解码限制为深度 32、8,192 个节点、累计 65,536 个文本字符和 4,096 位整数；容器附加输出还受到独立字节上限约束。

容器内允许精确的标准库 `collections.Counter` 返回值，并按其键值项编码为普通 `dict`（MBPP 任务 88）。转换沿用相同的深度、节点和文本限制；不扩展宿主类型集合，不恢复 Counter 类或其他自定义对象，也不接受任意 mapping 子类。

断言语言支持固定的字面量、容器、比较、布尔运算、有限算术、命名候选函数调用及少量纯函数，例如 `set`、`sum`、`math.isclose`。乘方、移位、序列重复在分配前检查预算，防止候选返回值诱导宿主机进行不受限计算。任意属性遍历、导入执行、推导式、lambda、赋值和语句块不属于该协议。协议不支持的测试在执行整个评测前拒绝；不会静默过滤它们。

候选函数名由冻结的公开函数签名确定，作为 `candidate_names` 显式传给验证器；不会读取模型输出中的定义来改变评分规则。简单函数调用优先匹配该列表，因此任务 126 的 `sum(a, b)` 调用容器中的候选函数；列表只含 `value` 时，`sum([value(), 2])` 的 `sum` 仍在宿主按内置函数计算，候选修改 builtins 不影响评分。显式列表模式拒绝未声明且不在纯函数白名单中的调用。底层 API 的 `None` 默认值仅保留独立调用者的隐式非内置候选名兼容行为，冻结评测使用显式列表。

当前静态检查覆盖固定 MBPP sanitized 的全部 427 条原始任务。任务 124 的复数由有限 complex 类型支持；任务 798 的 `_sum` 是普通候选函数；开发任务 596 的 `sys.getsizeof` 是唯一允许的 sys 调用，且只作用于已解码的内置值。它依赖 CPython 版本与架构，因此报告保留控制器 Python、实现名称、机器架构和指针位数；跨平台大小结果不能直接比较。

## 容器约束

配置冻结在评测协议的 `sandbox` 字段中，支持以下字段：

| 字段 | 默认值 | 作用 |
|---|---:|---|
| `image` | 必填 | `repository@sha256:...` 或本地 `sha256:...` 内容标识 |
| `wall_time_seconds` | 5 | worker 启动、输入写入、响应读取共享的截止时间 |
| `memory_mb` | 256 | cgroup 内存上限；memory-swap 设置为同值 |
| `cpus` | 1 | CPU 配额 |
| `pids_limit` | 32 | 容器进程数上限 |
| `output_bytes` | 65,536 | 全部附加 stdout/stderr 字节预算 |

每个候选使用新容器，禁用网络与共享 IPC，根文件系统只读，以 UID/GID 65534 运行，删除全部 Linux capabilities，并启用 no-new-privileges。只挂载只读 worker 文件，不挂载仓库、数据集、Docker socket、用户目录或凭证。临时目录为 16 MiB、noexec/nosuid/nodev 的 tmpfs。Docker 日志驱动关闭，防止持续输出写满 daemon 日志盘。

控制器先检查 daemon 的内存、swap、PIDs 和 CPU quota 能力，以及 builtin/default seccomp；明确拒绝 unconfined profile。镜像必须已经在本地，执行时 `--pull=never`，并使用检查后解析出的内容 image ID。Python 使用 `-P -s -S -B -u`，设置 `PYTHONHASHSEED=0` 并清空 PYTHONPATH。这里不用 `-I`，因为它会忽略显式 hash seed。

输入管道写入也是非阻塞且有截止时间，防止 worker 停止读输入时挂住宿主。超时、输出超限、提前退出或无效结果均计为候选失败；容器强制清理失败则使评测成为基础设施错误。Docker 控制命令另有有界超时，创建和清理的时间计入 `wall_seconds`，因此该指标不是纯函数推理时间。

清理顺序是采集容器 State、关闭并回收 attach 客户端、最后 force-remove 容器。输出洪泛时先断开管道可以解除 Docker 输出复制路径上的背压，避免容器删除等待仍被堵塞的 attach 客户端；字节上限和控制命令超时保持原值。管道断开或容器删除任一步失败仍会使结果失效，不将未确认清理的运行当作正常候选失败。

发送候选源码之前，控制器必须收到固定 worker 的 ready 握手。OCI 启动失败、Python/worker 无法启动、握手缺失均为基础设施错误，不计成模型答错。清理前还检查 Docker daemon 提供的容器 State；启动时间无效、daemon Error 或状态读取失败会使评测失效。握手完成后的候选 `os._exit(0)` 和真实内存超限仍是候选失败，不能因为退出码为零而通过，也不能借此排除失败任务。

Docker 与宿主共享内核。这是限制权限、网络与资源的容器隔离，不是虚拟机级边界，也不构成对所有内核漏洞的安全证明。当前面向可复核的离线研究与短生命周期 CI；部署接收任意外部代码的多租户服务，需要另外的威胁模型和更强运行时。

Docker 官方参考：[运行容器](https://docs.docker.com/engine/containers/run/)、[资源限制](https://docs.docker.com/engine/containers/resource_constraints/)、[seccomp](https://docs.docker.com/engine/security/seccomp/)。

## API 与证据

```python
backend = DockerSandbox(protocol["sandbox"])
readiness = backend.preflight()
outcome = backend.run(candidate_code, test_list, test_imports,
                      candidate_names=frozen_public_function_names)
```

`ok` 表示验证器与基础设施有效，`success` 表示所有断言通过。候选错误的 `ok=true, success=false` 仍占完整评测分母；`infrastructure_error` 和 `unsupported_verifier` 的 `ok=false` 使整体能力指标失效。状态不混用。

preflight 保存 image digest、解析后的 image ID、worker SHA256，以及 `sandbox.py`、`verifier.py`、`python_worker.py` 的逐文件哈希和组合 `implementation_sha256`。对比实验需要同时匹配协议、实际评分实现和运行环境。

GitHub Actions 实际隔离检查入口：

```bash
python scripts/check_sandbox.py \
  --protocol configs/mbpp_code_eval_v1.json \
  --output outputs/sandbox-report.json
```

该检查要求干净且已提交的源码、新报告路径和已拉取的固定镜像。它测试正确/错误返回、复杂类型、Counter 返回、候选与内置函数同名、提前退出零、伪造判定、修改 builtins、无限循环、输出洪泛、内存上限、非 root/零 capabilities、无网络接口、只读根目录、宿主 canary 隔离、PID 上限及固定 hash seed。所有候选片段都经 Docker 执行。单元测试的 mock/管道消息与真实 Docker 检查分开；真实检查成功也仅证明相应软件约束，不是模型能力成绩。
