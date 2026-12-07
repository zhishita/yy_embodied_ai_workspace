# EVAL-01C-01 真实 X-VLA 策略通信接入

EVAL-01C-01 交付本地实现与 CPU 夹具验证。从 [DEPLOY-01B](deploy-01b.md#服务器验收) 继承单卡离线加载和资源测量，从 [EVAL-01B](eval-01b.md#服务器正式验收) 继承 WebSocket 进程控制。EVAL-01C-02 服务器实测待独立审查和授权。[RoboDojo 仿真环境](eval-01a.md) 仍有渲染设备隔离、资产兼容性和项目配额待验证。

## 固定实现与对照方法

- 模型为 `2toINF/X-VLA-Pt`，revision `c1c4a64a7e03ac5b95c468bf1578f3d03651b53b`。只读校验本地 13 个文件的大小、SHA256 与清单指定的配置字段。核对独立 Python 3.10 环境、固定依赖版本、XPolicyLab 提交及所用源码的工作树哈希。[模型文件](https://huggingface.co/2toINF/X-VLA-Pt/tree/c1c4a64a7e03ac5b95c468bf1578f3d03651b53b)
- XPolicyLab 固定为 `e17e8b0934d193374a1aa16d90c9f0c64ca46d2e`。项目封装替换 `Model` 的 Processor 和权重加载入口，使用固定源码的具体类、`local_files_only=True`、`trust_remote_code=False` 和 safetensors。权重诊断发现缺失、额外、形状不符或错误时在 CPU 阶段中止。观测编码、`generate_actions` 和动作转换均由官方适配器完成。仅加载基础权重、FP32、单环境 `env_idx=0`、`batch_size=1`、`domain_id=0`、10 个去噪步，禁用 LoRA 和 TF32。[固定适配器](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/X_VLA/model.py)
- 两次推理共用一个模型实例和单线程执行器。先直接调用 `reset → update_obs → get_action`，再通过官方客户端和服务端收发 `HELLO → RESET → CALL(update_obs) → CALL(get_action) → CLOSE`。每次重置观测，并核对参数与缓冲区的对象、版本计数和 eval 状态。首次直调为冷推理，通信调用复用已运行过的模型，耗时包含探针采集开销，应按各自口径记录。[服务端](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/client_server/ws/model_server.py) · [客户端](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/client_server/ws/model_client.py)
- 两条路径共同读取 `configs/xvla/smoke-inference.json`，使用相同的 224×224 `uint8` RGB、英文指令、双臂 WXYZ 姿态与夹爪状态。官方 codec 无损传输 RGB 数组。每次推理前将 Python、NumPy 和 PyTorch 种子重置为 2026，比较 PyTorch CPU/CUDA 生成器摘要。在 `generate_actions` 边界采集实际送入模型的 token、图像、掩码、状态、域及步数摘要，直接验证返回张量的 dtype 和批维。[官方 Processor](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/X_VLA/xvla/models/processing_xvla.py) · [官方生成逻辑](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/X_VLA/xvla/models/modeling_xvla.py)

## 服务器预检与待授权实测

在已同步代码的 Linux 科研工作空间根目录执行预检。项目代码位于 `code/`，其余运行目录与 `code/` 同级。预检读取环境、固定源码和权重文件，包含整份权重哈希所需的磁盘读取。

```bash
WORKSPACE="$PWD"
"$WORKSPACE/envs/xvla/bin/python" -I -B "$WORKSPACE/code/scripts/check_xvla_policy_ws.py" \
  --workspace "$WORKSPACE" --dry-run
```

仅在 EVAL-01C-02 获准后运行以下命令。输入获准的完整 RTX 4090 UUID。若已有 `CUDA_VISIBLE_DEVICES`，该 UUID 必须已在其可见掩码内。

```bash
read -r -p 'Approved GPU UUID: ' X_VLA_GPU_UUID
"$WORKSPACE/envs/xvla/bin/python" -I -B "$WORKSPACE/code/scripts/check_xvla_policy_ws.py" \
  --workspace "$WORKSPACE" --run --gpu-uuid "$X_VLA_GPU_UUID"
unset X_VLA_GPU_UUID
```

策略子进程执行 GPU 占用预检，要求空闲且至少剩余 8192 MiB 显存，只暴露获准的单卡。客户端禁用 GPU。使用同一 DEPLOY-01B 工作空间锁，避免这两个入口在项目目录内并行运行。共享服务器资源仍需由授权方安排，预检只能记录检查时的占用情况。

| 预算项 | 配置或依据 |
| --- | --- |
| 资源 | 一张获准 RTX 4090、一个策略进程、一个 CPU 客户端。PyTorch CPU 线程配置为 2，客户端数值库配置为 1。 |
| 内存 | 启动要求 8192 MiB 可用显存和 12 GiB 主机可用内存。策略子进程在 CUDA 预检前读取 Linux `MemAvailable`，低于门槛或无法核验时终止，报告记录可用字节数、门槛和判定。该读数是当时的主机估计，进程配额仍须核对。DEPLOY-01B 单进程显存快照为 3988 MiB。879482456 个 FP32 参数约 3.28 GiB，仅用于估算权重体积。真实显存和 RSS 峰值待测。 |
| 存储 | 复用现有独立环境与 13 个模型文件。两份 `.npy` 裸动作合计约 5 KiB，另有 PNG、JSON、日志及隔离运行缓存，报告记录实际运行结果。 |
| 时间 | 启动含文件校验、冷加载和首次直调，最长 180 秒。单请求 25 秒，整个客户端 45 秒。启动和客户端同受 240 秒总监督截止时间约束。清理每次等待最多 5 秒，自然退出、终止、强制退出逐级处理。 |

真实联调会读取源码和约 3.28 GiB 权重，查询获准 GPU，启动本次实验的两个子进程并临时占用本机端口与单卡资源。服务只绑定 `127.0.0.1:0`。离线设置和 Python socket 审计限制 Python 网络访问。子进程只写本次实验目录、`cache/xvla/eval-01c/` 和 `tmp/xvla/eval-01c/`，隔离 HOME、XDG、HF/Xet、Torch、Triton、CUDA 与临时文件。Linux 在清理完成前保留组长退出状态，避免组号被复用。即使组长先退出，也会核对同会话辅助进程。信号只发送至本次创建并确认的进程组，无法确认清理时报告失败，再核对端口释放情况。资源预检失败、加载失败、OOM 或超时均使实验失败。[Linux waitid](https://man7.org/linux/man-pages/man2/wait.2.html) · [Linux MemAvailable](https://docs.kernel.org/filesystems/proc.html#meminfo)

## 实测验收标准

1. 预检通过。模型加载诊断完整且为空，报告记录参数量和 dtype，所有参数均为 FP32 且位于获准的唯一设备。
2. 两次预处理摘要一致。两份原始动作均为有限 FP32 `[1,30,20]`，零起始第 9、19 列位于 `[0,1]`。每个动作块有 30 步，左右臂 `*_ee_pose` 为 `(7,)` 且顺序为 `XYZ + WXYZ`，`*_ee_joint_state` 为 `(1,)`。验证平移、夹爪和单位四元数。
3. 直调与 WebSocket 的原始动作及四个字段均满足 `atol=1e-5` 和 `rtol=1e-5`。记录各最大绝对误差。分别对适配器返回、服务端 codec 快照和客户端解码后的动作计算 SHA256，要求三者精确一致。对收到的观测与客户端发送观测也做精确比对。
4. 报告包含 Processor 与模型加载耗时、两次 CUDA 同步推理耗时、WebSocket 服务端模型调用耗时、客户端观测和动作往返耗时、显存 allocated/reserved 峰值、进程显存快照及 CPU RSS 峰值。连接和客户端线程正常关闭，五个协议帧按序完成，两个子进程返回 0，监听端口成功释放。
5. `experiments/EVAL-01C/<run-id>/` 留存人工输入、两条路径的动作、客户端接收动作、摘要、日志和 `report.json`。报告记录项目提交、模型与上游提交及预检通过的依赖版本。人工输入仅验证运行与传输链路。真实观测、任务执行和仿真成功率由后续实验验证。

## 本地验证记录

- Windows Python 3.10.22 和 3.13.5 完整回归通过。安装脚本的稀疏检出修复和图像包迁移回归通过。补强测试覆盖 12 GiB 内存边界、读数不可用及拒绝时不查询 GPU。本机 Linux 回归覆盖组长先退出、辅助进程忽略终止信号，以及组长已回收时拒绝发送组信号。
- 本机 CPU 回环使用固定 XPolicyLab 的 `Model` 适配器、官方双端与 codec，模型和 Processor 以 NumPy 夹具替代。五个协议帧全部完成，输入和动作摘要一致，直调和通信的原始与转换动作误差均为 0，两个自有进程退出，端口释放。注入加载失败、OOM 和阻塞分别验证失败报告及清理。EVAL-01B 原有 Mock 协议 23 帧回归通过。
- EVAL-01C-02 的真实权重加载与 CUDA 推理、数值一致性、显存和 RSS 仍待服务器验收。

## 上游语义风险

- 固定 `Model.get_action_batch` 按传入索引列表的位置取 `observation_window`，并未用 `env_idx` 查找观测。稀疏或重排批次可能将动作返回给错误的环境。本实验固定单环境 0，后续多环境接入须单独验证索引映射。[固定适配器](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/X_VLA/model.py)
- 输入取夹爪关节状态的最后一项。EE6D 输出生成 `[0,1]` 夹爪值，适配器虽然计算了阈值映射，但写入的是原始值。控制端对开合方向、阈值和关节范围的解释仍须用真实观测与 RoboDojo 控制接口核验。本实验沿用官方值。[固定适配器](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/X_VLA/model.py) · [动作空间](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/X_VLA/xvla/models/action_hub.py)
