# EVAL-01A RoboDojo 兼容性预检与接入设计

## 固定依赖与已知差异

RoboDojo 固定为 `a2bf7a7e640eea2d9df9e8d8b967c809d079ad13`。该树记录的三个 gitlink 如下。独立部署按 gitlink 检出，`.gitmodules` 中的 `main` 只描述配置中的分支。官方安装器会调用 `git submodule update --remote`，同时可能走系统包和公共 Conda 安装流程，因此本工程不执行该脚本。[固定源码树](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/a2bf7a7e640eea2d9df9e8d8b967c809d079ad13) · [安装器源码](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/a2bf7a7e640eea2d9df9e8d8b967c809d079ad13/scripts/install.sh)

| 子模块 | 固定提交 |
| --- | --- |
| Isaac Lab | `afca7b09d60d8beb9c1cb28b43066499940b969b` |
| cuRobo | `d17b54ce32cba095c0b000c4c58777075d11de0e` |
| XPolicyLab | `e17e8b0934d193374a1aa16d90c9f0c64ca46d2e` |

仿真端基线为 Python 3.11、Isaac Sim 5.1.0、PyTorch 2.7.0+cu128、Torchvision 0.22.0 cu128、Torchaudio 2.7.0 cu128 和 Warp 1.11.0。Isaac Lab 固定源码声明 `0.54.3`。cuRobo 固定源码的发行名为 `nvidia-curobo`，使用 `cu12` extra，发行版本由源码动态生成。逐项期望值及上游未锁定的依赖见 [预检清单](../configs/robodojo/eval-01a-baseline.json)。[Isaac Lab 版本](https://github.com/yuechen0614/IsaacLab/blob/afca7b09d60d8beb9c1cb28b43066499940b969b/source/isaaclab/config/extension.toml) · [cuRobo 包定义](https://github.com/yuechen0614/curobo/blob/d17b54ce32cba095c0b000c4c58777075d11de0e/pyproject.toml)

按用户提供的现场信息，现有 Python 3.11.15 和 Isaac Sim 5.1.0 的版本满足对应基线。PyTorch 2.10.0、Torchvision 0.25.0 和 Warp 1.12.0 与固定版本不符。Isaac Lab 0.54.3 仅为包版本匹配，Git 所有权阻塞使提交未知。现有 cuRobo 提交与 gitlink 不同。因此现有仿真环境整体复用为 **BLOCKED**，单项安装文件或资产可继续做只读核验。X-VLA 策略环境继续独立使用。[DEPLOY-01B 服务器验收](deploy-01b.md#服务器验收)

## 服务器只读调查验收

用户已确认现场只读调查完成。共检查 **62 项**，其中 **29 项 MATCH、10 项 MISMATCH、18 项 UNKNOWN、5 项 BLOCKED**。现有完整仿真环境不满足固定基线，优先候选仍为独立原生部署加获准资产复用。GPU 渲染隔离、资产兼容性及项目配额待核实，仿真部署尚未验收。现场原始报告保留在科研工作空间。

## 只读预检与磁盘预算

预检读取用户指定前缀中的 Python 记录和发行包元数据，使用本地 Git 核对获准源码 HEAD，并读取具名系统包和 NVIDIA 驱动及 ICD 元数据。目标环境的 Python、`.pth` 文件和第三方包均不会执行。Git 保持所有权检查，遇到拒绝时输出 `BLOCKED`。包版本与 PEP 610 来源分别核验。Git HEAD 证据仍需后续核实工作树和实际导入。

| 状态 | 含义 |
| --- | --- |
| `MATCH` | 当前检查项的元数据符合期望 |
| `MISMATCH` | 已观察到版本、提交或文件证据不符 |
| `UNKNOWN` | 证据不足，或需获准开展进一步测量 |
| `BLOCKED` | 权限、边界或设备隔离条件阻止确认或执行 |

安装文件、资产和缓存路径只按参数检查，目录不递归扫描。可按需传入 `--asset-probe` 核对指定文件是否非空并识别 LFS 指针，同时记录逻辑字节数。RoboDojo 资产目录与 Isaac Sim USD 镜像分别检查。复用前仍需核对任务所需 USD、URDF 和纹理的依赖闭包、资产来源与版本、cuRobo 配置所引用的实际路径及只读访问条件。共享缓存保持原样，计划用项目私有缓存验证首次运行。固定项目的 `doctor` 与客户端入口会触发导入或联网的资产版本检查，本阶段使用独立预检工具。[资产检查源码](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/a2bf7a7e640eea2d9df9e8d8b967c809d079ad13/scripts/internal/verify_install.sh)

| 方案 | 预计新增开销 | 条件 |
| --- | --- | --- |
| 直接复用已验明的安装与资产 | 5–20 GiB | 项目内私有缓存与短期运行记录。当前整套环境阻塞 |
| 独立原生部署，复用获准资产 | 50–100 GiB | 规划范围，含独立环境、首装暂存和缓存。当前优先保留此方案 |
| 独立原生部署，另存资产 | 50–100 GiB 加资产实测字节 | 资产体积未知时，总量保持未知 |
| Docker | 上游估计镜像约 200 GB，构建需至少 300 GB 可用 | 宿主机资产另计，Docker 存储位置和单卡 RTX 均未获确认，状态为 `BLOCKED` |

报告实测工作空间所在文件系统的总量和剩余字节。项目配额须单独核实。原生数值为规划估算，参考 NVIDIA 的 50 GB 基础存储要求。可将经授权实测的资产大小通过 `--measured-asset-bytes` 提供给工具。超过项目初期额度须先取得资源授权。[Isaac Sim 5.1 要求](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html) · [固定 Docker 文档](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/a2bf7a7e640eea2d9df9e8d8b967c809d079ad13/docker/README.md)

## 单卡设备选择与 RTX 阻塞

- CUDA 计算用明确授权的物理 GPU UUID 限制进程可见集，经过验证后将进程内序号设为 `cuda:0`。保留调度器已有的更窄限制。PhysX GPU 与 Kit 渲染 GPU 各自记录。用 PCI BDF 或厂商 UUID 核对物理身份，宿主机 nvidia-smi 序号、CUDA 重映射序号和 Vulkan 物理设备序号不能互作映射依据。
- 固定 RoboDojo 的 `eval_policy.sh` 会将 `--device_id` 覆盖到 `CUDA_VISIBLE_DEVICES`。固定 Isaac Lab 的 AppLauncher 由 `--device` 推导序号，再给 Kit 的 `physics_gpu` 和 `active_gpu` 赋值。后续需要一个经审查的入口保留 UUID 可见集，并验证 Kit 参数的实际优先级与 Vulkan 选中设备。要求关闭多 GPU 渲染和自动启用，限制渲染设备数为 1。单一 Vulkan ICD 仅确定驱动入口，须另证使用了获准物理卡。[RoboDojo 启动脚本](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/a2bf7a7e640eea2d9df9e8d8b967c809d079ad13/scripts/eval_policy.sh) · [固定 AppLauncher](https://github.com/yuechen0614/IsaacLab/blob/afca7b09d60d8beb9c1cb28b43066499940b969b/source/isaaclab/isaaclab/app/app_launcher.py) · [Isaac Sim 5.1 Kit 接口](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/py/source/extensions/isaacsim.simulation_app/docs/index.html)
- 固定 Docker 文档同时给出单卡设备参数，并明确注明其 headless RTX 路径依赖 `--gpus all` 和全驱动能力。CUDA 12.8 的驱动参考为 570.x，Isaac Sim 5.1 列出的 Linux 测试版本为 580.65.06。即使驱动元数据满足参考，仍需验证 RTX 首帧与卡身份。Docker 路径保持 **BLOCKED**，不得以全卡可见、特权容器或更改系统 Docker 配置作为替代。[固定 Docker 文档](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/a2bf7a7e640eea2d9df9e8d8b967c809d079ad13/docker/README.md) · [Isaac Sim 驱动参考](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)

## 隔离与服务设计

| 资源 | 后续获准运行时的项目内位置 |
| --- | --- |
| 隔离的策略与仿真进程 HOME、XDG 配置及数据 | `cache/robodojo/<run-id>/<process>/home` 和 `xdg/`，两进程分开。XDG runtime 目录使用 0700 |
| Kit 数据、缓存和日志 | `cache/robodojo/<run-id>/kit`，通过经验证的 `--portable` 和 `--portable-root` 传入，核对 Kit 日志实际解析出的 data/cache/logs |
| Warp、CUDA 和其他依赖缓存 | `cache/robodojo/<run-id>/warp-1.11.0`、`cuda` 和各进程缓存目录，使用 `WARP_CACHE_PATH`、`CUDA_CACHE_PATH` 等变量 |
| 临时文件 | `tmp/robodojo/<run-id>/`，向子进程传入 `TMPDIR`、`TMP`、`TEMP`，无权外写时中止 |
| 进程日志与评测结果 | `logs/robodojo/<run-id>/`、`experiments/robodojo/<run-id>/`，日志、帧、恢复文件与结果均按运行隔离 |

首个写入验证须确认这些实际路径、工作目录和默认结果目录都在授权工作空间。发现跨边界写入、默认共享可写缓存或用户级配置副作用立即停止。资产和共享软件保持只读，RoboDojo 的资产初始化脚本可能自动下载或创建链接，本阶段不执行。[Kit portable mode](https://docs.omniverse.nvidia.com/kit/docs/kit-manual/107.3.0/guide/configuring.html#portable-mode) · [Warp 1.11.0 缓存设置](https://github.com/NVIDIA/warp/blob/v1.11.0/warp/config.py)

后续使用单独获准的运行器启动策略端与仿真端。策略仅绑定 `127.0.0.1`，优先使用端口 0 由内核分配，记录该子进程的实际监听端口。固定 XPolicyLab 提供启动日志及实际监听 URL，运行器须启用相应日志或显式采集就绪信息。客户端使用同一 loopback URL。记录本次新建的子进程和独立进程组，进行有限时握手和请求超时检查。退出时先关闭客户端，再让策略服务完成有界清理。超时时只向本次拥有并已核验的进程组发信号。默认端口、公开绑定、按进程名终止和清理其他会话均不使用。[固定 WebSocket 服务](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/client_server/ws/model_server.py)

## 下一阶段开始门槛

1. 先运行本页所列只读预检并保留私有报告。解决实际包版本、源码归属、资产闭包、配额和隔离检查的阻塞，再按独立授权确定原生部署或可验证的只读复用范围。共享安装的版本不做原地替换。
2. 获准验证 GPU 后，先确认目标 UUID、可见设备映射、卡上进程及余量、CPU 与内存配额、项目磁盘配额和实际写入目录。NVIDIA 参考为 32 GB RAM 与 16 GB VRAM，实际阈值需覆盖项目选择的任务及策略共卡预算。DEPLOY-01B 的 3,988 MiB 是策略快照，不能当作策略峰值。
3. 单环境 headless 验证先单独启动仿真并检查 RTX 相机首帧与设备归属。固定默认仿真配置可包含 10 个环境，后续入口须明确落实一个环境、一个回合、固定种子和墙钟上限，关闭直播、自动重启和批量评测。固定源码有 Bash 重试和 Python 进程内重启两层，后续入口须分别禁用。首帧与隔离验收后，再在授权范围内进行 loopback 联调。先验证观测、左右臂、坐标系、相对或绝对动作、归一化与夹爪语义，再判断首步位置差异。此验证仍是链路检查。[进程内重启源码](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/a2bf7a7e640eea2d9df9e8d8b967c809d079ad13/src/eval_client/recovery.py)
4. 任何未授权 GPU 可见或被使用、首帧超时、显存或内存不足、资产缺失、对外网络访问、写入越界或其他用户占用冲突，都停止本次子进程并保留报告。继续禁止 sudo、绕过 Git 所有权、修改共享 Conda 或 Docker 配置、清理共享缓存和终止他人进程。仿真环境安装、GPU 探测、仿真运行及真实策略服务启动均须独立授权。

EVAL-01B 的纯 CPU Mock 通信已通过服务器正式验收。仿真部署、单卡 RTX、资产兼容性和项目配额仍待核实。[通信验收记录](eval-01b.md#服务器正式验收)

预检命令见 [README](../README.md#14-robodojo-仿真环境只读预检)。现场报告可留在项目运行目录，公开仓库只保存无敏感信息的设计和测试。
