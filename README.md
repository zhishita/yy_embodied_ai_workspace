# 具身智能科研工作空间

## 1. 项目简介与研究定位

本项目面向具身智能模型的调研、基模选型、参数高效微调、模型部署、推理评测和科研实验。当前研究主线是在 RoboDojo 评测体系下研究 X-VLA 的适配、性能优化和泛化能力。

项目在 Windows 上开发，通过公开 GitHub 仓库同步经审查的工程版本，在获准的 Linux 工作空间内运行实验。两个环境均须遵守 [AGENTS.md](AGENTS.md) 的工作空间边界和操作规范。

## 2. 已确定的技术选型

- 主研究基模：X-VLA。
- 核心评测平台：RoboDojo。
- 候选评测接入框架：优先核查 XPolicyLab，实际可用性和接入方式待验证。
- 参考模型：π₀.₅，仅用于研究对照和资料参考，不默认重复部署或训练。
- 优先方法：参数高效微调。

以上选型是当前项目决策。除非经过确认，不更换主研究基模，不擅自部署参考模型，也不启动正式训练。

## 3. 科研目标

1. 理解 X-VLA 的模型架构、训练机制和推理接口。
2. 核查 RoboDojo 的任务、数据、评测指标和运行规范。
3. 验证 X-VLA 在 RoboDojo 中的部署和基础推理路径。
4. 建立可复现的 RoboDojo 基线评测。
5. 在小规模、受控条件下探索参数高效微调及其对性能和泛化的影响。
6. 基于失败案例、对照实验和消融实验形成可审计的科研结论。

具体科研创新方向尚未确定，应在完成前置验证并结合实验结果后再确定。

## 4. 潜在科研方向

以下方向用于后续调研和实验设计，不代表已经作出最终选择：

- X-VLA 在 RoboDojo 不同任务或场景中的泛化能力。
- 参数高效微调方法、可训练参数范围和数据效率。
- 视觉、语言与动作信息的对齐及其对失败模式的影响。
- 任务迁移、少样本适配和分布变化下的鲁棒性。
- 推理效率、资源占用与性能之间的权衡。
- 基于失败案例的训练数据、策略或推理流程改进。

每个方向都必须经过文献和官方资料核查、可行性分析以及小规模验证，不能将推测写成已验证结论。

## 5. 工程架构与目录

| 环境 | 工作空间 | 职责 |
| --- | --- | --- |
| Windows 本地 | 当前项目工作空间 | 开发代码、编写文档和配置、执行静态检查与轻量测试 |
| Linux 服务器 | 用户明确授权的项目工作空间 | 在授权资源上部署模型、训练、推理并运行 RoboDojo 评测 |
| GitHub 公开仓库 | 经审查的公开工程版本 | 同步源码、无敏感信息的配置模板和公开工程文档 |

本地代码和配置使用项目相对路径，或在运行时接收路径参数。远程主机、账户和实际工作目录在获准执行时提供。

| 纳入版本管理的本地目录 | 用途 |
| --- | --- |
| `configs/` | 无凭据的实验配置和运行模板 |
| `docs/` | 工程技术文档、操作指南及项目决策记录 |
| `experiments/` | 保留目录占位，运行记录、配置快照、日志和原始结果默认排除 |
| `research/`、`reports/` | 目录占位。研究笔记和未发表报告保留在本地，产物默认忽略 |
| `scripts/` | 可复用的项目脚本，Linux Shell 脚本使用 LF 换行 |
| `src/` | 项目源码 |

| 按运行环境保管的目录 | 用途 |
| --- | --- |
| `cache/` | 下载和依赖缓存 |
| `datasets/` | 数据集及其元数据 |
| `envs/` | 独立 Python 环境 |
| `experiments/runs/` | 按运行编号保留原始日志、输出、配置快照和结果 |
| `logs/` | 安装和运行日志 |
| `models/` | 模型权重及模型相关文件 |
| `repos/` | 经确认后获取的外部代码仓库 |
| `tmp/` | 临时文件 |

这些运行目录按需使用。公开的实验配置模板放在 `configs/`。各目录的跟踪规则见 [.gitignore](.gitignore)。

## 6. 分阶段科研路线与验收标准

| 阶段 | 目标 | 验收标准 |
| --- | --- | --- |
| 工程初始化 | 完成文档、目录和操作规范确认 | `AGENTS.md` 与 `README.md` 内容一致，目录用途明确，文件权限符合要求 |
| X-VLA 模型架构与训练机制研究 | 阅读官方文档、原始论文和官方源码，整理架构、数据流、训练和推理接口 | 形成带来源的研究记录，明确已验证事实、推测和待验证事项 |
| RoboDojo 评测机制及接入研究 | 核查任务、数据、指标、运行入口和结果格式，评估 XPolicyLab 接入可行性 | 形成官方规范摘要、接入方案和阻塞项记录 |
| 服务器资源与依赖需求核查 | 核查 GPU、磁盘、内存、软件和数据需求 | 形成资源清单和风险记录，未经授权不启动正式任务 |
| 独立运行环境配置 | 在 `envs/` 中建立与项目隔离的运行环境，并确认缓存位置 | 环境可复现，依赖来源和版本记录完整，不修改公共环境 |
| 模型部署及基础推理 | 在授权资源上完成 X-VLA 最小可行部署和推理验证 | 记录模型来源、运行命令、资源占用、输入输出和失败信息 |
| RoboDojo 基线评测 | 按官方条件运行最小规模基线 | 评测条件、随机种子、日志、原始结果和指标计算方式完整 |
| 小规模微调实验 | 在基线基础上验证参数高效微调的可行性 | 训练前完成资源说明，实验可重复，结果与基线可直接比较 |
| 模型失败案例分析 | 归档失败样本并分析感知、规划、动作或接入环节 | 失败分类有证据，保留原始输入、输出和日志 |
| 科研创新与性能优化 | 根据验证结果选择研究问题并提出可检验改进 | 研究假设、变量、指标和预期风险明确，不以未验证结论代替实验 |
| 对照实验及消融实验 | 在一致条件下比较方法、组件和关键因素 | 对照条件清晰，实验记录完整，结果未被选择性隐藏 |
| 科研成果整理 | 汇总方法、实验、限制和结论 | 形成可追溯报告，引用、数据、代码和版本信息齐全 |

阶段之间按依赖关系推进。前置接口、资源或环境未验证时，不进入依赖其结果的正式实验。

## 7. 服务器资源管理原则

- 使用 GPU 前检查当前占用，并仅使用明确获授权的 GPU。
- GPU 空闲不等于获得使用授权。正式训练前说明预计资源占用并取得确认。
- 默认同时运行一个研究模型，优先进行小规模、低资源消耗的验证。
- 大规模下载前检查磁盘剩余容量。初期建议将项目总存储控制在 100GB 内，超出预算前取得授权。
- X-VLA 环境、权重、数据集、缓存和临时文件分别放在 `envs/`、`models/`、`datasets/`、`cache/` 和 `tmp/`。
- 不修改公共 Conda 环境、共享账户权限、系统配置或用户级配置。
- 不终止、暂停或干预其他用户进程，不访问或复制其他项目的凭据和私有数据。

## 8. 当前项目真实进度

截至 2026-12-07，已确认并记录以下状态。

- 已完成本地工程初始化和 X-VLA 前期源码调查。
- X-VLA 独立策略环境已通过目标 Linux 工作空间的安装、核心导入、图像视频处理和单卡 CUDA 张量探测验收。
- 官方 X-VLA-Pt 的 13 个固定文件已通过 SHA256 验收，单卡离线人工输入推理也已通过服务器验收。RoboDojo 服务器只读调查已完成，完整仿真环境尚待部署验收。
- EVAL-01B-FIX01 和 EVAL-01B 已通过服务器正式验收，范围为纯 CPU 模拟策略和官方 XPolicyLab WebSocket 通信。真实 X-VLA 服务联调与 RoboDojo 仿真适配仍待独立验收。[EVAL-01B 正式验收](docs/eval-01b.md#服务器正式验收)
- 尚未确定具体科研创新方向、训练参数和正式资源预算。

本节只记录当前已核查的事实，不将计划、推测或待验证事项写成已完成工作。

## 9. 已确认决策与待验证事项

### 已确认决策

- 以 X-VLA 作为主研究基模。
- 以 RoboDojo 作为核心评测平台。
- 将 XPolicyLab 作为候选评测接入框架进行核查。
- 将 π₀.₅ 作为参考模型，不默认重复部署或训练。
- 优先探索参数高效微调。
- 遵守根目录 `AGENTS.md` 的边界、授权、隔离和可复现性要求。

### 待验证事项

- X-VLA 基础权重、XPolicyLab 策略和 RoboDojo 客户端的现场加载与闭环兼容性。
- 服务器 GPU、磁盘、内存和其他资源的实际可用额度。
- RoboDojo 仿真环境的固定版本兼容性、单卡 RTX 安全边界和真实观测下的动作语义。
- 基础推理和基线评测的最小可行配置。
- 参数高效微调方法、数据规模、训练参数和对照方案。
- 具体科研创新问题及其可检验的实验设计。

EVAL-01C-01 提供真实 X-VLA 策略通信的本地工程入口与 CPU 夹具测试。EVAL-01C-02 真实模型联调需独立审查和授权。[方案、运行预算与验收标准](docs/eval-01c-01.md)

## 10. 开发流程与版本同步

1. 在 Windows 修改代码、文档和配置，使用轻量样例完成本地静态检查和测试。
2. 常规工程改动经代码审查、自动化测试及敏感内容检查后，可自行提交并普通推送至公开仓库 `main`。发布范围包括工程源码、无敏感信息的配置模板、技术文档和非敏感实验结论。推送前核对仓库和分支、检查待发布差异及相关历史，推送后确认远端提交和工作树状态。发布权限及禁止重写历史等规则见 [AGENTS.md](AGENTS.md#7-版本管理与凭据)。
3. 获得远程操作授权后，用 SSH 进入指定 Linux 工作空间。核对目标主机、实际工作目录、操作范围和副作用，检查工作区状态并同步到本次实验明确指定的提交。
4. 在服务器记录实验对应的提交哈希、模型和依赖版本、配置、数据来源、随机种子及评测条件。原始输出和日志保留在运行目录内。公开工程版本只使用经过审查且无敏感信息的材料。

服务器上产生的代码修复需先保留现场改动并同步到本地审查，再形成供后续实验使用的统一版本。同步前核查两端的工作区状态，避免覆盖未提交的改动。

服务器操作、GPU 使用及新的科研技术路线均须分别取得授权。关键技术决策遵循官方资料核查、方案比较与可行性评估流程。

## 11. 安装 X-VLA 独立策略环境

前置条件为 Linux x86-64、Bash、GNU coreutils/findutils、`flock`、Git、已有 Conda 可执行文件和获准的出站网络。首次安装为 Conda 包、CUDA wheel、策略源码和缓存预留约 **15–25 GB**，实际占用取决于依赖求解及缓存复用。`--dry-run` 显示磁盘余量，目录配额仍按所在系统核查。此环境面向策略端，RoboDojo 仿真器有独立运行环境。

将 Git 代码检出在获准的科研工作空间下的 `code/` 子目录。在科研工作空间根目录执行下列命令。脚本从 `code/` 读取依赖清单和验证脚本，从 `--workspace` 定位环境、模型目录、第三方源码、缓存和日志。

```bash
xvla_workspace="$(pwd -P)"
bash "$xvla_workspace/code/scripts/setup_xvla_env.sh" --workspace "$xvla_workspace" --dry-run
bash "$xvla_workspace/code/scripts/setup_xvla_env.sh" --workspace "$xvla_workspace" --install
bash "$xvla_workspace/code/scripts/setup_xvla_env.sh" --workspace "$xvla_workspace" --check
```

Conda 未通过 `CONDA_EXE` 或 PATH 发现时，在安装命令中附加 `--conda-exe "$conda_executable"`，变量取现有 Conda 可执行文件的绝对路径。安装使用 `envs/xvla/` 绝对前缀。依赖文件分别固定 cu128 的 PyTorch 2.7.0、torchvision 0.22.0、torchaudio 2.7.0，以及 Transformers 4.51.3、PEFT 0.17.1、Accelerate 1.2.1 等直接依赖。脚本以 Python 3.10 和 XPolicyLab `e17e8b0934d193374a1aa16d90c9f0c64ca46d2e` 为准。Python 补丁版和传递依赖以安装日志记录为准。 [CUDA wheel 列表](https://pytorch.org/get-started/previous-versions/#v270) · [XPolicyLab 提交](https://github.com/XPolicyLab/XPolicyLab/commit/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e)

XPolicyLab 源码稀疏检出到 `repos/XPolicyLab/`，并安装为可编辑包。Conda、pip、Hugging Face、Xet、Torch、CUDA 及 Python 缓存归入 `cache/xvla/`，临时文件归入 `tmp/xvla/`。安装和核验子进程使用项目内的缓存配置和文件位置。`logs/xvla/install.*.log` 记录有效的 Conda 和 pip 缓存路径、环境校验和依赖版本。重复安装先验证已有前缀和源码提交，符合要求时跳过安装。若 Conda 前缀只创建了一部分，脚本会停下并保留现场。模型权重由独立的后续步骤管理。

获准使用 GPU 后，先运行 `nvidia-smi` 检查占用，再将获准卡在当前 `CUDA_VISIBLE_DEVICES` 映射下的序号填入 `xvla_gpu`。物理 GPU UUID 和已用显存会在张量探测前显示。

```bash
bash "$xvla_workspace/code/scripts/setup_xvla_env.sh" --workspace "$xvla_workspace" --check --gpu "${xvla_gpu:?请先设置已授权 GPU 的 CUDA 可见序号}"
```

默认 `--check` 核验 Python、依赖、策略模块、CUDA wheel 和运行时可用性。使用 `--gpu` 时才额外执行轻量张量计算。GPU 检查需要 `nvidia-smi`，并沿用调用者的 GPU 可见范围。超出本脚本的后续策略服务启动需继续沿用项目内缓存设置。

## 12. 下载并验证 X-VLA-Pt 基础模型

在具有授权出站网络的 Linux 工作空间根目录执行。继续使用已验收的独立环境及其 `huggingface_hub`。下载固定为官方 `2toINF/X-VLA-Pt` 提交 `c1c4a64a7e03ac5b95c468bf1578f3d03651b53b`。允许的 13 个文件、字节数、各文件 SHA256 和配置字段见 [模型清单](configs/xvla/model-xvla-pt.json)。[官方文件目录](https://huggingface.co/2toINF/X-VLA-Pt/tree/c1c4a64a7e03ac5b95c468bf1578f3d03651b53b)

```bash
xvla_workspace="$(pwd -P)"
xvla_python="$xvla_workspace/envs/xvla/bin/python"
xvla_downloader="$xvla_workspace/code/scripts/download_xvla_model.py"
"$xvla_python" -I -B "$xvla_downloader" --workspace "$xvla_workspace" --dry-run &&
  "$xvla_python" -I -B "$xvla_downloader" --workspace "$xvla_workspace" --download &&
  "$xvla_python" -I -B "$xvla_downloader" --workspace "$xvla_workspace" --verify
```

`--dry-run` 显示文件、路径和磁盘余量。`--download` 匿名串行下载，校验每个文件后才将其移入 `models/X-VLA-Pt/`。`--verify` 离线核对目录、字节数、SHA256 和选定配置字段。规划和离线验证只读。`--download` 中断后运行同一命令即可复用已验真的文件，Hugging Face 下载器会在服务端支持时续传未完成的文件。整个过程只读取模型源码的字节，不导入模型、不执行源码、不占用 GPU。

完整文件共 **3,521,716,119 字节（3.28 GiB）**。首次下载需要至少 **3.78 GiB** 可用空间，含 512 MiB 余量。重跑时按尚未验真的文件全尺寸保守核算，以便服务端无法续传时仍有足够空间。确认文件系统余量和用户配额均充足。模型目录与下载缓存应位于同一文件系统，以原子重命名发布校验通过的文件，避免保留第二份完整权重。

下载暂存、独立 HOME、HF 和 Xet 缓存均在 `cache/xvla/model-download/`。临时文件在 `tmp/xvla/model-download/`，每次下载的验真结果在 `logs/xvla/model-download/run.*.log`。Xet 加速关闭，下载进程使用匿名 HTTP。模型、缓存和原始日志由 Git 忽略。模型目录仅存放固定清单中的文件。将其他文件放到独立目录。验收依据见 [DEPLOY-01A 实验记录](docs/deploy-01a.md)。

## 13. X-VLA-Pt 单卡离线推理

在已授权的 Linux 科研工作空间根目录运行。`--dry-run` 核验独立环境、固定源码与全部 13 个模型文件，不触碰 CUDA。实际运行必须输入已获授权的完整 RTX 4090 UUID。如果调用环境已有 `CUDA_VISIBLE_DEVICES` 限制，脚本只接受其中明确列出的 UUID，不会扩大可见范围。

```bash
xvla_workspace="$(pwd -P)"
xvla_python="$xvla_workspace/envs/xvla/bin/python"
xvla_smoke="$xvla_workspace/code/scripts/run_xvla_smoke.py"
"$xvla_python" -I -B "$xvla_smoke" --workspace "$xvla_workspace" --dry-run &&
  read -r -p "输入已授权的 GPU UUID " xvla_gpu_uuid &&
  "$xvla_python" -I -B "$xvla_smoke" --workspace "$xvla_workspace" --run --gpu-uuid "$xvla_gpu_uuid"
```

执行前检查选定 GPU 的进程、利用率和空闲显存，默认要求至少 8 GiB 空闲。离线加载本地模型，以 FP32 执行一次首次推理、一次预热和一次预热后推理。失败时直接退出，不切换 GPU 或精度。全部参数见 [实验配置](configs/xvla/smoke-inference.json)。

输入、三次原始动作及转换结果、机器可读 `report.json` 和 `run.log` 保存在 Git 忽略的 `experiments/DEPLOY-01B/` 下。验收依据见 [DEPLOY-01B 实验记录](docs/deploy-01b.md)。人工输入用于验证运行链路。

## 14. RoboDojo 仿真环境只读预检

使用已验收策略环境的 Python 运行标准库预检工具。通过参数传入明确授权的**仿真环境**绝对前缀和已有源码或资产的实际目录。两套环境保持独立。预检只读取指定元数据，不执行目标环境的 Python，不启动 Kit、CUDA、Vulkan、Docker 或策略服务。

```bash
eval_workspace="$(pwd -P)"
read -r -p "输入已授权的仿真环境绝对前缀 " robodojo_prefix
"$eval_workspace/envs/xvla/bin/python" -I -S -B \
  "$eval_workspace/code/scripts/check_robodojo_environment.py" \
  --workspace "$eval_workspace" --env-prefix "$robodojo_prefix" \
  --xpolicylab-source "$eval_workspace/repos/XPolicyLab" --json
```

已有获准目录可分别附加 `--isaaclab-source`、`--curobo-source`、`--isaac-sim-root`、`--assets-root`、`--isaac-assets-root` 和 `--cache-root`。目录存在、包版本匹配和来源匹配是独立证据。脚本退出 0 表示报告已生成，兼容性以逐项状态为准。固定依赖、服务器执行细节及接入限制见 [EVAL-01A 设计](docs/eval-01a.md)。

## 15. XPolicyLab 纯 CPU 策略通信验证

EVAL-01B 已通过服务器正式验收。获准复跑时，在已同步代码的科研工作空间根目录运行。脚本使用已验收的策略 Python 环境和固定 XPolicyLab checkout，启动有界的本机 Mock 客户端和服务端，记录并清理本次子进程。

```bash
eval_workspace="$(pwd -P)"
CUDA_VISIBLE_DEVICES="" "$eval_workspace/envs/xvla/bin/python" -I -B \
  "$eval_workspace/code/scripts/check_xpolicylab_ws.py" --workspace "$eval_workspace"
```

监听仅限 `127.0.0.1` 和内核分配的临时端口。报告和日志位于 Git 忽略的 `experiments/EVAL-01B/`。协议检查使用人工观测和确定性 Mock 动作。[实验说明、故障修复与复验记录](docs/eval-01b.md)

### EVAL-01C 真实 X-VLA 策略通信

`scripts/check_xvla_policy_ws.py` 提供只读预检和获准后执行的单卡对照入口。用同一个本地 X-VLA 实例对比直接调用与官方 WebSocket 调用。预检与实际运行命令、资源边界和判定标准见 [EVAL-01C-01](docs/eval-01c-01.md)。
