# EVAL-01B 策略通信链路验证

## 固定版本和调用顺序

RoboDojo 固定为 `a2bf7a7e640eea2d9df9e8d8b967c809d079ad13`，XPolicyLab 固定为 `e17e8b0934d193374a1aa16d90c9f0c64ca46d2e`。RoboDojo 在构建 `WsModelClient` 时建立连接并进行 HELLO/ACK 握手。环境重置和 X-VLA 的评测循环各调用一次无参数 `reset()`，然后依次更新观测并获取动作，执行块内动作期间还可能更新观测。单环境调用 `update_obs(obs)` 和 `get_action()`。批量调用 `update_obs_batch(obs_list)` 和 `get_action_batch(obs=env_idx_list)`，接收与索引顺序一致的动作块列表。[RoboDojo EvalEnv](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/a2bf7a7e640eea2d9df9e8d8b967c809d079ad13/src/eval_client/eval_env.py) · [X-VLA 评测循环](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/X_VLA/deploy.py)

`prepare_case` 与 `trial_end` 是固定协议提供的生命周期请求，在本次单独覆盖。服务端分别转发给 `prepare_case(case_meta)` 和 `on_trial_end(result)`，关联当前 case 或 trial 标识。正式通信由官方 `PolicyServer`、`PolicyServerConfig`、`WsModelClient` 和 MsgPack/NumPy codec 完成。[官方服务端](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/client_server/ws/model_server.py) · [官方客户端](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/client_server/ws/model_client.py)

## 观测和动作

- 观测使用 `data_format_version=v1.0`、整数 `env_idx`、`vision.cam_high.color`、双臂 `state`、历史 `action`、英文 `instruction`、任务说明和采集频率。图片为确定性 `uint8` RGB，分别以原始数组和官方带 RGB 标记的 JPEG 发送。Mock 校验解码后的通道、形状、颜色误差、状态和元数据。[RoboDojo 观测构造](https://github.com/RoboDojo-Benchmark/RoboDojo/blob/a2bf7a7e640eea2d9df9e8d8b967c809d079ad13/env/observation_manager/obs_manager.py) · [XPolicyLab 图像处理](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/utils/process_data.py)
- 每个环境产生确定性的 `30 × 20` EE6D 原始动作。固定适配器的两个纯 NumPy 转换函数从已校验的源码读取并运行，避免导入含模型类的适配器模块。客户端核对每步左右臂的 pose `(7,)` 和夹爪 `(1,)` FP32 数组、平移与夹爪数值、左右臂的 `wxyz` 四元数。批顺序 `[7, 2]` 和只剩环境 `[2]` 的下一批分别核验。客户端收到的值和服务端发出的值使用官方 codec 比对摘要。[官方动作转换](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/X_VLA/model.py)

## 超时、重放与进程边界

1. 连接超时用测试自己拥有的不响应握手的 `127.0.0.1` 临时监听器验证。错误请求检查缺少观测以及用同一请求 ID 发送不同内容时的官方 `invalid_frame` 错误。
2. 相同请求 ID 和内容在同一连接重放一次，再主动断开本次客户端的传输。官方客户端重连后再次重放，核对服务端实例一致、缓存回复一致、Mock 动作只执行一次。
3. 正常关闭通过官方协议完成。父进程验证客户端线程、两个自有子进程和临时监听均已退出。超时仅清理父进程启动的子进程。服务端显式绑定 `127.0.0.1:0`，实验串行发请求，最多接受 32 个协议帧。配置为启动最多 12 秒、客户端最多 15 秒、总体截止 32 秒，截止后另有有界的子进程清理。

服务端保留官方 `PolicyServer(model, config)` 构造接口，Mock 仅提供模型钩子。后续替换为真实 X-VLA 必须另行授权。两个 worker 的 GPU 可见集为空，程序检查运行期间没有导入 PyTorch、Isaac Sim 或 cuRobo 等运行时。HOME、XDG、HF 缓存和临时目录均为项目内的本次运行目录。服务端与客户端记录、超时和清理结果保存在 `experiments/EVAL-01B/<run-id>/report.json` 及同目录日志。公开仓库保留代码、配置和非敏感结论。

服务器测试待另外授权。EVAL-01A 的现场结论见 [只读调查验收](eval-01a.md#服务器只读调查验收)。执行命令见 [README](../README.md#15-xpolicylab-纯-cpu-策略通信验证)。

## 本地实测

使用 Windows 临时夹具、固定 XPolicyLab 源码和 WebSockets 15.0.1 完成了真正的回环通信。共处理 **23 帧**，验证了 5 条观测和 4 次动作返回的客户端与服务端摘要一致。3 条原始 RGB 观测逐像素一致，2 条 JPEG 观测最大误差为 1。连接停滞按预期超时，两类错误请求返回 `invalid_frame`。客户端观察到异常断开码 1006 后重新握手。同一请求在两次连接上的重放均返回缓存结果，服务端只执行一次。两个子进程正常退出，并通过本机独占重绑定检查确认临时端口已释放。此为本地 CPU 通信验收。
