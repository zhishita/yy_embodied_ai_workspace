# DEPLOY-01B 单卡离线推理记录

## 固定协议

- 模型采用已通过 SHA256 验收的 X-VLA-Pt，revision 为 `c1c4a64a7e03ac5b95c468bf1578f3d03651b53b`。[固定清单](../configs/xvla/model-xvla-pt.json)
- 使用固定 XPolicyLab 提交 `e17e8b0934d193374a1aa16d90c9f0c64ca46d2e` 导入的 `XVLA` 和 `XVLAProcessor`。仅加载本地文件，禁用动态代码加载。加载诊断在 CPU 阶段保存，任何缺失、额外、形状不符的键或加载错误都会中止执行。[适配器源码](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/X_VLA/model.py)
- 一张明确授权的 RTX 4090，FP32，batch size 1，domain 0，10 个去噪步，每次调用从同一固定种子开始。执行顺序为首次推理、一次预热、一次预热后推理。CPU 计算线程限制为 2，PyTorch 算子间线程限制为 1。[实验配置](../configs/xvla/smoke-inference.json)
- 单张确定性 RGB 图像由 Processor 补齐视图，掩码为 `[true, false, false]`。人工机器人状态由官方适配器从位置、`wxyz` 四元数和两侧夹爪值构造，两个 6D 旋转都检查正交性。
- 三次原始动作均要求形状 `[1, 30, 20]`、有限 FP32 数值，零起始的第 9、19 列位于 `[0, 1]`。官方转换后的每步动作包含双臂位置、单位四元数和对应夹爪概率。[动作空间源码](https://github.com/XPolicyLab/XPolicyLab/blob/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/X_VLA/xvla/models/action_hub.py)

## 计量与验收

- 模型加载计时覆盖权重读取与传入 CUDA。CUDA 初始化与 Processor 加载各自单独记录。异常检查和日志可能带来少量开销。完整性预检可能预热操作系统文件缓存。首次推理指进程内首次调用 `generate_actions`。
- CUDA 计时边界同步。PyTorch allocated 和 reserved 峰值在每阶段前重置，报告的是含常驻模型的阶段峰值。GPU 进程显存是阶段结束后的 `nvidia-smi` 快照。CPU 峰值 RSS 是截至各阶段的进程累计峰值。
- 每次实际运行单独保存 RGB 图像、输入状态与处理后的张量、三次原始和转换动作、配置、源码与模型版本、显存和 RSS、`run.log` 及 `report.json`。CUDA 不可用、资源冲突、加载异常、显存不足或缺少进程显存测量时报告失败。运行记录与授权 UUID 留在科研工作空间。
- 服务器验收需要 `report.json` 显示 `status=passed`，加载诊断无差异，参数 dtype 全部为 FP32，三个阶段的输出检查和资源记录完整。人工输入用于运行链路验收。

## 本地验证

已核对固定源码，并在临时 partial checkout 上验证版本检查及改动拒绝。使用实际固定提交的纯 CPU 状态和动作转换函数验证了人工输入与输出格式。自动测试覆盖设备可见范围、占用拒绝、加载诊断、动作校验和 CUDA 计时调用顺序。真实模型加载、GPU 推理和资源数值由用户在服务器上验收。

## 服务器验收

用户已确认固定 X-VLA-Pt 在单张 RTX 4090 上以 FP32 通过验收。模型参数量为 **879,482,456**，预热后单次推理约 **119.58 ms**。阶段结束时的 GPU 进程显存快照为 **3,988 MiB**。三次固定种子的动作输出一致。

人工动作序列内部连续，首个预测位置与人工输入初始状态相差较大。真实仿真仍需核验观测与动作的坐标系、左右臂映射、动作语义及任务执行效果。原始输入、输出和日志留在服务器工作空间。
