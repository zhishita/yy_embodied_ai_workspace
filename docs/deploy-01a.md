# DEPLOY-01A 基础模型下载与静态验收记录

## 固定版本与证据

- 模型仓库为 `2toINF/X-VLA-Pt`，revision 为 `c1c4a64a7e03ac5b95c468bf1578f3d03651b53b`。[官方文件目录](https://huggingface.co/2toINF/X-VLA-Pt/tree/c1c4a64a7e03ac5b95c468bf1578f3d03651b53b)
- 权重 `model.safetensors` 为 3,519,068,172 字节，SHA256 为 `433acffc992f457b1737d35ae20f81a895521f38eadaf03c736b6c0b0af1c93e`，与 Hub 固定 revision 的 LFS 对象元数据一致。
- 其余 12 个配置、Tokenizer、Processor 和源码文件按官方 Git blob ID 与字节数核对原始文件并计算 SHA256。[固定文件清单](../configs/xvla/model-xvla-pt.json)
- 配置核对覆盖 X-VLA 类型与架构、模型和处理器 `auto_map`、`ee6d` 动作模式、动作和域数量、Florence-2 类型、224 × 224 图像尺寸以及 Tokenizer 最大长度。源码文件作为静态字节处理。

## 本地验证与服务器验收

本地测试覆盖固定 revision 与匿名请求参数、离线规划、哈希和配置错误、磁盘预检、路径与凭据隔离，以及中断后复用已验证文件。

本地使用 `huggingface_hub 0.36.0` 匿名下载了 12 个小文件，逐一验证 SHA256 和配置字段。重跑命中已验证文件，无需再次请求。权重仅通过匿名 HEAD 核对固定 revision、字节数和 SHA256 元数据。完整权重的传输与本地字节验真留待服务器执行。

服务器验收待执行。记录代码提交、模型 revision、Hub 客户端版本、实际占用、下载日志位置和离线校验退出状态。模型目录需包含 13 个清单文件，且 `--verify` 完成逐文件校验并返回 0。运行环境路径与原始日志仅留在项目运行目录。执行方法见 [README](../README.md#12-下载并验证-x-vla-pt-基础模型)。
