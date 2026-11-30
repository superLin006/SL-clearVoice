# NVIDIA 模型来源

上游为 NVIDIA Corporation 发布的 se_der_sb_16k_small。上游 .nemo 校验如下。

2490b0a61abc0f24298708cebd941fb1bb71b5bb240d0bda073c244dc965512f

本包使用衍生的半量配对微调 T32，更新 GroupNorm 仿射参数和输出投影，固定为第一次采样的时间条件，等价改写 GroupNorm 后编译为 FP16。模型逻辑输入为 1×2×256×32，实际帧数由运行器校验。模型及衍生文件的授权沿用 CC BY-NC-SA 4.0。

- [上游 NVIDIA 模型卡](https://huggingface.co/nvidia/se_der_sb_16k_small)
- [CC BY-NC-SA 4.0 文本](https://creativecommons.org/licenses/by-nc-sa/4.0/)

本包模型校验值和分窗配置见 models/nvidia-t32-model.json。试交付验收信息见 VALIDATION.md。
