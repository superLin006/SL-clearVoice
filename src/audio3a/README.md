# Audio3A 整链构建与回放

整链默认使用半量 T32 H64、旁路末级 AGC、前级加入量 0%。需要 Python 3、目标架构的编译器、ONNX Runtime 与 RKNN 头文件和运行库，以及 AArch64 的 FFTW3f 静态库。本轮验证用 ONNX Runtime 1.24.4、RKNN Runtime 2.5.0 和驱动 0.9.8。

```sh
python3 scripts/board/build_audio3a.py out/rk3588-h64 \
  --cc /path/to/aarch64-linux-gnu-gcc --cpu-flags=-march=armv8-a \
  --ort-include /path/to/ort/include --ort-lib /path/to/aarch64/ort/lib \
  --rk3588-bundle --rknn-include /path/to/rknn/include --rknn-lib /path/to/aarch64/rknn/lib \
  --fftw-include /path/to/fftw/include --fftw-static /path/to/aarch64/libfftw3f.a
```

输入的 ONNX Runtime 和 RKNN 库分别以 `libonnxruntime.so`、`librknnrt.so` 名字提供。包内包含两个可执行文件、运行库、模型、启动脚本和许可。编译器、源码与二进制哈希写入 `BUILD.json`，文件校验写入 `RUNTIME_SHA256SUMS`。仓库模型 `nvidia-t32-paired-half.rknn` 安装到包内的 `models/nvidia-t32-spatial-norm.rknn`，两者 SHA256 相同。

在 RK3588 上进入包目录进行校验和回放。

```sh
sh scripts/replay_audio3a.sh "$PWD" --verify-only
sh scripts/run_g7_wpe_dpdfnet2_nvidia.sh --verify-only
sh scripts/replay_audio3a.sh "$PWD" /absolute/input.raw10ch.wav /absolute/output.wav --pace
```

`run_g7_wpe_dpdfnet2_nvidia.sh` 的实际启动会设置板载声卡、功放并替换音频进程。用 `--verify-only` 执行只读校验。在主机做回归时，只传原有 `--ort-include` 和 `--ort-lib` 即可构建 `p2p_dut_node`。DFNet3 / Sherpa 为独立可选后端。

## 两种处理顺序

离线回放不打开声卡：

```sh
sh scripts/board/replay_audio3a.sh /absolute/bundle input.raw10ch.wav output.wav --dump-stages /absolute/results
sh scripts/board/replay_audio3a.sh /absolute/bundle input.raw10ch.wav reverse.wav --denoise-after-nvidia --dump-stages /absolute/reverse
```

默认路径为 DPDFNet2 → AGC②/门 → NVIDIA → 输出。反序将 DPDF 移到 NVIDIA 输出线程，启用末级 AGC 时在它之前处理。`13_post_nvidia_ans.wav` 是反序新增节点。前级到 `07_transient_xover.wav` 必须逐样本相同。

两种顺序均以 PCM16 输出，单步推理、无高斯采样、dry=0。默认 `balanced` 为 H64，48 ms 交叠、136 ms 推进。用 `AUDIO3A_NVIDIA_PROFILE=quality` 可切到 H48，推进为 152 ms。两档使用同一半量 T32 模型。CPU 亲和性按 sysfs capacity 选择，也可用 `AUDIO3A_CPU_AFFINITY=1-4` 指定。

T16/T32 由 `--nvidia-frames 16|32` 显式选择，默认32，运行器会校验实际模型帧数。
`--nvidia-history-ms`、`--nvidia-overlap-ms` 可覆盖窗口裁剪；数值必须为8ms整数倍，
且历史与两倍交叠之和不超过模型窗口。模型文件名不再参与参数选择。

默认旁路 AGC③。加 `--post-nvidia-agc` 可开启，`--bypass-post-nvidia-agc` 可显式旁路。同一命令后出现的选项优先。

```sh
sh scripts/board/replay_audio3a.sh /absolute/bundle input.raw10ch.wav output.wav --pace
```

脚本未接入 v4。`scripts/v4_post.sh` 是离线参考；`scripts/board/v4_live_pcm.c` 是另一套实时后级，二者不能视为逐样本相同。

## 输入电平和计时

原始文件不改写。本轮T32算子验收用 prepare_meeting_inputs.py 生成已记录SHA的副本；步骤见[验收报告](../../docs/reviews/2026-11-27-t32-operator-validation.md)。此前顺序实验中，meeting_3、4 的派生测试用 `--mic-pregain 43.96` / `69.12`，只放大麦克风；原电平测试另记。不要覆盖 `data/raw`。

加 `--pace` 按 16 ms 节拍回放。`availability_p95_ms` 表示按输出样本索引计算的可用时间，不包含声卡或网络；DPDF/NeuralRES 的信号延迟还需对齐，不能视为声学端到端延迟。帧内 DSP 计时不含 NVIDIA 异步工作，整链吞吐要同时查看墙钟和 NVIDIA 日志。

离线输入按 256 样本帧处理；测试集均整帧。现有 DPDF 流程没有单独冲洗/补偿内部延迟，文件尾部需在评测中明确。比较应对齐并裁成相同有效区间，不能把填补的零参与评分。

## 两套入口的 NVIDIA 参数不同

仓库里有两套可用的实时入口，NVIDIA 阶段的窗口参数不一样。它们各自都经过板测，
但速度和质量不能放在一起排名——比较时必须注明用的是哪一套。

| 入口 | frames | history | overlap | 窗口 | 每块推进 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `scripts/board/run_live_pcm.sh`（T32 档） | 32 | 48 ms | **72 ms** | 248 ms | 128 ms |
| `scripts/board/run_live_pcm.sh`（T16 档） | 16 | 32 ms | 8 ms | 120 ms | 80 ms |
| `run_g7`（`balanced`，默认） | 32 | 64 ms | **48 ms** | 248 ms | 136 ms |
| `run_g7`（`quality`） | 32 | 48 ms | **48 ms** | 248 ms | 152 ms |

`run_g7` 的档位由环境变量 `AUDIO3A_NVIDIA_PROFILE` 选择，默认 `balanced`；
`quality` 用更短的 history 换更长推进。overlap 两档都是 48 ms。

推进 = (窗口 − history − overlap)，按 16 kHz / hop 128 计算。

历史上 50 步参考、早期 T32 对照用的是 `scripts/board` 那套 72 ms 交叠；H64 整链
复核用的是 `run_g7` 的 48 ms 交叠。两批数据的延迟和音质基线不同。

## 回归

本地原生构建可验证线程归属、前级一致、帧数和错误处理：

```sh
python tests/check_chain_replay.py /path/to/native/bin/p2p_dut_node --model models/dpdfnet/dpdfnet2-cpu.onnx
```

该检查用恒等管道替代 NVIDIA，不评价 NVIDIA 效果和速度；质量和 NPU 性能另用板端实测。

本轮验收固定原始DPDF模型 dpdfnet2.onnx（ce35d602…487a9），默认回放脚本使用此文件。AUDIO3A_DPDF_MODEL=/absolute/other.onnx 可显式选择其他图，性能与音质需另验。默认 H64 整链结果见 [2026-11-30 复核](../../docs/reviews/2026-11-30-h64-realtime.md)。
