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

离线回放每帧处理 256 个采样点。末帧不足时补零，继续送入静音直到输出覆盖原始时长，再去掉链路启动延迟。默认 WPE、AEC/RES 和 DPDFNet2 路径共补偿 1472 个采样点（92 ms），其中 WPE 和 RES 各占 256 点，DPDFNet2 占 960 点。输出 WAV 与输入等长。更换模型或启用其他可选后端后，要重新测量信号延迟。

阶段文件 `00` 至 `10` 保留流式处理时的帧边界，便于检查每 256 点的增益连续性。`11` 至 `13` 按各自已有的延迟对齐。使用 `--denoise-after-nvidia` 时，`11` 只扣除前端延迟。对比旧版文件时，先按实际信号对齐。

加 `--pace` 后，每 16 ms 输入一帧。日志中的 `output_samples` 只计算写入最终 WAV 的样本。`availability_p95_ms` 以每个输出块中首个写入样本在原音频中的时间为基准，包含已补偿的算法延迟和异步处理等待，不含声卡和网络。旧版计时使用未裁剪的输出索引，两批结果应分别比较。DSP 每帧耗时仍单独统计。

实时 H64 通路把模型分批返回的音频拆成 256 点的包，按单调时钟每 16 ms 回传一包。`--record-sec` 启用后，原始音、回声消除输出和最终输出使用同一个触发帧和录音长度。录满后继续通话，只有加上 `--record-exit` 才会退出。实时文件保留实际链路延迟，硬件采集开始时仍有 6 帧预热。

回归方法及测试范围见[语音链路复核](../../docs/reviews/2026-12-16-speech-path.md)。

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

在仓库根目录检查 AGC、扩展器和瞬态限幅器的跨帧连续性。第二条测试使用默认顺序回放时通过 `--dump-stages` 保存的目录，可传多段录音。判据见[帧边界排查记录](../../docs/reviews/2026-12-12-frame-continuity.md)。

```sh
cc -std=c11 -O2 -Isrc/audio3a/include tests/check_frame_continuity.c \
  src/audio3a/src/adaptive_agc.c src/audio3a/src/transient_crossover.c -lm -o /tmp/check_frame_continuity
/tmp/check_frame_continuity
python tests/check_gain_boundaries.py /path/to/stages
```

本地原生构建可验证线程归属、前级一致、帧数和错误处理：

```sh
python tests/check_chain_replay.py /path/to/native/bin/p2p_dut_node --model models/dpdfnet/dpdfnet2-cpu.onnx
```

该检查用恒等管道替代 NVIDIA，不评价 NVIDIA 效果和速度；质量和 NPU 性能另用板端实测。

本轮验收固定原始DPDF模型 dpdfnet2.onnx（ce35d602…487a9），默认回放脚本使用此文件。AUDIO3A_DPDF_MODEL=/absolute/other.onnx 可显式选择其他图，性能与音质需另验。默认 H64 整链结果见 [2026-11-30 复核](../../docs/reviews/2026-11-30-h64-realtime.md)。

## Audio3A dev2 的可选八麦实验

参考 [505 原录对照与限制](../../docs/reviews/2026-12-23-dev2-505.md)。现有默认 H64 保持不变。以下命令在构建好的 RK3588 包中执行，使用相同原始录音。不要给已经写入前增益的 505 文件重复加增益。

~~~sh
sh scripts/replay_audio3a.sh "$PWD" input.raw10ch.wav A.wav
sh scripts/replay_audio3a.sh "$PWD" input.raw10ch.wav B.wav --post-nvidia-dpdfnet
sh scripts/replay_audio3a.sh "$PWD" input.raw10ch.wav C.wav --dev2-v14 --dump-stages /tmp/v14
~~~

- `--post-nvidia-dpdfnet` 保留前级 DPDFNet2，在 NVIDIA 和可选末级 AGC 后再运行一次。与 `--denoise-after-nvidia` 互斥。不能共用前级状态。`--post-dpdfnet-atten-db 12` 可在后级混入时间对齐的输入谱，低频权重 −4 dB，高频权重 −12 dB，2 kHz 附近平滑过渡。默认 0 关闭回混。
- `--dev2-mvdr-wpe` 只改变空间前端。要求八麦阵列，不与单麦选择、旧空间去混响或禁用 WPE 同用。此模式下 03 保存波束输出，04 保存单通道 WPE 输出。
- `--dev2-v14` 在以上空间前端基础上启用 v14 整套增益及双 DPDFNet2，要求 T32。后加 `--no-post-nvidia-dpdfnet` 可以关闭第二次降噪。实时采集对匹配的新麦使用 10 倍前增益，可显式传 `--mic-pregain` 覆盖。离线默认 1 倍。
- 同时使用 AEC、WPE 和 DPDFNet2 时，A/B/C 对应补偿 1472/2432/2688 点。11 为 ODE 输出，14 为进入第二次降噪前的信号，13 为其结果，12 为最终输出。11–14 均按原始时间对齐。
- 主机测试可执行 `python tests/check_dev2.py BIN --model models/dpdfnet/dpdfnet2.onnx` 和 `python tests/check_live_pacing.py BIN --model models/dpdfnet/dpdfnet2.onnx --dev2-v14`。在具有对应架构的 worker、模型和运行库的环境中，按 `python scripts/eval/replay_505.py RAW_DIR NEW_DIR --binary BIN --worker WORKER --model DPDF_ONNX --rknn T32_RKNN --dnsmos` 批量回放。`--score-only` 复核既有分级文件。旧版处理音、单麦副本都不作为输入。

### 505 弱声试听

保留 B 的八麦 WPE、双 DPDFNet2 和 T32 H64。按下列命令选择保护范围，原有参数和默认入口仍可复现。两项均自动启用第二次降噪，不能与 v14、固定频带回混或只在 NVIDIA 后降噪混用。

```sh
sh scripts/replay_audio3a.sh "$PWD" input.raw10ch.wav post.wav --protect-weak-speech
sh scripts/replay_audio3a.sh "$PWD" input.raw10ch.wav distant.wav --protect-distant-speech
```

- `--protect-weak-speech` 只改第二次降噪。按相邻帧能量、谱峰和模型衰减量回混同一时刻的输入。辅音和微弱高频分别控制。
- `--protect-distant-speech` 同时保护第一次降噪。近端语音门打开且回放参考不活跃时，使用连续帧的带限自相关和能量判断是否需要少量回混。可能保留远处其他人说话、咳嗽等声音，需按场景试听。
- [实测与局限](../../docs/reviews/2026-12-23-505-speech.md)。给上述 `replay_505.py` 回放命令追加两个保护参数，可同时复现三个 B 组。复核本次 20 条固定数据用 `python tests/check_505_protection.py NEW_DIR`。其他数据请单独标注时间点。

### DPDFNet2 全频衰减限制和八麦尾音实验

[CEVA 的 ONNX 参考实现](https://github.com/ceva-ip/DPDFNet/blob/51c9d56cd92b051237b0ec9541ad39c7ab31050e/onnx_model/infer_dpdfnet_onnx.py#L151-L186)在模型外将增强谱与四跳前的输入谱混合。这里将同一公式移植到 C 流式链路，未改变默认启动参数。以下命令在构建好的包内执行。

```sh
# 原 B 的两级模型，只在第一级固定回混
sh scripts/replay_audio3a.sh "$PWD" input.wav first.wav --post-nvidia-dpdfnet --dpdfnet-attn-limit-db 12
# 只在第二级固定回混
sh scripts/replay_audio3a.sh "$PWD" input.wav second.wav --post-nvidia-dpdfnet --dpdfnet-post-attn-limit-db 12
# 八麦自适应实验，已包含两级保护
sh scripts/replay_audio3a.sh "$PWD" input.wav array.wav --protect-array-speech
```

两个全频开关可以同时使用。输入权重为 `10^(-dB/20)`，12 dB 约 25.1%，20 dB 为 10%。越大允许降噪越强，0 完整通过该级对齐输入，省略或 `inf` 关闭混合。回混无法保证每个频点的最终幅度。固定限制不检查讲话状态，安静时也会混回噪声。每一级只能选一种回混策略。

旧的 `--post-dpdfnet-atten-db` 仍为分频回混，低频固定 4 dB，参数指定高频，0 关闭。不要将它与全频新参数混淆。`--dfnet-atten-lim` 仅适用于另一套 DeepFilterNet3 后端。

`--protect-array-speech` 适用于开 AEC、多通道 WPE 和 `--no-dereverb` 的八麦平均融合，不能选择单麦或 MVDR。在 B+ 上按阵列信号一致性调整第一级回混上限，延长对弱尾音的保护，并保留第二级自适应降噪。该选项是实验配置。详见[回放对照](../../docs/reviews/2026-12-23-505-limits.md)。

复现时给上文的 `replay_505.py` 命令加 `--protect-distant-speech --protect-array-speech --dpdfnet-attn-limit-db 12 --estimate-post-limit-db 6 12 18 24`。前级修改需要重跑全部下游；末级固定回混可用已对齐的 14 和 13 级 PCM 做线性估算，结果键包含 `estimate`，有削波时拒绝估算。不同前级参数使用不同输出目录。
