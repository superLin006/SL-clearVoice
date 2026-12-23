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

## 可选二次 DPDFNet2 与 CEVA 全频衰减限制

默认 H64 参数不变。以下开关均为显式启用，用于对照实验：

```sh
# 启用独立 session 的二次 DPDFNet2
sh scripts/replay_audio3a.sh "$PWD" input.raw10ch.wav post.wav --post-nvidia-dpdfnet --dump-stages /tmp/post
# 第一级 / 第二级全频衰减限制（CEVA 语义：干声权重 = 10^(-dB/20)）
sh scripts/replay_audio3a.sh "$PWD" input.raw10ch.wav first.wav --post-nvidia-dpdfnet --dpdfnet-attn-limit-db 12
sh scripts/replay_audio3a.sh "$PWD" input.raw10ch.wav second.wav --post-nvidia-dpdfnet --dpdfnet-post-attn-limit-db 12
```

- `--post-nvidia-dpdfnet` 在 NVIDIA 和可选末级 AGC 后再运行一次独立 DPDFNet2 session（不与前级共享状态），与 `--denoise-after-nvidia` 互斥；可用 `--no-post-nvidia-dpdfnet` 显式关闭（不受参数顺序影响）。
- `--dpdfnet-attn-limit-db` 与 `--dpdfnet-post-attn-limit-db` 复用模型四跳输入谱历史对齐混合，权重为 `10^(-dB/20)`：`0` 表示 100% 干声直通，`inf` 或省略表示关闭回混（已移除易混淆的旧 `--post-dpdfnet-atten-db`）。
- 开启 AEC + WPE + DPDFNet2 时，默认离线补偿 1472 点，开启二次 DPDFNet2 后补偿 2432 点（额外 60 ms 算法延迟）。`14_pre_polish.wav` 记录进入二次降噪前的信号，`13_post_nvidia_ans.wav` 记录其输出，`11`–`14` 均按原始时间对齐。
- 主机回归测试：`python tests/check_post_dpdfnet.py BIN --model models/dpdfnet/dpdfnet2.onnx` 和 `python tests/check_live_pacing.py BIN --model models/dpdfnet/dpdfnet2.onnx --post-nvidia-dpdfnet`。板端 CPU 负载、延迟和长通话仍需真机验证。

### 505 弱声试听（B+ 两级保护）

保留 B 的八麦 WPE、双 DPDFNet2 和 T32 H64。按下列命令选择保护范围，原有参数和默认入口保持不变：

```sh
sh scripts/replay_audio3a.sh "$PWD" input.raw10ch.wav post.wav --protect-weak-speech
sh scripts/replay_audio3a.sh "$PWD" input.raw10ch.wav distant.wav --protect-distant-speech
```

- `--protect-weak-speech` 只改第二次降噪：按相邻帧能量、谱峰和模型衰减量回混同一时刻的输入，辅音和微弱高频分别控制。
- `--protect-distant-speech` 同时保护第一次降噪：近端语音门打开且回放参考不活跃时，使用连续帧的带限自相关和能量判断是否少量回混。
- 与全频固定限制开关、`--no-post-nvidia-dpdfnet` 及 `--denoise-after-nvidia` 互斥（不受参数顺序影响）。
- [实测与局限](../../docs/reviews/2026-12-23-505-speech.md)。**注意**：切换默认前仍需在非 505 的独立数据集及不同输入增益（±6 dB）下复核绝对阈值，并完成 RK3588 板端 CPU 负载与端到端实时延迟测量。

### 实验性：dev2 MVDR 与 v14 平滑链路（含审查修复）

以下开关仅供实验分支对照，暂不建议合入 `main`：

```sh
sh scripts/replay_audio3a.sh "$PWD" input.raw10ch.wav v14.wav --dev2-v14 --dump-stages /tmp/v14
```

- `--dev2-mvdr-wpe` 启用 35 mm 线阵 MVDR（槽位顺序 `1,0,3,2,5,4,7,6`）+ 单通道 WPE。**使用前须确认实际硬件麦阵几何与通道顺序，并注意远距弱声可能被学入噪声协方差 `rnn`。**
- `--dev2-v14` 在以上空间前端上启用平滑末级 AGC（`smooth_mode`）、DPDFNet2 前增益 2.5 倍、ODE 输入 3.2 倍与 `dry=0.07`，离线补偿 2688 点。
- 相对原 `codex/audio3a-bplus-505` 分支的审查修复：
  - 将 `b->playback` 远端播放侧带标志延后 4–5 帧（对齐 `NeuralRES` 16 ms + 首级 `DPDFNet2` 60 ms = 76 ms 延迟），避免停播后过早打开末级门限。
  - 修复 `nvidia_bridge_start` 错误路径上未释放 `b->playback` 的内存泄漏。
  - 修复 `--no-wpe`、`--dereverb`、`--no-post-nvidia-dpdfnet` 与 `--dev2-v14` 组合时的 CLI 参数顺序覆盖问题。
  - 修复 `adaptive_agc.c` 中 `comp_upward_knee_db <= -44 dBFS` 潜在除零/NaN，并修正 `adaptive_agc.h` 注释区间。
- 详见 [dev2 505 复核](../../docs/reviews/2026-12-23-dev2-505.md)。主机回归：`python tests/check_dev2.py BIN --model models/dpdfnet/dpdfnet2.onnx` 和 `python tests/check_live_pacing.py BIN --model models/dpdfnet/dpdfnet2.onnx --dev2-v14`。
