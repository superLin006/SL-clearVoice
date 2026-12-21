# 2026-12-21 音质敏感调参回退复核

2026-12-16 的两个修复提交 `2871917`（帧边界、弱双讲、首尾丢失）和 `6d9aa8f`
（播放恢复时清除旧增益）解决了吞帧、尾帧丢失、实时回传突发和回声漏放，但
`2871917` 同时改动了若干直接作用于增益和回声抑制的参数。本轮保留全部结构
修复，只把这些调参恢复为 `14c5511` 的取值，并逐项检查哪一项与弱语音回归
耦合。未改动 `linear_aec.c` 的泄漏、双讲步长和前景/背景滤波切换。

## 恢复的取值

| 位置（`p2p_dut_node.c`） | `2871917` | 本提交 |
| --- | ---: | ---: |
| 初始近端噪声底 `near_noise_energy` | 1e-8 | 1e-6 |
| 近端 WebRTC VAD 模式 | 1 | 2 |
| 降噪前 AGC 门限 `noise_gate_threshold` | 0.00008 | 0.0005 |
| 降噪后 AGC 门限 `noise_gate_threshold` | 0.0003 | 0.003 |
| 双讲期间 `res_aggressiveness` | 0.16（动态） | 1.25（常数） |

保留下来的 `2871917` 结构修复包括：VAD 按 160 点连续块送入、删除启动时
强制等待 15 帧、离线末帧补零与延迟补偿、阶段文件与输出对齐、实时 H64
按 16 ms 回传、三路录音共用触发帧与长度、AGC 峰值钳位衔接、扩展器/门控
逐点过渡、瞬态限幅器按高频衰减量混合，以及 `6d9aa8f` 的独立双讲保持计时器
和无本地语音时的频域增益清除。

## 为何保留 `onset_energy` 下限

`2871917` 把纯近端起始判定的能量下限从 8.0e-7 降到 2.0e-9。逐项回退测试
表明，只有这一项会使 `tests/check_speech_path.py` 的静音输入检查失败
（`Quiet speech was muted`，-66 dBFS 轻声被门控吃掉）。其余门限或 VAD
模式单独恢复为旧值都能通过回归，但整组一起退回（并恢复该下限）会失败。
因此本提交保留该下限为 `fmax(2.0e-9, near_noise_energy * 2.0)`。

## 本机验证

WSL x86_64 原生编译，DPDFNet2 CPU ONNX（`dpdfnet2.onnx` /
`dpdfnet2-cpu.onnx`），不接 NVIDIA、不接 RK3588。

- `tests/check_chain_replay.py`：PASS（帧数、元数据、节拍、错误路径）。
- `tests/check_frame_continuity.c`：PASS（峰值钳位、扩展器、限幅器）。
- `tests/check_live_pacing.py`：PASS（102 包，中位间隔 16.00 ms，三路各 16000 点）。
- `tests/check_nvidia_profile.py`：PASS（T16/T32、窗口与错误选项）。
- `tests/check_speech_path.py`：PASS。近端双讲相关 0.92 → 0.82，提前播放
  对照 0.79 → 0.78；轻声、开头 224 ms、尾音和纯回声抑制断言仍通过。
- 16 秒 `meeting_1`（第 14 至 30 秒）回放：与 `6d9aa8f` 输出相关 0.998，
  RMS 差 -43.6 dBFS；3 轮交替计时 avg 3.94 → 4.03 ms/16ms（噪声范围）。
  `check_residual_hiss.py` 的 DPDFNet2 频谱后处理已在 `78b448e` 的
  `wip/postfilter-20261216` 分支保存，本提交不启用。

## 仍待验证

根因和回归均在本机合成/历史会议材料上完成；`docs/reviews/2026-12-16-speech-path.md`
已说明板端与真实房间双讲未测。本次改动仍需在 RK3588 上以真实双讲、
弱语音和噪声底场景复测后再作为最终默认值。

> **2026-12-21 后续：本回退经 RK3588 板端实测后被撤销。** `ba20a17` 在板上 DNSMOS 均值略降（OVRL 2.916 → 2.901）、双讲相关 0.92 → 0.82、性能无差异，见 [板端实测](2026-12-21-board-tuning-validation.md)。`2e4d04b` 已恢复 `6d9aa8f` 行为；本文件仅作历史记录。
