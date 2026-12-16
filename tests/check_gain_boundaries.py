"""Check stage dumps for gain steps without counting the input waveform's slope."""
import argparse
from pathlib import Path
import wave

import numpy as np


def read_frames(path):
    with wave.open(str(path), "rb") as wav:
        if (wav.getframerate(), wav.getnchannels(), wav.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"{path} must be mono 16 kHz PCM16")
        samples = np.frombuffer(wav.readframes(wav.getnframes()), dtype="<i2")
    if samples.size <= 256:
        raise ValueError(f"{path} needs at least one 256-sample boundary")
    return samples.astype(np.float64)


def gain_steps(x, y, *, limiter):
    if x.shape != y.shape:
        raise ValueError("Stage lengths differ")
    a, b = x[255:-1:256], x[256::256]
    c, d = y[255:-1:256], y[256::256]
    # With a continuous gain, c = g*a and d = g*b. The cross product
    # cancels g and normalizing by the larger input avoids division by zero.
    scale = np.maximum(abs(a), abs(b))
    valid = scale > 0
    if limiter:
        # The soft knee breaks the linear gain relation above 0.72.
        valid &= np.maximum(abs(c), abs(d)) < 0.72 * 32767 - 1
    return np.abs(a * d - b * c)[valid] / scale[valid]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dumps", type=Path, nargs="+")
    args = parser.parse_args()
    agc, gate = [], []
    for folder in args.dumps:
        x = read_frames(folder / "08_post_ans.wav")
        y = read_frames(folder / "09_post_agc.wav")
        z = read_frames(folder / "10_smooth_gate.wav")
        agc.append(gain_steps(x, y, limiter=True))
        gate.append(gain_steps(y, z, limiter=False))

    failed = False
    for name, results in (("post-ANS AGC", agc), ("gate", gate)):
        steps = np.concatenate(results)
        if not steps.size:
            raise ValueError(f"No measurable boundaries for {name}")
        # Rounding at both endpoints can contribute up to two PCM units.
        print(f"{name}: checked={steps.size}, max={steps.max():.2f} LSB, "
              f">2={np.sum(steps > 2)}, >100={np.sum(steps > 100)}")
        failed |= bool(np.any(steps > 2))
    if failed:
        raise SystemExit("Discontinuous gain at frame boundary")


if __name__ == "__main__":
    main()
