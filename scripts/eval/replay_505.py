#!/usr/bin/env python3
"""Paired raw-only meeting replay. The single-mic extracts and old clean files are never inputs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import soundfile as sf

MODES = {"default": [], "post": ["--post-nvidia-dpdfnet"], "full": ["--dev2-v14"]}
RATE = 16000
FRAME = 640  # 40 ms


def inventory(root):
    seen = set()
    for path in sorted(root.rglob("*raw10ch.wav")):
        info = sf.info(path)
        if (info.samplerate, info.channels, info.subtype) != (RATE, 10, "PCM_16"):
            raise ValueError(f"Unexpected input format: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        yield path, digest, info.frames


def replay(args, path, key, modes):
    for name, options in modes.items():
        dst = args.out / name / key
        dst.mkdir(parents=True, exist_ok=False)
        cmd = [args.binary, "--mic-channels", "10", "--ref-channel", "8", "--mic-pregain", "1",
               "--wpe", "--wpe-taps", "8", "--wpe-delay", "3", "--no-dereverb",
               "--ans", "dpdfnet", "--dpdfnet-model", args.model, "--nvidia",
               "--nvidia-bin", args.worker, "--nvidia-rknn", args.rknn,
               "--nvidia-history-ms", "64", "--nvidia-overlap-ms", "48",
               "--bypass-post-nvidia-agc", "--offline-wav", path, dst / "out.wav",
               "--dump-stages", dst, *options]
        with (dst / "report").open("w") as log:
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)


def bands(x):
    frames = x[:len(x) // FRAME * FRAME].reshape(-1, FRAME)
    power = np.abs(np.fft.rfft(frames * np.hanning(FRAME))) ** 2
    power *= 2 / (FRAME * np.sum(np.hanning(FRAME) ** 2))
    # 25 Hz bins. Mask selection excludes digital silence.
    return power[:, 12:128].sum(axis=1), power[:, 140:312].sum(axis=1)


def compare(a, b):
    """Compare aligned stages at a common midband level. No clean reference is assumed."""
    lo, hi = bands(a[16000:-8000])
    mid, high = bands(b[16000:-8000])
    active = lo > 10 ** (-40 / 10)
    if not active.any() or mid[active].sum() == 0:
        return None
    scale = lo[active].sum() / mid[active].sum()
    floor = 1e-16  # numeric guard only, not an estimated noise floor

    def db(ratio):
        return float(10 * np.log10(max(float(ratio), floor)))

    def hf(mask):
        if not np.any(mask) or hi[mask].sum() == 0 or high[mask].sum() == 0:
            return None
        return db(scale * high[mask].sum() / hi[mask].sum())

    # A loud sibilant also has HF energy. Exclude the brightest frames in
    # the secondary measurement, while retaining them in the full-band check.
    voiced = active & (hi < lo * 0.01) & (hi > 1e-9)
    lost = active & (mid * scale < lo * 10 ** (-12 / 10))
    return dict(match_db=db(scale), hf_active_db=hf(active), hf_low_ratio_db=hf(voiced),
                active_frames=int(active.sum()), low_ratio_frames=int(voiced.sum()),
                drop12_frames=int(lost.sum()), muted_frames=int((active & (mid == 0)).sum()))


def compare_protection(before, baseline, candidate):
    """All masks and the reference level come from the same pre-polish speech.
    These are spectral proxies. Quiet frames can still contain real speech.
    """
    def powers(x):
        return bands(x[RATE:-RATE // 2])

    lo, hi = powers(before)
    active = lo > 1e-4
    if not np.any(active):
        return None

    def matched(x):
        mid, high = powers(x)
        scale = lo[active].sum() / max(mid[active].sum(), 1e-16)
        return mid * scale, high * scale

    old, old_hi = matched(baseline)
    new, new_hi = matched(candidate)
    lost = active & (old < lo * 10 ** -1.2)
    lost_now = active & (new < lo * 10 ** -1.2)
    quiet = (lo < 1e-6) & (hi < 1e-6)
    faint_hf = active & (hi > 1e-9) & (hi < 0.01 * lo)
    bright = (hi > 1e-5) & (hi > 0.1 * lo)
    weak = (lo > 1e-5) & (lo <= 1e-4)

    def change(mask, a, b):
        x, y = a[mask].sum(), b[mask].sum()
        return float(10 * np.log10(y/x)) if x > 0 and y > 0 else None

    return dict(recovered=int((lost & ~lost_now).sum()), new_drops=int((lost_now & ~lost).sum()),
                weak_mid_db=change(weak, old, new), quiet_mid_db=change(quiet, old, new),
                quiet_hf_db=change(quiet, old_hi, new_hi), faint_hf_db=change(faint_hf, old_hi, new_hi),
                bright_hf_db=change(bright, old_hi, new_hi))


def raw_quiet_mask(pcm):
    """Use five consecutive low-energy raw windows. A waveform average of
    the eight channels can cancel even a prominent fricative. Average the
    eight powers instead. This is a noise proxy, not a speech annotation.
    """
    raw = pcm[RATE:-RATE // 2, :8]
    power = np.mean([sum(bands(mic / 32768.0)) for mic in raw.T], axis=0)
    if len(power) < 5:
        return None
    quiet = np.convolve((power >= 1e-5).astype(int), np.ones(5), mode="same") == 0
    quiet[:2] = quiet[-2:] = False
    return quiet


def quiet_intervals(pcm, baseline, candidate, quiet=None):
    if quiet is None:
        quiet = raw_quiet_mask(pcm)
    if quiet is None:
        return None
    a, b = bands(baseline[RATE:-RATE // 2])
    c, d = bands(candidate[RATE:-RATE // 2])
    active = a > 1e-4
    if not quiet.any() or not active.any() or c[active].sum() == 0:
        return None
    scale = a[active].sum() / c[active].sum()
    return dict(frames=int(quiet.sum()), old_mid=float(a[quiet].sum()), new_mid=float(scale*c[quiet].sum()),
                old_high=float(b[quiet].sum()), new_high=float(scale*d[quiet].sum()))


def estimate_post_limit(before, after, db):
    """Replay CEVA's full-band blend from aligned stage dumps.

    The inverse STFT and overlap-add are linear. Already rounded PCM16
    stages introduce a rounding error, and clipped stages are unsuitable.
    """
    if any(np.any((v <= -1) | (v >= 32767 / 32768)) for v in (before, after)):
        raise ValueError("Clipped stage, rerun the C implementation for this limit")
    weight = 10 ** (-db / 20)
    return np.rint((before * weight + after * (1 - weight)) * 32768) / 32768


def evaluate(root, key, count, session, raw, modes=MODES, post_limits=()):
    def read(mode, stage="out.wav"):
        path = root / mode / key / stage
        x, rate = sf.read(path)
        if rate != RATE or x.shape != (count,) or not np.isfinite(x).all():
            raise ValueError(f"Bad duration or format: {path}")
        return x

    pcm, _ = sf.read(raw, dtype="int16")
    mean = pcm[:, :8].mean(axis=1).astype("int16") / 32768.
    for mode in modes:
        np.testing.assert_array_equal(mean, read(mode, "00_raw_input_avg.wav"))
        np.testing.assert_array_equal(mean, read(mode, "01_pregain_avg.wav"))
    signals = {k: read(k) for k in modes}
    signals["front"] = read("full", "14_pre_polish.wav")
    for mode in modes.keys() - {"default"}:
        np.testing.assert_array_equal(signals[mode], read(mode, "13_post_nvidia_ans.wav"))
        np.testing.assert_array_equal(signals[mode], read(mode, "12_final_output.wav"))
    # Equal input samples at ODE, independent of how much silence was flushed at EOF.
    np.testing.assert_array_equal(read("default", "10_smooth_gate.wav"), read("post", "10_smooth_gate.wav"))
    if "improved" in modes:
        np.testing.assert_array_equal(read("post", "10_smooth_gate.wav"), read("improved", "10_smooth_gate.wav"))
    for mode in modes.keys() & {"distant", "array", "first_limit"}:
        np.testing.assert_array_equal(read("post", "07_transient_xover.wav"), read(mode, "07_transient_xover.wav"))
    for mode in ("post", "first_limit"):
        if mode not in modes or not post_limits:
            continue
        before = read(mode, "14_pre_polish.wav")
        for db in post_limits:
            signals[f"{mode}_estimate_{db}dB"] = estimate_post_limit(before, signals[mode], db)
    results = {}
    quiet = None
    for k, x in signals.items():
        row = dict(clips=int(np.sum((x >= 32767 / 32768) | (x <= -1))),
                   rms_dbfs=float(10 * np.log10(np.mean(x * x) + 1e-16)))
        if session is not None:
            from audio_metrics import score
            row["dnsmos"] = score(x[RATE:-8000], session)
        if k != "default":
            row["vs_default"] = compare(signals["default"], x)
        if k == "full":
            row["vs_pre_polish"] = compare(signals["front"], x)
        if k in ("improved", "distant", "array", "first_limit") or "_estimate_" in k:
            row["vs_post"] = compare_protection(signals["default"], signals["post"], x)
            if quiet is None:
                quiet = raw_quiet_mask(pcm)
            row["raw_quiet"] = quiet_intervals(pcm, signals["post"], x, quiet)
        results[k] = row
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--binary", type=Path)
    p.add_argument("--model", type=Path, default=Path("models/dpdfnet/dpdfnet2.onnx"))
    p.add_argument("--worker", type=Path)
    p.add_argument("--rknn", type=Path, default=Path("models/rknn/live/nvidia-t32-paired-half.rknn"))
    p.add_argument("--score-only", action="store_true", help="reuse the existing stage directories")
    p.add_argument("--dnsmos", action="store_true")
    p.add_argument("--protect-weak-speech", action="store_true", help="include adaptive second pass")
    p.add_argument("--protect-distant-speech", action="store_true", help="include near-only first pass and adaptive second pass")
    p.add_argument("--protect-array-speech", action="store_true", help="include eight-mic adaptive recovery")
    p.add_argument("--dpdfnet-attn-limit-db", type=float, help="add a fixed first pass with normal second pass")
    p.add_argument("--estimate-post-limit-db", nargs="+", type=float, default=[],
                   help="estimate second-pass blends on saved B and optional fixed-first-pass stages")
    args = p.parse_args()
    values = [*args.estimate_post_limit_db]
    if args.dpdfnet_attn_limit_db is not None:
        values.append(args.dpdfnet_attn_limit_db)
    if any(not np.isfinite(db) or db < 0 for db in values):
        p.error("comparison limits must be finite nonnegative dB values")
    modes = dict(MODES)
    if args.protect_weak_speech:
        modes["improved"] = ["--protect-weak-speech"]
    if args.protect_distant_speech:
        modes["distant"] = ["--protect-distant-speech"]
    if args.protect_array_speech:
        modes["array"] = ["--protect-array-speech"]
    if args.dpdfnet_attn_limit_db is not None:
        modes["first_limit"] = ["--post-nvidia-dpdfnet", "--dpdfnet-attn-limit-db", str(args.dpdfnet_attn_limit_db)]
    if not args.score_only and not (args.binary and args.worker):
        p.error("pass --binary and --worker for replay")
    inputs = list(inventory(args.raw))
    if not inputs:
        p.error("no *raw10ch.wav recordings")
    sess = None
    if args.dnsmos:
        from audio_metrics import session
        sess = session()
    report = {}
    for i, (path, digest, count) in enumerate(inputs, 1):
        key = f"{i:02}"
        if not args.score_only:
            replay(args, path, key, modes)
        if "first_limit" in modes:
            log = (args.out / "first_limit" / key / "report").read_text(errors="replace")
            if f"First DPDFNet2 full-band limit {args.dpdfnet_attn_limit_db:.2f} dB" not in log:
                raise ValueError(f"{key}: first-pass dB setting differs from replay log")
        results = evaluate(args.out, key, count, sess, path, modes, args.estimate_post_limit_db)
        if "first_limit" in modes:
            results["first_limit"]["first_limit_db"] = args.dpdfnet_attn_limit_db
        report[key] = dict(input=str(path.relative_to(args.raw)), sha256=digest, samples=count, results=results)
        print(key, path.name, count, flush=True)
    (args.out / "paired.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
