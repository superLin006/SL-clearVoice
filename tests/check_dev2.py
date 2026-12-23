"""Check dev2 profile dispatch and uncompromised EOF with a passthrough ODE worker."""
import argparse
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--echo-recording", type=Path,
                        help="60 s eight-mic recording with 30 s far-only followed by double-talk")
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        model = root / "placeholder.rknn"
        model.touch()
        worker = root / "pass-through"
        worker.write_text("#!/bin/sh\ncat\n")
        worker.chmod(0o755)
        base = [args.binary, "--mic-channels", "10", "--ref-channel", "8", "--wpe",
                "--no-dereverb", "--ans", "dpdfnet", "--dpdfnet-model", args.model,
                "--nvidia", "--nvidia-bin", worker, "--nvidia-rknn", model,
                "--bypass-post-nvidia-agc"]
        # Exercise a partial last hop in the middle of a real word.
        raw, sr = sf.read("data/raw/meeting_5.raw10ch.wav", start=972 * 256, frames=32173)
        assert sr == 16000 and raw.shape == (32173, 10)
        src = root / "input.wav"
        dst = root / "output.wav"

        def replay(x, *options):
            sf.write(src, x, sr, subtype="PCM_16")
            cmd = [*base, *options, "--dump-stages", root, "--offline-wav", src, dst]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=max(30, len(x) / 4000))
            assert result.returncode == 0, result.stderr

            def read(name):
                y, rate = sf.read(root / name, dtype="int16")
                assert rate == sr and y.shape == (len(x),), name
                return y

            out = read("output.wav")
            np.testing.assert_array_equal(out, read("12_final_output.wav"))
            ode = read("11_nvidia_ode_raw.wav")
            return out, ode, result.stdout, read

        base_y, _, _, read = replay(raw)
        # Both full-band controls must equal a time-aligned convex blend.
        # Stage 07/08 retain frame cadence. The final output is compensated.
        dry, wet = read("07_transient_xover.wav"), read("08_post_ans.wav")
        for db in (0, 12, 24, np.inf):
            _, _, _, read = replay(raw, "--dpdfnet-attn-limit-db", str(db))
            w = 10 ** (-db / 20)
            want = (1 - w) * wet[960:] + w * dry[:-960]
            np.testing.assert_allclose(read("08_post_ans.wav")[960:], want, atol=2, rtol=0)
        for options, delay in [
            (["--post-nvidia-dpdfnet"], 2432),
            (["--protect-weak-speech"], 2432),
            (["--protect-distant-speech"], 2432),
            (["--protect-array-speech"], 2432),
            (["--dev2-v14"], 2688),
            (["--dev2-v14", "--bypass"], 2432),
        ]:
            y, ode, log, read = replay(raw, *options)
            assert f"Compensating {delay} samples" in log
            np.testing.assert_array_equal(y, read("13_post_nvidia_ans.wav"))
            before = read("14_pre_polish.wav")
            if "--dev2-v14" in options:
                assert "1-Mic Online RLS-WPE" in log and "D=1" in log
                assert "dry_gain=0.070" in log
                assert np.any(before != ode)
                np.testing.assert_array_equal(read("05_neural_res.wav"), read("07_transient_xover.wav"))
                without, same_ode, _, _ = replay(raw, *options, "--no-post-nvidia-dpdfnet")
                np.testing.assert_array_equal(before, without)
                np.testing.assert_array_equal(ode, same_ode)
            elif options[0].startswith("--protect-"):
                if "--protect-array-speech" in options:
                    assert "8-mic adaptive recovery enabled" in log
                if "--protect-weak-speech" in options:
                    np.testing.assert_array_equal(before, base_y)
                else:
                    np.testing.assert_array_equal(before, ode)
                assert "weak speech protection enabled" in log
                regular, _, _, _ = replay(raw, "--post-nvidia-dpdfnet")
                assert not np.array_equal(y, regular)
                silent, _, _, _ = replay(np.zeros_like(raw), *options)
                assert not np.any(silent)
            else:
                np.testing.assert_array_equal(before, base_y)
                for db in (0, 12, 24, np.inf):
                    got, _, _, _ = replay(raw, *options, "--dpdfnet-post-attn-limit-db", str(db))
                    w = 10 ** (-db / 20)
                    np.testing.assert_allclose(got, w*before + (1-w)*y, atol=2, rtol=0)
                # With equal dry weights at every bin the STFT must reconstruct
                # a sample-aligned time-domain blend, including the last word.
                mix, _, _, _ = replay(raw, *options, "--post-dpdfnet-atten-db", "4")
                w = 10 ** (-4 / 20)
                np.testing.assert_allclose(mix, w * before + (1 - w) * y, atol=2, rtol=0)
                off, _, _, _ = replay(raw, *options, "--post-dpdfnet-atten-db", "0")
                np.testing.assert_array_equal(y, off)
            assert np.any(y != before) and np.max(np.abs(y[-1472:])) > 10
            padded, _, _, _ = replay(np.pad(raw, ((0, 4096), (0, 0))), *options)
            np.testing.assert_array_equal(y, padded[:len(y)])
            replay(raw[:173], *options)

        if args.echo_recording:
            echo, rate = sf.read(args.echo_recording)
            assert rate == sr and echo.shape == (60 * sr, 10)
            assert np.mean(echo[:30 * sr, 8] ** 2) > 0.0001
            for opt in ("--dev2-mvdr-wpe", "--dev2-v14", "--protect-weak-speech",
                        "--protect-distant-speech", "--protect-array-speech"):
                y, _, _, _ = replay(echo, opt)
                assert not np.any(y[:30 * sr]), f"{opt} passed far-only echo"
                assert np.mean((y[30 * sr:] / 32768.) ** 2) > 0.0001, f"{opt} muted double-talk"

        for bad in [["--dpdfnet-attn-limit-db", "nan"], ["--dpdfnet-attn-limit-db", "-1"],
                    ["--dpdfnet-attn-limit-db", "12", "--protect-distant-speech"],
                    ["--dpdfnet-post-attn-limit-db", "12"],
                    ["--dpdfnet-post-attn-limit-db", "0", "--protect-weak-speech"],
                    ["--dpdfnet-post-attn-limit-db", "12", "--post-nvidia-dpdfnet", "--post-dpdfnet-atten-db", "4"],
                    ["--protect-array-speech", "--no-wpe"], ["--protect-array-speech", "--bypass"],
                    ["--protect-array-speech", "--dev2-mvdr-wpe"],
                    ["--protect-array-speech", "--select-mic", "0"],
                    ["--protect-weak-speech", "--no-post-nvidia-dpdfnet"],
                    ["--protect-weak-speech", "--post-dpdfnet-atten-db", "12"],
                    ["--protect-distant-speech", "--dev2-v14"],
                    ["--dev2-v14", "--protect-weak-speech"],
                    ["--protect-weak-speech", "--denoise-after-nvidia"],
                    ["--post-dpdfnet-atten-db", "4"], ["--post-nvidia-dpdfnet", "--post-dpdfnet-atten-db", "nan"],
                    ["--dev2-v14", "--nvidia-frames", "16"], ["--dev2-v14", "--select-mic", "0"], ["--dev2-v14", "--no-wpe"],
                    ["--dev2-v14", "--mic-channels", "6"], ["--dev2-v14", "--no-nvidia"],
                    ["--post-nvidia-dpdfnet", "--denoise-after-nvidia"]]:
            result = subprocess.run([*base, *bad, "--offline-wav", src, dst],
                                    capture_output=True, timeout=5)
            assert result.returncode == 2, bad
    print("PASS dev2 MVDR, mono WPE, independent DPDFNet2, stage alignment and EOF")


if __name__ == "__main__":
    main()
