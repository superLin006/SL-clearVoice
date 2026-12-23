"""Check post-NVIDIA DPDFNet2, CEVA full-band limits, stage alignment and EOF."""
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
            return out, result.stdout, read

        base_y, base_log, read = replay(raw)
        assert "Compensating 1472 samples" in base_log
        dry, wet = read("07_transient_xover.wav"), read("08_post_ans.wav")
        for db in (0, 12, 24, np.inf):
            _, _, read = replay(raw, "--dpdfnet-attn-limit-db", str(db))
            w = 10 ** (-db / 20)
            want = (1 - w) * wet[960:] + w * dry[:-960]
            np.testing.assert_allclose(read("08_post_ans.wav")[960:], want, atol=2, rtol=0)

        y, log, read = replay(raw, "--post-nvidia-dpdfnet")
        assert "Compensating 2432 samples" in log
        np.testing.assert_array_equal(y, read("13_post_nvidia_ans.wav"))
        before = read("14_pre_polish.wav")
        np.testing.assert_array_equal(before, base_y)
        for db in (0, 12, 24, np.inf):
            got, _, _ = replay(raw, "--post-nvidia-dpdfnet", "--dpdfnet-post-attn-limit-db", str(db))
            w = 10 ** (-db / 20)
            np.testing.assert_allclose(got, w * before + (1 - w) * y, atol=2, rtol=0)
        assert np.any(y != before) and np.max(np.abs(y[-1472:])) > 10
        padded, _, _ = replay(np.pad(raw, ((0, 4096), (0, 0))), "--post-nvidia-dpdfnet")
        np.testing.assert_array_equal(y, padded[:len(y)])
        replay(raw[:173], "--post-nvidia-dpdfnet")

        for opt in ("--protect-weak-speech", "--protect-distant-speech"):
            py, plog, pread = replay(raw, opt)
            assert "Compensating 2432 samples" in plog
            assert "weak speech protection enabled" in plog
            np.testing.assert_array_equal(py, pread("13_post_nvidia_ans.wav"))
            if opt == "--protect-weak-speech":
                np.testing.assert_array_equal(pread("14_pre_polish.wav"), base_y)
            assert not np.array_equal(py, y)
            silent, _, _ = replay(np.zeros_like(raw), opt)
            assert not np.any(silent)
            ppadded, _, _ = replay(np.pad(raw, ((0, 4096), (0, 0))), opt)
            np.testing.assert_array_equal(py, ppadded[:len(py)])
            replay(raw[:173], opt)

        if args.echo_recording:
            echo, rate = sf.read(args.echo_recording)
            assert rate == sr and echo.shape == (60 * sr, 10)
            assert np.mean(echo[:30 * sr, 8] ** 2) > 0.0001
            for opt in ("--post-nvidia-dpdfnet", "--protect-weak-speech", "--protect-distant-speech"):
                ey, _, _ = replay(echo, opt)
                assert not np.any(ey[:30 * sr]), f"{opt} passed far-only echo"
                assert np.mean((ey[30 * sr:] / 32768.) ** 2) > 0.0001, f"{opt} muted double-talk"

        for bad in [
            ["--dpdfnet-attn-limit-db", "nan"],
            ["--dpdfnet-attn-limit-db", "-1"],
            ["--dpdfnet-attn-limit-db", "12", "--protect-distant-speech"],
            ["--dpdfnet-post-attn-limit-db", "12"],
            ["--dpdfnet-post-attn-limit-db", "0", "--protect-weak-speech"],
            ["--no-post-nvidia-dpdfnet", "--protect-weak-speech"],
            ["--protect-weak-speech", "--no-post-nvidia-dpdfnet"],
            ["--protect-weak-speech", "--denoise-after-nvidia"],
            ["--no-post-nvidia-dpdfnet", "--post-nvidia-dpdfnet", "--dpdfnet-post-attn-limit-db", "12"],
            ["--post-nvidia-dpdfnet", "--no-post-nvidia-dpdfnet", "--dpdfnet-post-attn-limit-db", "12"],
            ["--post-nvidia-dpdfnet", "--denoise-after-nvidia"],
            ["--post-nvidia-dpdfnet", "--no-nvidia"],
        ]:
            result = subprocess.run([*base, *bad, "--offline-wav", src, dst],
                                    capture_output=True, timeout=5)
            assert result.returncode == 2, bad
    print("PASS post-NVIDIA DPDFNet2, full-band limits, stage alignment and EOF")


if __name__ == "__main__":
    main()
