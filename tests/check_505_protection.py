"""Regression checks on the 20 local 505 recordings, never on old clean outputs."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="replay_505 output including --protect-distant-speech")
    args = parser.parse_args()
    report = json.loads((args.root / "paired.json").read_text())
    assert set(report) == {f"{i:02}" for i in range(1, 21)}
    assert len({x["sha256"] for x in report.values()}) == 20
    for key, row in report.items():
        for mode in ("post", "distant"):
            info = sf.info(args.root / mode / key / "out.wav")
            assert info.frames == row["samples"] and info.samplerate == 16000 and info.channels == 1
            assert row["results"][mode]["clips"] == 0
    old, new = [sum(r["results"][m]["vs_default"]["drop12_frames"] for r in report.values())
                for m in ("post", "distant")]
    assert old > 0 and new < old / 2, (old, new)
    print(f"Large mid-band losses vs the same A reference: {old} -> {new}")

    # Review-selected speech and unchanged control words. A gain estimate
    # must not be interpreted as a word error rate.
    def segment(key, start, end):
        def level(mode):
            x, _ = sf.read(args.root / mode / key / "out.wav",
                           start=round(start * 16000), stop=round(end * 16000))
            return 10 * np.log10(1e-12 + np.mean(x*x))
        return level("distant") - level("post")

    for key, start, end in [("11", 27.8, 31.1), ("15", 29.4, 30.28),
                            ("16", 47.25, 49.02), ("18", 104.25, 106.52)]:
        delta = segment(key, start, end)
        assert delta > 6, (key, start, delta)
        print(f"{key} {start:.2f}-{end:.2f}s {delta:+.1f} dB")
    for key, start, end in [("06", 6.32, 6.68), ("09", 47.8, 48.2), ("20", 88.24, 89.04)]:
        delta = segment(key, start, end)
        assert delta > -3, (key, start, delta)
    quiet = [r["results"]["distant"]["raw_quiet"] for r in report.values()]
    before, after = [sum(v[k] for v in quiet if v) for k in ("old_high", "new_high")]
    assert 0 < after < before, (before, after)
    print(f"Matched quiet high band {10*np.log10(after/before):+.2f} dB")


if __name__ == "__main__":
    main()
