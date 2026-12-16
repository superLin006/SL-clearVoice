"""Regression checks for 16 kHz meeting replay and controlled acoustic echo."""
import argparse
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import soundfile as sf


def rms(x):
    return np.sqrt(np.mean(x * x))


def level(x, db):
    return x * (10 ** (db / 20) / rms(x))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--raw', type=Path, default=Path('data/raw'))
    parser.add_argument('--echo-recording', type=Path,
                        help='Optional 60 s ten-channel capture with far-only then double-talk (30 s each)')
    args = parser.parse_args()
    cmd = [args.binary, '--mic-channels', '10', '--ref-channel', '8', '--wpe',
           '--wpe-taps', '8', '--wpe-delay', '3', '--no-dereverb', '--ans', 'dpdfnet', '--dpdfnet-model', args.model]

    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp) / 'input.wav', Path(tmp) / 'output.wav'

        def replay(x, fmt="WAV"):
            assert np.max(np.abs(x)) < 1.0
            sf.write(src, x, 16000, format=fmt, subtype='PCM_16')
            subprocess.run(cmd + ['--offline-wav', src, dst], stdout=subprocess.DEVNULL,
                           check=True, timeout=max(30, len(x) / 4000))
            y, rate = sf.read(dst)
            assert rate == 16000 and y.shape == (len(x),)
            return y

        raw, rate = sf.read(args.raw / 'meeting_5.raw10ch.wav', start=972 * 256, frames=32000)
        assert rate == 16000 and raw.shape == (32000, 10)
        # Reference channels in the meeting files are silent.
        raw[:, 8:] = 0
        partial = np.vstack([raw, raw[:173]])
        y = replay(partial, 'WAVEX')
        # An input shorter than a DSP hop still needs exact output length.
        replay(raw[:173])
        assert rms(y[:3584]) > 1e-3, 'Speech onset lost in first 224 ms'
        padded = replay(np.pad(partial, ((0, 8192), (0, 0))))
        np.testing.assert_array_equal(y, padded[:len(y)])
        assert rms(y[-1472:]) > 1e-4, 'Missing tail'
        quiet = np.pad(level(raw, -66), ((16384, 8192), (0, 0)))
        assert rms(replay(quiet)[16384:-8192]) > 1e-4, 'Quiet speech was muted'

        start = 192 * 256
        active = slice(start, start + len(raw))
        n = start + len(raw) + 8192
        far, rate = sf.read(args.raw / 'meeting_6.raw10ch.wav', start=22 * 16000, frames=n)
        assert rate == 16000
        ref = level(far[:, :8].mean(axis=1), -23)
        echo = np.zeros((n, 10))
        echo[:, 8] = ref
        echo[146:, :8] = 0.25 * ref[:-146, None]
        assert rms(replay(echo)) < 3e-4, 'Far-end leak'
        near = np.zeros_like(echo)
        near[active, :8] = level(raw[:, :8], -36)
        solo = replay(near)[active]
        mixed = replay(near + echo)[active]
        correlation = np.corrcoef(mixed, solo)[0, 1]
        assert rms(mixed) > 0.005 and correlation > 0.65, 'Missing near speech in double-talk'
        # Repeat with only 512 ms of echo before local speech begins.
        early = np.zeros_like(near)
        early_active = slice(8192, 8192 + len(raw))
        early[early_active] = near[active]
        early_ref = replay(early)[early_active]
        early_mixed = replay(early + echo)[early_active]
        early_corr = np.corrcoef(early_mixed, early_ref)[0, 1]
        assert rms(early_mixed) > 0.005 and early_corr > 0.5, early_corr
        # Challenge the near-only hold before a playback restart. Ch1 has
        # stronger and earlier echo than the rest of the array.
        restart = 64 * 256
        resumed = np.zeros_like(raw)
        playback = level(far[:len(raw), :8].mean(axis=1), -19)
        playback[:restart] = 0
        resumed[:, 8] = playback
        for mic, delay in enumerate((132, 113, 134, 133, 140, 135, 142, 141)):
            resumed[delay:, mic] = playback[:-delay] * (0.06 if mic == 1 else 0.02)
            resumed[350:, mic] += 0.01 * playback[:-350]
        rng = np.random.default_rng(70)
        noise = resumed.copy()
        noise[:restart, :8] = rng.normal(0, 0.0003, (restart, 8))
        noise[restart // 2:restart, :8] += rng.normal(0, 0.00016, (restart // 2, 1))
        first = slice(restart, restart + 4096)
        assert rms(replay(noise)[first]) < 3e-5, 'Stale speech gain passed the playback onset'

        # A real word spanning the transition must keep the return path open.
        local = np.zeros_like(raw)
        local[:, :8] = level(raw[:, :8], -48)
        word = replay(local)[first]
        overlap = replay(resumed + local)[first]
        assert rms(overlap) > 0.005 and np.corrcoef(overlap, word)[0, 1] > 0.5, 'Local word lost'

        if args.echo_recording:
            captured, rate = sf.read(args.echo_recording)
            assert rate == 16000 and captured.shape == (60 * rate, 10)
            split = 30 * rate
            assert rms(captured[:split, 8]) > 0.01 and rms(captured[split:, 8]) > 0.01
            result = replay(captured)
            assert not np.any(result[:split]), 'Nonzero far-only output on eight-mic fixture'
            assert rms(result[split:]) > 0.01, 'Double-talk was muted on eight-mic fixture'
            print('PASS eight-mic capture, silent far-only half and active double-talk half')

        # Delayed reflections and a decaying diffuse tail, without local speech.
        rng = np.random.default_rng(66)
        for mic in range(8):
            ir = np.zeros(4800)
            ir[[146 + mic, 260 + mic, 427 - mic, 595 + mic]] = [0.25, -0.14, 0.10, 0.05]
            ir[600:] = rng.normal(0, 0.005, 4200) * np.exp(-np.arange(4200) / 1000)
            echo[:, mic] = np.convolve(ref, ir)[:n]
        assert rms(replay(echo)) < 3e-4, 'Reverberant far-end leak'
        print(f'PASS onset, tail, quiet speech, echo and double-talk, near correlation {correlation:.2f}, early {early_corr:.2f}')


if __name__ == '__main__':
    main()
