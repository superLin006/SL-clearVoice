"""Check live UDP pacing on localhost with simulated capture, playback and H64 output."""
import argparse
import os
from pathlib import Path
import socket
import statistics
import struct
import subprocess
import tempfile
import time
import wave


def executable(path, script):
    path.write_text('#!/usr/bin/env python3\nimport sys\n' + script)
    path.chmod(0o755)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('binary', type=Path)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--speech', type=Path,
                        help='Optional 16 kHz PCM16 WAV for live/offline B+ parity')
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument('--post-nvidia-dpdfnet', action='store_true')
    profile.add_argument('--protect-weak-speech', action='store_true')
    profile.add_argument('--protect-distant-speech', action='store_true')
    args = parser.parse_args()
    if args.speech and not args.protect_distant_speech:
        parser.error('--speech requires --protect-distant-speech')
    with tempfile.TemporaryDirectory() as tmp, socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        d = Path(tmp)
        sock.bind(('127.0.0.1', 9999))
        sock.settimeout(5)
        # Six capture warmup frames, followed by twelve 2176-sample bursts.
        # Encode the capture index in raw and worker output to compare timing.
        executable(d / 'arecord', """
import struct, time
for frame in range(-6, 102):
    sys.stdout.buffer.write(struct.pack('<h', frame) * 256 * 10)
    sys.stdout.buffer.flush()
    time.sleep(0.008)
""")
        executable(d / 'aplay', 'sys.stdin.buffer.read()')
        executable(d / 'burst', """
import struct, time
from pathlib import Path
fixture = Path(__file__).with_name('worker.pcm')
pcm = fixture.read_bytes() if fixture.exists() else None
pos = 0
while True:
    chunk = sys.stdin.buffer.read(2176 * 2)
    if not chunk:
        break
    samples = len(chunk) // 2
    if pcm is None:
        out = struct.pack('<%dh' % samples, *(i // 256 for i in range(pos, pos+samples)))
    else:
        out = pcm[2*pos:2*(pos+samples)]
    sys.stdout.buffer.write(out)
    sys.stdout.buffer.flush()
    pos += samples
    # Four H64 bursts end exactly on packet 34. Stall the next block
    # relative to actual delivery, independent of CPU inference speed.
    if pos == 34 * 256:
        release = Path(__file__).with_name('release')
        timeout = time.monotonic() + 5
        while not release.exists():
            if time.monotonic() >= timeout:
                raise TimeoutError('Did not receive packet 34')
            time.sleep(.001)
        time.sleep(.032)
""")
        (d / 'dummy.rknn').touch()
        env = dict(os.environ, PATH=tmp + os.pathsep + os.environ['PATH'])
        cmd = [args.binary, '--peer-ip', '127.0.0.1', '--mic-channels', '10', '--ref-channel', '8',
               '--wpe', '--no-dereverb', '--ans', 'dpdfnet', '--dpdfnet-model', args.model,
               '--nvidia', '--nvidia-bin', d / 'burst', '--nvidia-rknn', d / 'dummy.rknn',
               '--wpe-taps', '8', '--wpe-delay', '3', '--record-sec', '1',
               '--record-raw', d / 'raw.wav', '--record-clean', d / 'clean.wav',
               '--record-err', d / 'error.wav']
        if args.post_nvidia_dpdfnet:
            cmd.append('--post-nvidia-dpdfnet')
        if args.protect_weak_speech:
            cmd.append('--protect-weak-speech')
        if args.protect_distant_speech:
            cmd.append('--protect-distant-speech')
        if args.speech:
            # Use identical speech at the worker output in both runs. Live
            # reads straddle half packets, offline processing uses full frames.
            with wave.open(str(args.speech), 'rb') as w:
                assert w.getframerate() == 16000 and w.getsampwidth() == 2
                assert w.getnframes() >= 102 * 256
                pcm = w.readframes(102 * 256)
                step = w.getnchannels() * w.getsampwidth()
                (d / 'worker.pcm').write_bytes(b''.join(pcm[i:i+2] for i in range(0, len(pcm), step)))
        packets = bytearray()
        arrival = []
        with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
            try:
                for seq in range(1, 103):
                    data = sock.recv(1024)
                    if seq == 1:
                        # Trigger recording after some input has already been processed.
                        for j in range(4):
                            packet = struct.pack('<IIIHH', 0x41454331, j, 0, 256, 0) + bytes(512)
                            sock.sendto(packet, ('127.0.0.1', 9998))
                    arrival.append(time.monotonic() * 1000)
                    packets.extend(data[16:])
                    if seq == 34:
                        (d / 'release').touch()
                    magic, index, _, samples, _ = struct.unpack_from('<IIIHH', data)
                    assert (len(data), magic, index, samples) == (528, 0x41454331, seq, 256)
                log, _ = proc.communicate(timeout=5)
                assert proc.returncode == 0, log.decode()
            except BaseException:
                proc.kill()
                print(proc.communicate()[0].decode())
                raise
        gaps = [b - a for a, b in zip(arrival, arrival[1:])]
        typical = statistics.median(gaps)
        print(f'102 packets, median spacing {typical:.2f} ms, elapsed {sum(gaps):.2f} ms')
        assert 13 <= typical <= 20 and sum(gaps) >= 1580, 'Bursting instead of pacing'

        phase = [t - i * 16 for i, t in enumerate(arrival)]
        before = statistics.median(phase[15:33])
        after = statistics.median(phase[-20:])
        assert gaps[33] >= 30, 'Expected an injected stall after packet 34'
        assert min(gaps[34:50]) > 9, 'Packets burst after a late block'
        assert abs(after - before) < 7, f'Persistent delay after worker stall: {after-before:.2f} ms'

        for name in ['raw', 'error', 'clean']:
            with wave.open(str(d / (name + '.wav')), 'rb') as wav:
                assert wav.getnframes() == 16000, (name, wav.getnframes())
                pcm = wav.readframes(16000)
                if name == 'raw':
                    capture = pcm[::20]
                if name == 'clean':
                    assert capture[0] > 0, 'Recording timelines differ'
                    if not (args.post_nvidia_dpdfnet or args.protect_weak_speech or args.protect_distant_speech):
                        assert capture == pcm[::2], 'Recording timelines differ'
        if args.speech:
            offline = cmd[:cmd.index('--record-sec')] + [
                '--protect-distant-speech', '--offline-wav', d / 'raw.wav', d / 'offline.wav']
            subprocess.run(offline, env=env, check=True, capture_output=True, timeout=15)
            with wave.open(str(d / 'offline.wav'), 'rb') as w:
                expected = w.readframes(16000)
            assert len(expected) == 32000 and any(expected)
            offset = 2432 * 2  # B+ startup compensation, in bytes
            assert packets[offset:offset + len(expected)] == expected, 'Live polish changed PCM'
            print('PASS live partial reads match offline B+ output exactly')
        print('PASS recording start and exact 1 s duration across raw, error and clean')


if __name__ == '__main__':
    main()
