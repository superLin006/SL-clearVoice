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
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument('--dev2-v14', action='store_true')
    profile.add_argument('--protect-weak-speech', action='store_true')
    profile.add_argument('--protect-distant-speech', action='store_true')
    profile.add_argument('--protect-array-speech', action='store_true')
    args = parser.parse_args()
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
import struct
pos = 0
while True:
    chunk = sys.stdin.buffer.read(2176 * 2)
    if not chunk:
        break
    samples = len(chunk) // 2
    sys.stdout.buffer.write(struct.pack('<%dh' % samples, *(i // 256 for i in range(pos, pos+samples))))
    sys.stdout.buffer.flush()
    pos += samples
""")
        (d / 'dummy.rknn').touch()
        env = dict(os.environ, PATH=tmp + os.pathsep + os.environ['PATH'])
        cmd = [args.binary, '--peer-ip', '127.0.0.1', '--mic-channels', '10', '--ref-channel', '8',
               '--wpe', '--no-dereverb', '--ans', 'dpdfnet', '--dpdfnet-model', args.model,
               '--nvidia', '--nvidia-bin', d / 'burst', '--nvidia-rknn', d / 'dummy.rknn',
               '--wpe-taps', '8', '--wpe-delay', '3', '--record-sec', '1',
               '--record-raw', d / 'raw.wav', '--record-clean', d / 'clean.wav',
               '--record-err', d / 'error.wav']
        if args.dev2_v14:
            cmd.append('--dev2-v14')
        if args.protect_weak_speech:
            cmd.append('--protect-weak-speech')
        if args.protect_distant_speech:
            cmd.append('--protect-distant-speech')
        if args.protect_array_speech:
            cmd.append('--protect-array-speech')
        arrival = []
        returned = bytearray()
        with subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as proc:
            try:
                for seq in range(1, 103):
                    data = sock.recv(1024)
                    returned.extend(data[16:])
                    if seq == 1:
                        # Trigger recording after some input has already been processed.
                        for j in range(4):
                            packet = struct.pack('<IIIHH', 0x41454331, j, 0, 256, 0) + bytes(512)
                            sock.sendto(packet, ('127.0.0.1', 9998))
                    arrival.append(time.monotonic() * 1000)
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

        for name in ['raw', 'error', 'clean']:
            with wave.open(str(d / (name + '.wav')), 'rb') as wav:
                assert wav.getnframes() == 16000, (name, wav.getnframes())
                pcm = wav.readframes(16000)
                if name == 'raw':
                    capture = pcm[::20]
                if name == 'clean':
                    start = capture[0] * 256 * 2
                    assert start > 0 and pcm == returned[start:start + len(pcm)], 'Recording timelines differ'
                    if not (args.dev2_v14 or args.protect_weak_speech or args.protect_distant_speech or args.protect_array_speech):
                        assert capture == pcm[::2], 'Identity output changed'
        print('PASS recording start and exact 1 s duration across raw, error and clean')


if __name__ == '__main__':
    main()
