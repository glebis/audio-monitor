#!/usr/bin/env python3
"""Simple CLI audio recorder for controlled testing."""

import argparse
import sys
import time
import numpy as np
import sounddevice as sd
import soundfile as sf
from pathlib import Path


TEST_PASSAGES = {
    'en': """
The quick brown fox jumps over the lazy dog.
She sells seashells by the seashore.
Peter Piper picked a peck of pickled peppers.
How much wood would a woodchuck chuck
if a woodchuck could chuck wood?
""",
    'ru': """
Съешь ещё этих мягких французских булок, да выпей чаю.
Широкая электрификация южных губерний даст мощный толчок
подъёму сельского хозяйства.
Карл у Клары украл кораллы, а Клара у Карла украла кларнет.
"""
}

# Default to English
TEST_PASSAGE = TEST_PASSAGES['en']


def list_devices():
    """List available audio input devices."""
    print("\nAvailable input devices:")
    print("-" * 50)
    devices = sd.query_devices()
    for i, dev in enumerate(devices):
        if dev['max_input_channels'] > 0:
            marker = " <-- default" if dev['name'] == sd.query_devices(kind='input')['name'] else ""
            print(f"  [{i}] {dev['name']} ({dev['max_input_channels']} ch){marker}")
    print()


def record_audio(device, duration, sample_rate, output_file):
    """Record audio with clear status indicators."""

    # Get device info
    if device is not None:
        dev_info = sd.query_devices(device)
        dev_name = dev_info['name']
    else:
        dev_info = sd.query_devices(kind='input')
        dev_name = dev_info['name']

    print()
    print("=" * 50)
    print("AUDIO RECORDER")
    print("=" * 50)
    print(f"  Device:      {dev_name}")
    print(f"  Sample rate: {sample_rate} Hz")
    print(f"  Duration:    {duration} seconds")
    print(f"  Output:      {output_file}")
    print("=" * 50)
    print()
    print("TEXT TO READ:")
    print("-" * 50)
    print(TEST_PASSAGE)
    print("-" * 50)
    print()

    # Countdown
    print("Starting in...")
    for i in range(3, 0, -1):
        print(f"  {i}...")
        time.sleep(1)

    print()
    print("*" * 50)
    print(">>> RECORDING NOW - SPEAK! <<<")
    print("*" * 50)
    print()

    # Record
    try:
        audio = sd.rec(
            int(duration * sample_rate),
            samplerate=sample_rate,
            channels=1,
            dtype='float32',
            device=device
        )

        # Show progress
        start_time = time.time()
        while time.time() - start_time < duration:
            elapsed = time.time() - start_time
            remaining = duration - elapsed
            bar_width = 30
            filled = int(bar_width * elapsed / duration)
            bar = "█" * filled + "░" * (bar_width - filled)
            sys.stdout.write(f"\r  Recording: [{bar}] {elapsed:.1f}s / {duration}s ")
            sys.stdout.flush()
            time.sleep(0.1)

        sd.wait()
        print()
        print()
        print("*" * 50)
        print(">>> RECORDING STOPPED <<<")
        print("*" * 50)

    except Exception as e:
        print(f"\nERROR: Recording failed: {e}")
        return False

    # Check audio level
    audio = audio.flatten()
    peak = np.max(np.abs(audio))
    rms = np.sqrt(np.mean(audio ** 2))

    print()
    print("Audio stats:")
    print(f"  Peak amplitude: {peak:.4f} ({peak * 100:.1f}%)")
    print(f"  RMS level:      {rms:.4f} ({rms * 100:.1f}%)")

    if peak < 0.01:
        print()
        print("WARNING: Audio level very low! Check microphone connection.")

    # Save
    sf.write(output_file, audio, sample_rate)
    print()
    print(f"Saved to: {output_file}")
    print()

    return True


def interactive_mode(device, sample_rate, output_dir):
    """Interactive recording mode with manual control."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get device info
    if device is not None:
        dev_info = sd.query_devices(device)
        dev_name = dev_info['name']
    else:
        dev_info = sd.query_devices(kind='input')
        dev_name = dev_info['name']

    print()
    print("=" * 50)
    print("INTERACTIVE RECORDER")
    print("=" * 50)
    print(f"  Device:      {dev_name}")
    print(f"  Sample rate: {sample_rate} Hz")
    print(f"  Output dir:  {output_dir}")
    print("=" * 50)
    print()
    print("TEXT TO READ:")
    print("-" * 50)
    print(TEST_PASSAGE)
    print("-" * 50)
    print()
    print("Commands:")
    print("  ENTER  - Start/stop recording")
    print("  q      - Quit")
    print()

    recording_num = 1

    while True:
        cmd = input(f"[Ready] Press ENTER to start recording #{recording_num} (q to quit): ").strip().lower()

        if cmd == 'q':
            print("Goodbye!")
            break

        # Start recording
        print()
        print("*" * 50)
        print(">>> RECORDING - Press ENTER to stop <<<")
        print("*" * 50)

        # Use a streaming approach for variable-length recording
        audio_chunks = []

        stream = sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype='float32',
            device=device,
            blocksize=int(sample_rate * 0.1)  # 100ms chunks
        )

        stream.start()
        start_time = time.time()

        # Non-blocking input check
        import select

        try:
            while True:
                # Read audio
                data, overflowed = stream.read(int(sample_rate * 0.1))
                audio_chunks.append(data.copy())

                elapsed = time.time() - start_time
                sys.stdout.write(f"\r  Recording: {elapsed:.1f}s ")
                sys.stdout.flush()

                # Check for input (non-blocking)
                if sys.stdin in select.select([sys.stdin], [], [], 0)[0]:
                    sys.stdin.readline()
                    break

        except KeyboardInterrupt:
            pass
        finally:
            stream.stop()
            stream.close()

        duration = time.time() - start_time
        print()
        print()
        print("*" * 50)
        print(">>> RECORDING STOPPED <<<")
        print("*" * 50)

        # Combine chunks
        audio = np.concatenate(audio_chunks).flatten()

        # Stats
        peak = np.max(np.abs(audio))
        rms = np.sqrt(np.mean(audio ** 2))

        print()
        print(f"Duration: {duration:.1f}s")
        print(f"Peak:     {peak:.4f} ({peak * 100:.1f}%)")
        print(f"RMS:      {rms:.4f} ({rms * 100:.1f}%)")

        if peak < 0.01:
            print("WARNING: Audio level very low!")

        # Save
        output_file = output_dir / f"recording_{recording_num:03d}.wav"
        sf.write(str(output_file), audio, sample_rate)
        print(f"Saved:    {output_file}")
        print()

        recording_num += 1


def main():
    parser = argparse.ArgumentParser(
        description='Simple audio recorder for testing',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  %(prog)s --list                    # List available devices
  %(prog)s -d 0 -t 10 -o test.wav    # Record 10s from device 0
  %(prog)s -d 0 -i                   # Interactive mode (manual start/stop)
"""
    )

    parser.add_argument('-l', '--list', action='store_true',
                        help='List available input devices')
    parser.add_argument('-d', '--device', type=int, default=None,
                        help='Input device index (use --list to see available)')
    parser.add_argument('-t', '--duration', type=float, default=10,
                        help='Recording duration in seconds (default: 10)')
    parser.add_argument('-r', '--rate', type=int, default=16000,
                        help='Sample rate in Hz (default: 16000)')
    parser.add_argument('-o', '--output', type=str, default='test_recording.wav',
                        help='Output file path (default: test_recording.wav)')
    parser.add_argument('-i', '--interactive', action='store_true',
                        help='Interactive mode with manual start/stop')
    parser.add_argument('--lang', type=str, default='en', choices=['en', 'ru'],
                        help='Language for test passage (default: en)')

    args = parser.parse_args()

    # Set the test passage based on language
    global TEST_PASSAGE
    TEST_PASSAGE = TEST_PASSAGES.get(args.lang, TEST_PASSAGES['en'])

    if args.list:
        list_devices()
        return

    if args.interactive:
        output_dir = Path(args.output).parent if args.output != 'test_recording.wav' else Path('.')
        interactive_mode(args.device, args.rate, output_dir)
    else:
        record_audio(args.device, args.duration, args.rate, args.output)


if __name__ == '__main__':
    main()
