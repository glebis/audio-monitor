#!/usr/bin/env python3
"""
Test WhisperX diarization on recorded audio.

Usage:
  # Record 30 seconds and diarize
  python diarize_test.py --record 30

  # Diarize existing audio file
  python diarize_test.py --file recording.wav
"""

import argparse
import os
import tempfile
from datetime import datetime
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf


def record_audio(duration: int, device: int = None, sample_rate: int = 16000) -> str:
    """Record audio and save to temp file."""
    print(f"Recording {duration} seconds from device {device or 'default'}...")
    print("Speak now!\n")

    audio = sd.rec(
        int(duration * sample_rate),
        samplerate=sample_rate,
        channels=1,
        dtype=np.float32,
        device=device
    )
    sd.wait()

    # Save to temp file
    output_path = Path(tempfile.gettempdir()) / f"diarize_test_{datetime.now().strftime('%H%M%S')}.wav"
    sf.write(str(output_path), audio, sample_rate)

    print(f"Recorded to: {output_path}")
    return str(output_path)


def diarize(audio_path: str, hf_token: str = None):
    """Run WhisperX with diarization."""
    import whisperx

    device = "cpu"  # or "cuda" if available
    compute_type = "int8"

    print(f"\nLoading WhisperX model...")
    # Use vad_method="silero" to avoid Pyannote auth issues
    model = whisperx.load_model("base", device, compute_type=compute_type, vad_method="silero")

    print(f"Transcribing: {audio_path}")
    audio = whisperx.load_audio(audio_path)
    result = model.transcribe(audio, batch_size=16)

    print("\n=== Transcription (before alignment) ===")
    for seg in result["segments"]:
        print(f"[{seg['start']:.1f}s - {seg['end']:.1f}s] {seg['text']}")

    # Align whisper output
    print("\nAligning...")
    model_a, metadata = whisperx.load_align_model(language_code=result["language"], device=device)
    result = whisperx.align(result["segments"], model_a, metadata, audio, device, return_char_alignments=False)

    # Diarization (requires HF token for pyannote)
    if hf_token:
        print("\nRunning speaker diarization...")
        diarize_model = whisperx.DiarizationPipeline(use_auth_token=hf_token, device=device)
        diarize_segments = diarize_model(audio_path)
        result = whisperx.assign_word_speakers(diarize_segments, result)

        print("\n=== Diarized Transcription ===")
        for seg in result["segments"]:
            speaker = seg.get("speaker", "UNKNOWN")
            print(f"[{speaker}] [{seg['start']:.1f}s - {seg['end']:.1f}s] {seg['text']}")
    else:
        print("\n=== Aligned Transcription (no diarization - need HF_TOKEN) ===")
        for seg in result["segments"]:
            print(f"[{seg['start']:.1f}s - {seg['end']:.1f}s] {seg['text']}")
        print("\nTo enable diarization, set HF_TOKEN environment variable:")
        print("  export HF_TOKEN=your_huggingface_token")
        print("  # Get token at: https://huggingface.co/settings/tokens")
        print("  # Accept pyannote terms at: https://huggingface.co/pyannote/speaker-diarization-3.1")

    return result


def main():
    parser = argparse.ArgumentParser(description="Test WhisperX diarization")
    parser.add_argument("--record", "-r", type=int, help="Record N seconds of audio")
    parser.add_argument("--file", "-f", type=str, help="Use existing audio file")
    parser.add_argument("--device", "-d", type=int, default=None, help="Audio device index")

    args = parser.parse_args()

    hf_token = os.environ.get("HF_TOKEN")

    if args.record:
        audio_path = record_audio(args.record, device=args.device)
    elif args.file:
        audio_path = args.file
    else:
        print("Usage: python diarize_test.py --record 30  OR  --file audio.wav")
        return

    diarize(audio_path, hf_token)


if __name__ == "__main__":
    main()
