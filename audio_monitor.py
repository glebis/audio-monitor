#!/usr/bin/env python3
"""
Continuous Audio Monitor with VAD and Whisper Transcription

Captures audio from iPhone (liquidstem) or any microphone,
detects speech using Silero VAD, and transcribes using faster-whisper.
Stores transcripts in SQLite with full-text search + hourly rotated text files.
"""

import argparse
import os
import queue
import re
import shutil
import sqlite3
import sys
import threading
import time
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import sounddevice as sd
import torch

# Default artifact patterns to filter out (case-insensitive)
# These are common Whisper hallucinations and media artifacts from training data
# Updated 2025 based on documented issues and community reports
DEFAULT_ARTIFACT_PATTERNS = [
    # === YouTube/Media Outros (training data artifacts) ===
    r"^thanks for watching!?\.?$",
    r"^thank you for watching!?\.?$",
    r"^thanks for listening!?\.?$",
    r"^thank you for listening!?\.?$",
    r"^please subscribe!?\.?$",
    r"^subscribe!?\.?$",
    r"^like and subscribe!?\.?$",
    r"^don't forget to (like and )?subscribe!?\.?$",
    r"^hit the (like|subscribe|bell|notification)( button)?!?\.?$",
    r"^see you (in the )?next (time|one|video|episode)!?\.?$",
    r"^see you later!?\.?$",
    r"^until next time!?\.?$",
    r"^bye[- ]?bye!?\.?$",
    r"^bye!?\.?$",
    r"^goodbye!?\.?$",

    # === Subtitle/Translation Credits (from Whisper training data) ===
    r"^translated by.*$",
    r"^subtitles by.*$",
    r"^captions by.*$",
    r"^subtitling by.*$",
    r"^amara\.org.*$",
    r"^transcribed by.*$",
    r"ترجمة.*",  # Arabic "translation" prefix (common hallucination)
    r"❤️.*community.*$",

    # === Filler Sounds (often hallucinated or over-detected) ===
    r"^uh-huh\.?$",
    r"^mm-?hmm\.?$",
    r"^hmm+\.?$",
    r"^um+\.?$",
    r"^uh+\.?$",
    r"^ah+\.?$",
    r"^oh\.?$",
    r"^mhm\.?$",

    # === Empty/Noise (VAD false positives) ===
    r"^\.+$",  # Just periods
    r"^\s*$",  # Empty/whitespace
    r"^-+$",  # Just dashes
    r"^\.\.\.$",  # Ellipsis
    r"^…$",  # Unicode ellipsis

    # === Generic Politeness (often hallucinated during silence) ===
    r"^thank you\.?$",
    r"^thanks\.?$",
    r"^thank you very much\.?$",
    r"^you're welcome\.?$",
    r"^i'm sorry\.?$",
    r"^sorry\.?$",
    r"^yes\.?$",
    r"^no\.?$",
    r"^yeah\.?$",
    r"^okay\.?$",
    r"^ok\.?$",

    # === Music/Audio Markers ===
    r"^\[music\]$",
    r"^\[applause\]$",
    r"^\[laughter\]$",
    r"^\[silence\]$",
    r"^\(music\)$",
    r"^\(applause\)$",
    r"^♪.*♪$",  # Music notes

    # === Single Words (likely noise) ===
    r"^the\.?$",
    r"^a\.?$",
    r"^and\.?$",
    r"^it\.?$",
    r"^is\.?$",
    r"^just\.?$",
    r"^so\.?$",
    r"^from\.?$",
    r"^which\.?$",

    # === Repetitive Patterns (hallucination indicator) ===
    r"^(.)\1{4,}$",  # Same character 5+ times
    r"^(\w+\s*)\1{2,}$",  # Same word repeated 3+ times
]


def load_artifact_filter(filter_path: str | None = None) -> list[re.Pattern]:
    """Load artifact filter patterns from file or use defaults.

    Filter file format (one pattern per line):
    - Lines starting with # are comments
    - Empty lines are ignored
    - Each line is a regex pattern (case-insensitive)
    - Use ^ and $ for exact matches
    """
    patterns = []

    if filter_path and Path(filter_path).exists():
        with open(filter_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    try:
                        patterns.append(re.compile(line, re.IGNORECASE))
                    except re.error as e:
                        print(f"Warning: Invalid filter pattern '{line}': {e}", file=sys.stderr)
    else:
        # Use defaults
        for pattern in DEFAULT_ARTIFACT_PATTERNS:
            patterns.append(re.compile(pattern, re.IGNORECASE))

    return patterns


def is_artifact(text: str, patterns: list[re.Pattern]) -> bool:
    """Check if text matches any artifact pattern."""
    text = text.strip()
    for pattern in patterns:
        if pattern.search(text):
            return True
    return False

# Lazy imports for faster startup
_whisper_model = None
_vad_model = None


def get_vad_model():
    """Load Silero VAD model (cached)."""
    global _vad_model
    if _vad_model is None:
        print("Loading Silero VAD model...")
        model, utils = torch.hub.load(
            repo_or_dir='snakers4/silero-vad',
            model='silero_vad',
            force_reload=False,
            onnx=False,
            trust_repo=True
        )
        _vad_model = (model, utils)
    return _vad_model


def get_whisper_model(model_size: str = "base"):
    """Load faster-whisper model (cached)."""
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel
        print(f"Loading faster-whisper model ({model_size})...")
        # Use CPU on Mac, or cuda if available
        device = "cuda" if torch.cuda.is_available() else "cpu"
        compute_type = "float16" if device == "cuda" else "int8"
        _whisper_model = WhisperModel(model_size, device=device, compute_type=compute_type)
    return _whisper_model


class TranscriptDB:
    """SQLite storage for transcripts with full-text search."""

    def __init__(self, db_path: str = "transcripts.db"):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._init_db()
        self._lock = threading.Lock()

    def _init_db(self):
        """Initialize database schema."""
        cursor = self.conn.cursor()

        # Main transcripts table
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS transcripts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT NOT NULL,
                duration_sec REAL,
                text TEXT NOT NULL,
                device TEXT,
                model TEXT,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Full-text search virtual table
        cursor.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS transcripts_fts USING fts5(
                text,
                content='transcripts',
                content_rowid='id'
            )
        """)

        # Triggers to keep FTS in sync
        cursor.execute("""
            CREATE TRIGGER IF NOT EXISTS transcripts_ai AFTER INSERT ON transcripts BEGIN
                INSERT INTO transcripts_fts(rowid, text) VALUES (new.id, new.text);
            END
        """)
        cursor.execute("""
            CREATE TRIGGER IF NOT EXISTS transcripts_ad AFTER DELETE ON transcripts BEGIN
                INSERT INTO transcripts_fts(transcripts_fts, rowid, text) VALUES('delete', old.id, old.text);
            END
        """)
        cursor.execute("""
            CREATE TRIGGER IF NOT EXISTS transcripts_au AFTER UPDATE ON transcripts BEGIN
                INSERT INTO transcripts_fts(transcripts_fts, rowid, text) VALUES('delete', old.id, old.text);
                INSERT INTO transcripts_fts(rowid, text) VALUES (new.id, new.text);
            END
        """)

        self.conn.commit()

    def insert(self, text: str, duration_sec: float = None, device: str = None, model: str = None) -> int:
        """Insert a transcript and return its ID."""
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute("""
                INSERT INTO transcripts (timestamp, duration_sec, text, device, model)
                VALUES (?, ?, ?, ?, ?)
            """, (datetime.now().isoformat(), duration_sec, text, device, model))
            self.conn.commit()
            return cursor.lastrowid

    def search(self, query: str, limit: int = 20) -> list:
        """Search transcripts using full-text search."""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT t.id, t.timestamp, t.text, t.duration_sec
            FROM transcripts t
            JOIN transcripts_fts fts ON t.id = fts.rowid
            WHERE transcripts_fts MATCH ?
            ORDER BY t.timestamp DESC
            LIMIT ?
        """, (query, limit))
        return cursor.fetchall()

    def recent(self, limit: int = 20) -> list:
        """Get recent transcripts."""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT id, timestamp, text, duration_sec
            FROM transcripts
            ORDER BY timestamp DESC
            LIMIT ?
        """, (limit,))
        return cursor.fetchall()

    def close(self):
        """Close database connection."""
        self.conn.close()


class RotatingLogWriter:
    """Hourly rotating log writer with dated directories."""

    def __init__(self, base_dir: str = "logs"):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self._current_hour = None
        self._current_file = None
        self._lock = threading.Lock()

    def _get_log_path(self, dt: datetime) -> Path:
        """Get log file path for given datetime."""
        date_dir = self.base_dir / dt.strftime("%Y-%m-%d")
        date_dir.mkdir(parents=True, exist_ok=True)
        return date_dir / f"{dt.strftime('%H')}.txt"

    def _rotate_if_needed(self, dt: datetime):
        """Rotate to new file if hour changed."""
        current_hour = (dt.year, dt.month, dt.day, dt.hour)
        if current_hour != self._current_hour:
            if self._current_file:
                self._current_file.close()
            log_path = self._get_log_path(dt)
            self._current_file = open(log_path, "a", encoding="utf-8")
            self._current_hour = current_hour

            # Write session header if new file
            if log_path.stat().st_size == 0:
                self._current_file.write(f"# Transcript log started at {dt.isoformat()}\n")
                self._current_file.write(f"# Hour: {dt.strftime('%Y-%m-%d %H:00')} - {dt.strftime('%H:59')}\n\n")
                self._current_file.flush()

    def write(self, text: str, duration_sec: float = None):
        """Write a transcript entry."""
        with self._lock:
            now = datetime.now()
            self._rotate_if_needed(now)

            timestamp = now.strftime("%H:%M:%S")
            duration_str = f"({duration_sec:.1f}s) " if duration_sec else ""
            self._current_file.write(f"[{timestamp}] {duration_str}{text}\n")
            self._current_file.flush()

    def close(self):
        """Close current file."""
        with self._lock:
            if self._current_file:
                self._current_file.close()
                self._current_file = None


class DiskSpaceMonitor:
    """Monitor disk space and clean up old logs when needed."""

    def __init__(
        self,
        log_dir: Path,
        min_free_gb: float = 5.0,
        max_log_age_days: int = 21,
        check_interval: int = 300,  # 5 minutes
    ):
        self.log_dir = Path(log_dir)
        self.min_free_bytes = int(min_free_gb * 1024 * 1024 * 1024)
        self.max_log_age_days = max_log_age_days
        self.check_interval = check_interval
        self.running = False
        self._thread = None

    def get_free_space(self) -> int:
        """Get free disk space in bytes."""
        stat = os.statvfs(self.log_dir)
        return stat.f_bavail * stat.f_frsize

    def get_log_dirs_by_age(self) -> list[tuple[Path, datetime]]:
        """Get log directories sorted by date (oldest first)."""
        log_dirs = []
        for item in self.log_dir.iterdir():
            if item.is_dir() and item.name != '.DS_Store':
                try:
                    # Parse date from directory name (YYYY-MM-DD)
                    dir_date = datetime.strptime(item.name, "%Y-%m-%d")
                    log_dirs.append((item, dir_date))
                except ValueError:
                    continue
        return sorted(log_dirs, key=lambda x: x[1])

    def cleanup_old_logs(self, force: bool = False) -> int:
        """Remove logs older than max_log_age_days. Returns bytes freed."""
        cutoff_date = datetime.now() - timedelta(days=self.max_log_age_days)
        bytes_freed = 0
        dirs_removed = 0

        for log_dir, dir_date in self.get_log_dirs_by_age():
            if dir_date < cutoff_date:
                # Calculate size before deletion
                dir_size = sum(f.stat().st_size for f in log_dir.rglob('*') if f.is_file())
                try:
                    shutil.rmtree(log_dir)
                    bytes_freed += dir_size
                    dirs_removed += 1
                    print(f"[DiskMonitor] Removed old log dir: {log_dir.name} ({dir_size / 1024 / 1024:.1f} MB)")
                except Exception as e:
                    print(f"[DiskMonitor] Error removing {log_dir}: {e}", file=sys.stderr)
            elif force:
                # If force mode (low disk space), stop after clearing old logs
                break

        if dirs_removed > 0:
            print(f"[DiskMonitor] Cleanup complete: {dirs_removed} dirs, {bytes_freed / 1024 / 1024:.1f} MB freed")
        return bytes_freed

    def check_and_cleanup(self):
        """Check disk space and cleanup if needed."""
        free_space = self.get_free_space()
        free_gb = free_space / 1024 / 1024 / 1024

        if free_space < self.min_free_bytes:
            print(f"[DiskMonitor] Low disk space: {free_gb:.1f} GB free, cleaning up...")
            self.cleanup_old_logs(force=True)

            # Re-check after cleanup
            new_free = self.get_free_space()
            new_free_gb = new_free / 1024 / 1024 / 1024
            if new_free < self.min_free_bytes:
                print(f"[DiskMonitor] WARNING: Still low on space ({new_free_gb:.1f} GB) after cleanup!", file=sys.stderr)

    def _monitor_loop(self):
        """Background monitoring loop."""
        while self.running:
            try:
                self.check_and_cleanup()
            except Exception as e:
                print(f"[DiskMonitor] Error in check: {e}", file=sys.stderr)

            # Sleep in small intervals to allow quick shutdown
            for _ in range(self.check_interval):
                if not self.running:
                    break
                time.sleep(1)

    def start(self):
        """Start background monitoring."""
        self.running = True
        self._thread = threading.Thread(target=self._monitor_loop, daemon=True)
        self._thread.start()
        print(f"[DiskMonitor] Started (min free: {self.min_free_bytes / 1024 / 1024 / 1024:.1f} GB, max age: {self.max_log_age_days} days)")

    def stop(self):
        """Stop background monitoring."""
        self.running = False
        if self._thread:
            self._thread.join(timeout=2)


class AudioMonitor:
    """Continuous audio monitor with VAD and transcription."""

    def __init__(
        self,
        device: int | str | None = None,
        sample_rate: int = 16000,
        chunk_duration: float = 0.5,  # seconds per VAD chunk
        speech_threshold: float = 0.5,
        min_speech_duration: float = 0.5,  # minimum speech segment
        max_speech_duration: float = 30.0,  # max before forced transcription
        silence_duration: float = 1.0,  # silence before end of speech
        whisper_model: str = "base",
        db_path: str | None = None,
        log_dir: str | None = None,
        min_free_gb: float = 5.0,
        max_log_age_days: int = 21,
        audio_gain: float = 1.0,
        filter_file: str | None = None,
        no_filter: bool = False,
        debug: bool = False,
    ):
        self.device = device
        self.debug = debug
        self.device_name = self._get_device_name(device)
        self.sample_rate = sample_rate
        self.chunk_samples = int(chunk_duration * sample_rate)
        self.speech_threshold = speech_threshold
        self.min_speech_duration = min_speech_duration
        self.max_speech_duration = max_speech_duration
        self.silence_duration = silence_duration
        self.whisper_model_size = whisper_model
        self.audio_gain = audio_gain

        # Artifact filter
        if no_filter:
            self.artifact_patterns = []
        else:
            self.artifact_patterns = load_artifact_filter(filter_file)
        self.filtered_count = 0

        # SQLite storage
        self.db = TranscriptDB(db_path) if db_path else None

        # Rotating log files
        self.log_writer = RotatingLogWriter(log_dir) if log_dir else None

        # Disk space monitor
        self.disk_monitor = DiskSpaceMonitor(
            log_dir=log_dir,
            min_free_gb=min_free_gb,
            max_log_age_days=max_log_age_days,
        ) if log_dir else None

        # Audio buffer for speech segments
        self.audio_buffer = deque(maxlen=int(max_speech_duration * sample_rate / self.chunk_samples) + 10)
        # Pre-roll buffer: keeps ~5 seconds of audio before speech detection
        pre_roll_seconds = 5.0
        pre_roll_chunks = int(pre_roll_seconds * sample_rate / 512)  # 512 = VAD chunk size
        self.pre_roll_buffer = deque(maxlen=pre_roll_chunks)
        self.is_speaking = False
        self.speech_start_time = None
        self.last_speech_time = None

        # Queue for audio chunks
        self.audio_queue = queue.Queue()

        # Thread control
        self.running = False

        # Stats
        self.transcription_count = 0
        self.total_speech_duration = 0
        self.session_start = None

    def _get_device_name(self, device) -> str:
        """Get device name from index."""
        if device is None:
            return "default"
        try:
            info = sd.query_devices(device)
            return info['name']
        except:
            return str(device)

    def _check_device_available(self, refresh: bool = False) -> bool:
        """Check if the configured device is available and has input channels."""
        try:
            # Only refresh device list when not streaming (waiting for reconnect)
            if refresh:
                sd._terminate()
                sd._initialize()

            if self.device is None:
                # Check default input device
                info = sd.query_devices(kind='input')
                return info['max_input_channels'] > 0
            else:
                info = sd.query_devices(self.device)
                return info['max_input_channels'] > 0
        except Exception:
            return False

    def _wait_for_device(self, check_interval: float = 5.0) -> bool:
        """Wait for the configured device to become available."""
        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Device unavailable, waiting for reconnection...", flush=True)
        while self.running:
            if self._check_device_available(refresh=True):
                # Refresh device name in case it changed
                self.device_name = self._get_device_name(self.device)
                print(f"[{datetime.now().strftime('%H:%M:%S')}] Device reconnected: {self.device_name}", flush=True)
                return True
            time.sleep(check_interval)
        return False

    def _audio_callback(self, indata, frames, time_info, status):
        """Callback for sounddevice stream."""
        if status:
            print(f"Audio status: {status}", file=sys.stderr)
        # Convert to mono float32 and queue
        audio = indata[:, 0].copy() if indata.ndim > 1 else indata.copy()
        self.audio_queue.put(audio.flatten())

    def _process_audio(self):
        """Process audio chunks with VAD and transcription."""
        vad_model, _ = get_vad_model()

        # Accumulator for VAD (needs specific chunk sizes)
        vad_chunk_size = 512  # Silero VAD works best with 512 samples at 16kHz
        audio_accumulator = np.array([], dtype=np.float32)

        while self.running:
            try:
                chunk = self.audio_queue.get(timeout=0.1)
            except queue.Empty:
                continue

            # Accumulate audio
            audio_accumulator = np.concatenate([audio_accumulator, chunk])

            # Process in VAD-sized chunks
            while len(audio_accumulator) >= vad_chunk_size:
                vad_chunk = audio_accumulator[:vad_chunk_size]
                audio_accumulator = audio_accumulator[vad_chunk_size:]

                # Run VAD
                tensor = torch.from_numpy(vad_chunk).float()
                speech_prob = vad_model(tensor, self.sample_rate).item()

                current_time = time.time()
                is_speech = speech_prob > self.speech_threshold

                # Debug: show real-time VAD meter
                if self.debug:
                    bar_width = 40
                    filled = int(speech_prob * bar_width)
                    bar = "█" * filled + "░" * (bar_width - filled)
                    threshold_pos = int(self.speech_threshold * bar_width)
                    marker = "│" if not is_speech else "┃"
                    print(f"\r[{bar[:threshold_pos]}{marker}{bar[threshold_pos:]}] {speech_prob:.2f}", end="", flush=True)

                if is_speech:
                    if not self.is_speaking:
                        # Speech started - prepend pre-roll buffer
                        self.is_speaking = True
                        self.speech_start_time = current_time
                        # Add pre-roll audio to capture speech onset
                        for chunk in self.pre_roll_buffer:
                            self.audio_buffer.append(chunk)
                        self.pre_roll_buffer.clear()
                        print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Speech detected...", end="", flush=True)

                    self.last_speech_time = current_time
                    self.audio_buffer.append(vad_chunk)

                    # Check max duration
                    if current_time - self.speech_start_time > self.max_speech_duration:
                        self._transcribe_buffer()

                else:
                    # Not speech - add to pre-roll buffer
                    self.pre_roll_buffer.append(vad_chunk)

                if not is_speech and self.is_speaking:
                    # Still accumulate during silence gaps
                    self.audio_buffer.append(vad_chunk)

                    # Check if silence exceeded threshold
                    if current_time - self.last_speech_time > self.silence_duration:
                        speech_duration = self.last_speech_time - self.speech_start_time
                        if speech_duration >= self.min_speech_duration:
                            self._transcribe_buffer()
                        else:
                            # Too short, discard
                            print(" (too short)", flush=True)
                            self._reset_buffer()

    def _transcribe_buffer(self):
        """Transcribe accumulated audio buffer."""
        if not self.audio_buffer:
            self._reset_buffer()
            return

        # Calculate duration
        duration = len(self.audio_buffer) * 512 / self.sample_rate

        # Concatenate audio chunks
        audio = np.concatenate(list(self.audio_buffer))

        # Apply gain and normalize
        if self.audio_gain != 1.0:
            audio = audio * self.audio_gain
            audio = np.clip(audio, -1.0, 1.0)  # Prevent clipping

        # Get whisper model
        model = get_whisper_model(self.whisper_model_size)

        # Transcribe
        segments, info = model.transcribe(
            audio,
            beam_size=5,
            language="en",
            vad_filter=False,  # We already did VAD
        )

        # Collect text
        text = " ".join(segment.text.strip() for segment in segments)

        if text.strip():
            # Check if this is a known artifact/hallucination
            if self.artifact_patterns and is_artifact(text, self.artifact_patterns):
                self.filtered_count += 1
                print(f" (filtered: {text[:30]}{'...' if len(text) > 30 else ''})", flush=True)
                self._reset_buffer()
                return

            timestamp = datetime.now().strftime('%H:%M:%S')
            print(f" transcribing...", end="", flush=True)
            print(f"\n[{timestamp}] ({duration:.1f}s) {text}", flush=True)

            # Save to rotating log file
            if self.log_writer:
                self.log_writer.write(text, duration)

            # Save to database
            if self.db:
                self.db.insert(
                    text=text,
                    duration_sec=duration,
                    device=self.device_name,
                    model=self.whisper_model_size
                )

            # Update stats
            self.transcription_count += 1
            self.total_speech_duration += duration
        else:
            print(" (silence)", flush=True)

        self._reset_buffer()

    def _reset_buffer(self):
        """Reset speech detection state."""
        self.audio_buffer.clear()
        self.is_speaking = False
        self.speech_start_time = None
        self.last_speech_time = None

    def start(self):
        """Start the audio monitor."""
        self.session_start = datetime.now()

        print(f"=" * 50)
        print(f"Audio Monitor - {self.session_start.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"=" * 50)
        print(f"  Device:      {self.device_name}")
        print(f"  Sample rate: {self.sample_rate} Hz")
        print(f"  Model:       {self.whisper_model_size}")
        print(f"  Database:    {self.db.db_path if self.db else 'disabled'}")
        print(f"  Log dir:     {self.log_writer.base_dir if self.log_writer else 'disabled'}")
        print(f"  VAD thresh:  {self.speech_threshold}")
        print(f"  Silence:     {self.silence_duration}s")
        print(f"  Audio gain:  {self.audio_gain}x")
        print(f"  Filter:      {len(self.artifact_patterns)} patterns" if self.artifact_patterns else "  Filter:      disabled")
        print(f"=" * 50)
        print("\nListening... (Ctrl+C to stop)\n")

        self.running = True

        # Start disk space monitor
        if self.disk_monitor:
            self.disk_monitor.start()

        # Start processing thread
        process_thread = threading.Thread(target=self._process_audio, daemon=True)
        process_thread.start()

        try:
            while self.running:
                # Check if device is available before trying to connect (with refresh)
                if not self._check_device_available(refresh=True):
                    if not self._wait_for_device():
                        break  # Stopped while waiting
                    continue

                # Start audio stream with reconnection support
                try:
                    with sd.InputStream(
                        device=self.device,
                        samplerate=self.sample_rate,
                        channels=1,
                        dtype=np.float32,
                        blocksize=self.chunk_samples,
                        callback=self._audio_callback,
                    ):
                        print(f"[{datetime.now().strftime('%H:%M:%S')}] Audio stream started", flush=True)
                        self._stream_active = True
                        last_audio_time = time.time()
                        while self.running:
                            time.sleep(0.5)
                            # Check if we're still receiving audio by checking device availability
                            # The queue can be empty because the processing thread consumed it
                            try:
                                if self.device is None:
                                    info = sd.query_devices(kind='input')
                                else:
                                    info = sd.query_devices(self.device)
                                if info['max_input_channels'] == 0:
                                    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Device disconnected", flush=True)
                                    break
                            except Exception:
                                print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Device disconnected", flush=True)
                                break
                        self._stream_active = False
                except sd.PortAudioError as e:
                    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Audio error: {e}", flush=True)
                    if self.running:
                        # Wait before retry
                        time.sleep(2)
                except Exception as e:
                    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Stream error: {e}", flush=True)
                    if self.running:
                        time.sleep(2)

        except KeyboardInterrupt:
            print("\n\nStopping...")
        finally:
            self.running = False
            process_thread.join(timeout=2)

            # Print stats
            session_duration = (datetime.now() - self.session_start).total_seconds()
            print(f"\n{'=' * 50}")
            print(f"Session Stats")
            print(f"{'=' * 50}")
            print(f"  Duration:       {session_duration/60:.1f} min")
            print(f"  Transcriptions: {self.transcription_count}")
            print(f"  Filtered:       {self.filtered_count}")
            print(f"  Total speech:   {self.total_speech_duration:.1f}s")
            print(f"{'=' * 50}")

            if self.disk_monitor:
                self.disk_monitor.stop()
            if self.log_writer:
                self.log_writer.close()
            if self.db:
                self.db.close()

    def stop(self):
        """Stop the audio monitor."""
        self.running = False


def list_devices():
    """List available audio input devices."""
    print("Available audio input devices:\n")
    devices = sd.query_devices()
    for i, d in enumerate(devices):
        if d['max_input_channels'] > 0:
            marker = " *" if d['name'] == sd.query_devices(kind='input')['name'] else ""
            print(f"  [{i}] {d['name']}{marker}")
            print(f"      Channels: {d['max_input_channels']}, Sample rate: {d['default_samplerate']}")
    print("\n  * = default input device")


def search_transcripts(db_path: str, query: str):
    """Search transcripts in database."""
    db = TranscriptDB(db_path)

    if query:
        results = db.search(query)
        print(f"Search results for '{query}':\n")
    else:
        results = db.recent()
        print("Recent transcripts:\n")

    for row in results:
        id_, timestamp, text, duration = row
        ts = datetime.fromisoformat(timestamp).strftime('%Y-%m-%d %H:%M:%S')
        dur = f"({duration:.1f}s)" if duration else ""
        print(f"[{ts}] {dur} {text[:100]}{'...' if len(text) > 100 else ''}")

    if not results:
        print("No results found.")

    db.close()


def main():
    parser = argparse.ArgumentParser(
        description="Continuous audio monitor with VAD and Whisper transcription",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # List audio devices
  %(prog)s -l

  # Run with iPhone mic, base model, save to DB and hourly logs
  %(prog)s -d 0 -m base --db transcripts.db --logs ./logs

  # Search transcripts
  %(prog)s --db transcripts.db --search "meeting"

  # Show recent transcripts
  %(prog)s --db transcripts.db --search
        """
    )
    parser.add_argument(
        "--list-devices", "-l",
        action="store_true",
        help="List available audio input devices"
    )
    parser.add_argument(
        "--device", "-d",
        type=int,
        default=None,
        help="Audio input device index (use -l to list)"
    )
    parser.add_argument(
        "--model", "-m",
        type=str,
        default="base",
        choices=["tiny", "base", "small", "medium", "large-v2", "large-v3"],
        help="Whisper model size (default: base)"
    )
    parser.add_argument(
        "--db",
        type=str,
        default=None,
        help="SQLite database path for searchable transcripts"
    )
    parser.add_argument(
        "--logs",
        type=str,
        default=None,
        help="Directory for hourly rotating log files"
    )
    parser.add_argument(
        "--threshold", "-t",
        type=float,
        default=0.5,
        help="VAD speech probability threshold (default: 0.5)"
    )
    parser.add_argument(
        "--silence", "-s",
        type=float,
        default=1.0,
        help="Silence duration before end of speech (default: 1.0s)"
    )
    parser.add_argument(
        "--search",
        type=str,
        nargs='?',
        const='',
        help="Search transcripts in database (requires --db)"
    )
    parser.add_argument(
        "--min-free-gb",
        type=float,
        default=5.0,
        help="Minimum free disk space in GB before cleanup (default: 5.0)"
    )
    parser.add_argument(
        "--max-log-age",
        type=int,
        default=21,
        help="Maximum age of logs in days before deletion (default: 21)"
    )
    parser.add_argument(
        "--gain", "-g",
        type=float,
        default=1.0,
        help="Audio gain multiplier before transcription (default: 1.0, try 20-30 for quiet mics)"
    )
    parser.add_argument(
        "--filter-file",
        type=str,
        default=None,
        help="Path to custom artifact filter file (one regex pattern per line)"
    )
    parser.add_argument(
        "--no-filter",
        action="store_true",
        help="Disable artifact filtering entirely"
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Show real-time VAD probability meter"
    )

    args = parser.parse_args()

    if args.list_devices:
        list_devices()
        return

    if args.search is not None:
        if not args.db:
            print("Error: --db is required for --search")
            sys.exit(1)
        search_transcripts(args.db, args.search)
        return

    # Default to enabling both DB and logs if neither specified
    db_path = args.db
    log_dir = args.logs

    monitor = AudioMonitor(
        device=args.device,
        whisper_model=args.model,
        db_path=db_path,
        log_dir=log_dir,
        speech_threshold=args.threshold,
        silence_duration=args.silence,
        min_free_gb=args.min_free_gb,
        max_log_age_days=args.max_log_age,
        audio_gain=args.gain,
        filter_file=args.filter_file,
        no_filter=args.no_filter,
        debug=args.debug,
    )

    monitor.start()


if __name__ == "__main__":
    main()
