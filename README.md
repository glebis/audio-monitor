# Audio Monitor

Continuous audio monitoring with VAD (Voice Activity Detection) and Whisper transcription. Captures speech from any microphone (including iPhone via Continuity Camera), transcribes in real-time, and stores to SQLite + hourly rotated text files.

## Features

- **Real-time transcription** using faster-whisper
- **Voice Activity Detection** using Silero VAD (<1ms latency)
- **SQLite storage** with full-text search (FTS5)
- **Hourly log rotation** with dated directories
- **iPhone support** via Continuity Camera (liquidstem)

## Requirements

```bash
pip install sounddevice numpy torch torchaudio faster-whisper
```

## Usage

### List audio devices

```bash
python audio_monitor.py -l
```

### Run the monitor

```bash
# Basic usage with iPhone mic
python audio_monitor.py -d 0 -m base --db transcripts.db --logs ./logs

# With all options
python audio_monitor.py \
  --device 0 \
  --model base \
  --db transcripts.db \
  --logs ./logs \
  --threshold 0.5 \
  --silence 1.0
```

### Search transcripts

```bash
# Search for keyword
python audio_monitor.py --db transcripts.db --search "meeting"

# Show recent transcripts
python audio_monitor.py --db transcripts.db --search
```

## Options

| Option | Short | Default | Description |
|--------|-------|---------|-------------|
| `--list-devices` | `-l` | - | List available audio input devices |
| `--device` | `-d` | default | Audio input device index |
| `--model` | `-m` | base | Whisper model: tiny, base, small, medium, large-v2, large-v3 |
| `--db` | - | - | SQLite database path |
| `--logs` | - | - | Directory for hourly log files |
| `--threshold` | `-t` | 0.5 | VAD speech probability threshold |
| `--silence` | `-s` | 1.0 | Silence duration before end of speech (seconds) |
| `--search` | - | - | Search transcripts in database |

## Output Structure

```
audio-monitor/
├── audio_monitor.py
├── transcripts.db          # SQLite with FTS5 search
└── logs/
    └── 2025-12-05/
        ├── 00.txt          # midnight-1am
        ├── 01.txt          # 1am-2am
        ├── ...
        └── 23.txt          # 11pm-midnight
```

### Log file format

```
# Transcript log started at 2025-12-05T14:00:00
# Hour: 2025-12-05 14:00 - 14:59

[14:05:12] (2.3s) Hello this is a test
[14:06:30] (4.1s) Another transcription here
```

## Model Comparison

| Model | Speed | Accuracy | VRAM |
|-------|-------|----------|------|
| tiny | Fastest | Basic | ~1GB |
| base | Fast | Good | ~1GB |
| small | Medium | Better | ~2GB |
| medium | Slow | Great | ~5GB |
| large-v3 | Slowest | Best | ~10GB |

## Architecture

```
Microphone → sounddevice (16kHz)
                ↓
         Silero VAD (512 samples)
                ↓
      Speech detected? → buffer
                ↓
      Silence > 1s? → faster-whisper
                ↓
         stdout + SQLite + hourly logs
```

## License

MIT
