# Audio Monitor

Continuous audio monitoring with VAD (Voice Activity Detection) and Whisper transcription. Captures speech from any microphone (including iPhone via Continuity Camera), transcribes in real-time, and stores to SQLite + hourly rotated text files.

## Features

- **Real-time transcription** using faster-whisper
- **Voice Activity Detection** using Silero VAD (<1ms latency)
- **5-second pre-roll buffer** captures speech onset before VAD triggers
- **Artifact filtering** removes Whisper hallucinations (YouTube outros, subtitles, etc.)
- **SQLite storage** with full-text search (FTS5)
- **Hourly log rotation** with dated directories
- **iPhone support** via Continuity Camera (liquidstem)
- **Auto-reconnection** when device disconnects/reconnects
- **Disk space monitoring** with automatic cleanup of old logs
- **Audio gain amplification** for low-volume inputs
- **Runs as macOS launchd service** (auto-start on boot)

## Requirements

```bash
pip install sounddevice numpy torch torchaudio faster-whisper soundfile
```

## Usage

### List audio devices

```bash
python audio_monitor.py -l
```

### Run the monitor

```bash
# Basic usage with iPhone mic
python audio_monitor.py -d 0 -m medium --db transcripts.db --logs ./logs

# With all options
python audio_monitor.py \
  --device 0 \
  --model medium \
  --db transcripts.db \
  --logs ./logs \
  --threshold 0.5 \
  --silence 1.0 \
  --gain 25 \
  --min-free-gb 5.0 \
  --max-log-age 21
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
| `--model` | `-m` | base | Whisper model: tiny, base, small, medium, large-v2 |
| `--db` | - | - | SQLite database path |
| `--logs` | - | - | Directory for hourly log files |
| `--threshold` | `-t` | 0.5 | VAD speech probability threshold |
| `--silence` | `-s` | 1.0 | Silence duration before end of speech (seconds) |
| `--gain` | - | 1.0 | Audio gain multiplier (e.g., 25 for quiet mics) |
| `--min-free-gb` | - | 5.0 | Minimum free disk space before cleanup |
| `--max-log-age` | - | 21 | Delete logs older than N days |
| `--search` | - | - | Search transcripts in database |
| `--filter-file` | - | - | Custom artifact filter patterns file |
| `--no-filter` | - | - | Disable artifact filtering |
| `--debug` | - | - | Show real-time VAD meter |

## Model Selection

We tested all Whisper models on controlled recordings in English and Russian to find the best balance of speed and accuracy.

### Test Setup

- **Microphone**: iPhone via Continuity Camera (liquidstem)
- **Sample rate**: 16kHz
- **Audio level**: ~7-11% peak amplitude (typical for this setup)
- **Preprocessing**: 25x gain amplification before transcription

### Test Passages

**English:**
> The quick brown fox jumps over the lazy dog. She sells seashells by the seashore. Peter Piper picked a peck of pickled peppers. How much wood would a woodchuck chuck if a woodchuck could chuck wood?

**Russian:**
> Съешь ещё этих мягких французских булок, да выпей чаю. Широкая электрификация южных губерний даст мощный толчок подъёму сельского хозяйства. Карл у Клары украл кораллы, а Клара у Карла украла кларнет.

### Results

#### English Transcription

| Model | Output | Errors |
|-------|--------|--------|
| tiny | "pack of pickled paper", "woodpecker chuck" | 2 |
| base | "pack of pickled peppers", "woodpecker chuck" | 1 |
| small | "pack of pickled peppers", "woodpecker chuck" | 1 |
| medium | "pack of pickled peppers", "woodpecker/woodhuck" | 1 |
| large-v2 | "pack of pickled peppers", "woodpecker/woodhog" | 1 |

#### Russian Transcription

| Model | Key Phrases | Quality |
|-------|-------------|---------|
| tiny | "процесских булок" (wrong), garbled ending | Poor |
| base | "процусских булок", repetitive errors | Fair |
| small | "французских булок" (correct), minor errors | Good |
| **medium** | All phrases correct | **Excellent** |
| large-v2 | All phrases correct | Excellent |

### Recommendation

**Use `medium` model** for the best balance:

- Significantly better Russian accuracy than smaller models
- Proper punctuation and capitalization
- No improvement from large-v2 on these samples
- Acceptable speed for real-time transcription (~15s processing per segment)

For English-only with maximum speed, `base` is sufficient.

## macOS launchd Service

Create `~/Library/LaunchAgents/com.yourname.audio-monitor.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.yourname.audio-monitor</string>

    <key>ProgramArguments</key>
    <array>
        <string>/path/to/python</string>
        <string>/path/to/audio_monitor.py</string>
        <string>--db</string>
        <string>/path/to/transcripts.db</string>
        <string>--logs</string>
        <string>/path/to/logs</string>
        <string>-d</string>
        <string>0</string>
        <string>--gain</string>
        <string>25</string>
        <string>--model</string>
        <string>medium</string>
    </array>

    <key>RunAtLoad</key>
    <true/>

    <key>KeepAlive</key>
    <true/>

    <key>EnvironmentVariables</key>
    <dict>
        <key>PYTHONUNBUFFERED</key>
        <string>1</string>
    </dict>
</dict>
</plist>
```

Load/unload:
```bash
launchctl load ~/Library/LaunchAgents/com.yourname.audio-monitor.plist
launchctl unload ~/Library/LaunchAgents/com.yourname.audio-monitor.plist
```

## Preventing Sleep for Continuity Camera

When using iPhone as a microphone via Continuity Camera, macOS may disconnect the device if the display sleeps. To prevent this, install a `caffeinate` launch agent that keeps the system awake.

Create `~/Library/LaunchAgents/com.user.caffeinate.plist`:

```xml
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>Label</key>
    <string>com.user.caffeinate</string>
    <key>ProgramArguments</key>
    <array>
        <string>/usr/bin/caffeinate</string>
        <string>-d</string>
        <string>-i</string>
        <string>-s</string>
    </array>
    <key>RunAtLoad</key>
    <true/>
    <key>KeepAlive</key>
    <true/>
</dict>
</plist>
```

Flags:
- `-d` - Prevents display from sleeping
- `-i` - Prevents system from idle sleeping
- `-s` - Prevents system sleep when on AC power

Load/unload:
```bash
launchctl load ~/Library/LaunchAgents/com.user.caffeinate.plist
launchctl unload ~/Library/LaunchAgents/com.user.caffeinate.plist
```

Verify it's running:
```bash
pgrep -l caffeinate
launchctl list | grep caffeinate
```

## Tools

### record_test.py

Test recording utility with clear status indicators:

```bash
# List devices
python tools/record_test.py --list

# Fixed duration recording
python tools/record_test.py -d 0 -t 20 -o test.wav

# Russian test passage
python tools/record_test.py -d 0 -t 20 --lang ru -o test_ru.wav

# Interactive mode (press ENTER to start/stop)
python tools/record_test.py -d 0 -i
```

### show_transcripts.py

View and search transcripts from the database.

## Output Structure

```
audio-monitor/
├── audio_monitor.py
├── transcripts.db          # SQLite with FTS5 search
├── tools/
│   ├── record_test.py
│   ├── show_transcripts.py
│   └── diarize_test.py
└── logs/
    └── 2025-12-05/
        ├── 00.txt          # midnight-1am
        ├── 01.txt          # 1am-2am
        └── ...
```

### Log file format

```
# Transcript log started at 2025-12-05T14:00:00
# Hour: 2025-12-05 14:00 - 14:59

[14:05:12] (2.3s) Hello this is a test
[14:06:30] (4.1s) Another transcription here
```

## Architecture

```
Microphone → sounddevice (16kHz)
                ↓
         Pre-roll buffer (5s circular)
                ↓
         Silero VAD (512 samples)
                ↓
      Speech detected? → prepend pre-roll + buffer
                ↓
      Silence > 1s? → gain amplification
                ↓
         faster-whisper (medium)
                ↓
         Artifact filter (regex patterns)
                ↓
         stdout + SQLite + hourly logs
```

## Artifact Filtering

Whisper can hallucinate common phrases from its training data, especially during silence or low-volume audio. The built-in filter removes:

- YouTube/media outros ("Thanks for watching!", "Subscribe!")
- Subtitle credits ("Translated by...", "Subtitles by...")
- Filler sounds ("Uh-huh", "Hmm", "Um")
- Generic phrases ("Thank you", "Okay", "Yes")
- Music/applause markers

To customize filtering, create `artifact_filter.txt` with one regex pattern per line:

```
^thanks for watching.*$
^subscribe.*$
^your custom pattern$
```

Use `--no-filter` to disable filtering entirely.

## License

MIT
