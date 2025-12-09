#!/usr/bin/env python3
"""
Show recent transcripts from the audio monitor database and log files.
"""

import argparse
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path


def show_from_db(db_path: str, limit: int = 20, search: str = None, hours: int = None):
    """Show transcripts from SQLite database."""
    db = Path(db_path)
    if not db.exists():
        print(f"Database not found: {db_path}")
        return

    conn = sqlite3.connect(str(db))
    cursor = conn.cursor()

    if search:
        # Full-text search
        cursor.execute("""
            SELECT t.timestamp, t.duration_sec, t.text
            FROM transcripts t
            JOIN transcripts_fts fts ON t.id = fts.rowid
            WHERE transcripts_fts MATCH ?
            ORDER BY t.timestamp DESC
            LIMIT ?
        """, (search, limit))
        print(f"Search results for '{search}':\n")
    elif hours:
        # Last N hours
        since = (datetime.now() - timedelta(hours=hours)).isoformat()
        cursor.execute("""
            SELECT timestamp, duration_sec, text
            FROM transcripts
            WHERE timestamp > ?
            ORDER BY timestamp ASC
        """, (since,))
        print(f"Transcripts from last {hours} hour(s):\n")
    else:
        # Recent transcripts
        cursor.execute("""
            SELECT timestamp, duration_sec, text
            FROM transcripts
            ORDER BY timestamp DESC
            LIMIT ?
        """, (limit,))
        print(f"Last {limit} transcripts:\n")

    rows = cursor.fetchall()

    if not rows:
        print("No transcripts found.")
        conn.close()
        return

    # Reverse if showing recent (so oldest first)
    if not hours and not search:
        rows = rows[::-1]

    for timestamp, duration, text in rows:
        try:
            ts = datetime.fromisoformat(timestamp).strftime('%Y-%m-%d %H:%M:%S')
        except:
            ts = timestamp
        dur = f"({duration:.1f}s)" if duration else ""
        print(f"[{ts}] {dur} {text}")

    print(f"\n--- {len(rows)} transcript(s) ---")
    conn.close()


def show_from_logs(log_dir: str, hours: int = 1):
    """Show transcripts from hourly log files."""
    logs = Path(log_dir)
    if not logs.exists():
        print(f"Log directory not found: {log_dir}")
        return

    now = datetime.now()

    print(f"Log files from last {hours} hour(s):\n")

    files_shown = 0
    for h in range(hours):
        target = now - timedelta(hours=h)
        log_file = logs / target.strftime("%Y-%m-%d") / f"{target.strftime('%H')}.txt"

        if log_file.exists():
            print(f"=== {log_file.name} ({target.strftime('%Y-%m-%d %H:00')}) ===")
            print(log_file.read_text())
            files_shown += 1

    if files_shown == 0:
        print("No log files found for the specified time range.")


def show_stats(db_path: str):
    """Show database statistics."""
    db = Path(db_path)
    if not db.exists():
        print(f"Database not found: {db_path}")
        return

    conn = sqlite3.connect(str(db))
    cursor = conn.cursor()

    # Total count
    cursor.execute("SELECT COUNT(*) FROM transcripts")
    total = cursor.fetchone()[0]

    # Total duration
    cursor.execute("SELECT SUM(duration_sec) FROM transcripts")
    total_duration = cursor.fetchone()[0] or 0

    # Today's count
    today = datetime.now().strftime("%Y-%m-%d")
    cursor.execute("SELECT COUNT(*) FROM transcripts WHERE timestamp LIKE ?", (f"{today}%",))
    today_count = cursor.fetchone()[0]

    # First and last
    cursor.execute("SELECT MIN(timestamp), MAX(timestamp) FROM transcripts")
    first, last = cursor.fetchone()

    print("=== Database Stats ===")
    print(f"  Total transcripts: {total}")
    print(f"  Total speech time: {total_duration/60:.1f} min")
    print(f"  Today's count:     {today_count}")
    if first:
        print(f"  First transcript:  {first}")
        print(f"  Last transcript:   {last}")

    conn.close()


def main():
    parser = argparse.ArgumentParser(
        description="Show transcripts from audio monitor",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Show last 20 transcripts
  %(prog)s

  # Show last 50 transcripts
  %(prog)s -n 50

  # Show transcripts from last 2 hours
  %(prog)s --hours 2

  # Search for keyword
  %(prog)s --search "meeting"

  # Show log files from last hour
  %(prog)s --logs

  # Show database stats
  %(prog)s --stats
        """
    )
    parser.add_argument(
        "-n", "--limit",
        type=int,
        default=20,
        help="Number of recent transcripts to show (default: 20)"
    )
    parser.add_argument(
        "--hours",
        type=int,
        default=None,
        help="Show transcripts from last N hours"
    )
    parser.add_argument(
        "--search", "-s",
        type=str,
        default=None,
        help="Search for keyword in transcripts"
    )
    parser.add_argument(
        "--logs",
        action="store_true",
        help="Show raw log files instead of database"
    )
    parser.add_argument(
        "--stats",
        action="store_true",
        help="Show database statistics"
    )
    parser.add_argument(
        "--db",
        type=str,
        default="~/ai_projects/audio-monitor/transcripts.db",
        help="Database path"
    )
    parser.add_argument(
        "--log-dir",
        type=str,
        default="~/ai_projects/audio-monitor/logs",
        help="Log directory path"
    )

    args = parser.parse_args()

    db_path = Path(args.db).expanduser()
    log_dir = Path(args.log_dir).expanduser()

    if args.stats:
        show_stats(str(db_path))
    elif args.logs:
        show_from_logs(str(log_dir), hours=args.hours or 1)
    else:
        show_from_db(str(db_path), limit=args.limit, search=args.search, hours=args.hours)


if __name__ == "__main__":
    main()
