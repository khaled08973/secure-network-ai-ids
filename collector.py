"""
MIU Team 4 - Syslog Collector (Part 13)

Watches the inbox folder written by the Packet Tracer Script Module
(exporter.js) and appends every new Syslog record to raw_syslog.csv.

- No manual copying: runs in a loop and picks up new files automatically.
- No duplicates across polling and restarts: the CSV itself is the source
  of truth (record_ids are reloaded from it on start).
- Legitimate repeated events are kept: with `service sequence-numbers`
  every message is different, so it gets a different record_id.
- Missing fields are written as "N/A" (never invented).
- Incomplete / broken files are retried, then moved to failed/.

Usage:
    python collector.py            # run forever (Ctrl+C to stop)
    python collector.py --once     # process the inbox once and exit

The base folder defaults to C:\\pt_syslog and can be changed with the
PT_SYSLOG_DIR environment variable.
"""

import csv
import hashlib
import json
import logging
import os
import re
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------- settings
BASE = Path(os.environ.get("PT_SYSLOG_DIR", r"C:\pt_syslog"))
INBOX = BASE / "inbox"
PROCESSED = BASE / "processed"
FAILED = BASE / "failed"
CSV_FILE = BASE / "raw_syslog.csv"
LOG_FILE = BASE / "collector.log"

POLL_SECONDS = 1.0
MAX_READ_ATTEMPTS = 5
BROKEN_FILE_MAX_AGE = 30   # seconds; an unreadable file older than this goes to failed/
NA = "N/A"

# Known management / interface IPs -> device name (edit if needed)
DEVICE_BY_IP = {
    "192.168.10.1": "R1",
    "10.1.1.1": "R1",
    "192.168.10.2": "SW1",
    "192.168.20.2": "SW2",
}

CSV_COLUMNS = [
    "record_id", "collected_at", "exported_at", "latency_ms", "origin",
    "pt_datetime", "host_ip", "device", "priority",
    "seq_no", "device_timestamp", "facility", "severity", "mnemonic",
    "message_text", "message", "source_file", "raw_json",
]

# Cisco IOS syslog format, e.g.
#   000045: *Dec  8 23:10:05.123: %LINK-3-UPDOWN: Interface Serial0/1/0, changed state to down
CISCO_RE = re.compile(
    r"^\s*(?:(?P<seq>\d+):\s*)?"
    r"(?P<ts>[^%]*?)\s*:?\s*"
    r"%(?P<facility>[A-Z0-9_]+)-(?P<severity>[0-7])-(?P<mnemonic>[A-Z0-9_]+)\s*:\s*"
    r"(?P<text>.*)$",
    re.DOTALL,
)


# ---------------------------------------------------------------- helpers
def setup_logging():
    BASE.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(LOG_FILE, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )


def na(value):
    if value is None:
        return NA
    value = str(value).strip()
    return value if value else NA


def make_record_id(rec):
    key = "|".join(na(rec.get(k)) for k in ("pt_datetime", "host_ip", "priority", "message"))
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:20]


def parse_cisco(message):
    out = {"seq_no": NA, "device_timestamp": NA, "facility": NA,
           "severity": NA, "mnemonic": NA, "message_text": na(message)}
    if not message:
        return out
    m = CISCO_RE.match(message)
    if not m:
        return out
    ts = (m.group("ts") or "").strip().lstrip("*.").strip().rstrip(":").strip()
    out.update(
        seq_no=na(m.group("seq")),
        device_timestamp=na(ts),
        facility=m.group("facility"),
        severity=m.group("severity"),
        mnemonic=m.group("mnemonic"),
        message_text=na(m.group("text")),
    )
    return out


def load_seen_ids():
    seen = set()
    if not CSV_FILE.exists():
        return seen
    with open(CSV_FILE, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rid = (row.get("record_id") or "").strip()
            if rid:
                seen.add(rid)
    return seen


def safe_move(src, dst_dir):
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / src.name
    i = 1
    while dst.exists():
        dst = dst_dir / f"{src.stem}_{i}{src.suffix}"
        i += 1
    shutil.move(str(src), str(dst))


# ---------------------------------------------------------------- collector
class Collector:
    def __init__(self):
        for d in (INBOX, PROCESSED, FAILED):
            d.mkdir(parents=True, exist_ok=True)
        self.seen = load_seen_ids()
        self.attempts = {}
        self.stats = {"new": 0, "duplicates": 0, "failed": 0}
        new_file = not CSV_FILE.exists() or CSV_FILE.stat().st_size == 0
        self.csv_handle = open(CSV_FILE, "a", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.csv_handle, fieldnames=CSV_COLUMNS)
        if new_file:
            self.writer.writeheader()
            self.csv_handle.flush()
        logging.info("collector started | base=%s | known records=%d", BASE, len(self.seen))

    def close(self):
        self.csv_handle.close()
        logging.info("collector stopped | new=%d duplicates=%d failed=%d",
                     self.stats["new"], self.stats["duplicates"], self.stats["failed"])

    def read_json(self, path):
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            raise ValueError("empty file (maybe still being written)")
        data = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("JSON is not an object")
        return data, text

    def handle_file(self, path):
        try:
            rec, raw = self.read_json(path)
        except (ValueError, OSError) as e:
            n = self.attempts.get(path.name, 0) + 1
            self.attempts[path.name] = n
            try:
                age = time.time() - path.stat().st_mtime
            except OSError:
                age = 0
            if n >= MAX_READ_ATTEMPTS or age > BROKEN_FILE_MAX_AGE:
                logging.warning("giving up on %s after %d attempts: %s", path.name, n, e)
                self.attempts.pop(path.name, None)
                self.stats["failed"] += 1
                safe_move(path, FAILED)
            return

        self.attempts.pop(path.name, None)
        rid = make_record_id(rec)

        if rid in self.seen:
            self.stats["duplicates"] += 1
            safe_move(path, PROCESSED)
            return

        now = datetime.now()
        latency = NA
        try:
            latency = int(now.timestamp() * 1000 - float(rec["exported_ms"]))
        except (KeyError, TypeError, ValueError):
            pass

        host_ip = na(rec.get("host_ip"))
        row = {
            "record_id": rid,
            "collected_at": now.isoformat(timespec="milliseconds"),
            "exported_at": na(rec.get("exported_at")),
            "latency_ms": latency,
            "origin": na(rec.get("origin")),
            "pt_datetime": na(rec.get("pt_datetime")),
            "host_ip": host_ip,
            "device": DEVICE_BY_IP.get(host_ip, NA),
            "priority": na(rec.get("priority")),
            "message": na(rec.get("message")),
            "source_file": path.name,
            "raw_json": raw,
        }
        row.update(parse_cisco(rec.get("message")))

        # write first, then remember, then move -> safe if we crash in between
        self.writer.writerow(row)
        self.csv_handle.flush()
        os.fsync(self.csv_handle.fileno())
        self.seen.add(rid)
        self.stats["new"] += 1
        safe_move(path, PROCESSED)
        logging.info("NEW %s | %s | %s", rid, row["device"], row["message"][:90])

    def poll_once(self):
        try:
            files = sorted(INBOX.glob("*.json"))
        except OSError as e:
            logging.error("cannot read inbox: %s", e)
            return
        for path in files:
            try:
                self.handle_file(path)
            except Exception as e:  # keep running whatever happens
                logging.exception("unexpected error on %s: %s", path.name, e)

    def run(self, once=False):
        try:
            while True:
                self.poll_once()
                if once:
                    break
                time.sleep(POLL_SECONDS)
        except KeyboardInterrupt:
            logging.info("Ctrl+C received")
        finally:
            self.close()


if __name__ == "__main__":
    setup_logging()
    Collector().run(once="--once" in sys.argv)
