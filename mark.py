"""
MIU Team 4 - Test session marker (Part 14 preparation)

Records WHEN each test happened, using the same Windows clock that
collector.py uses for `collected_at`. Later, prepare_dataset.py uses these
time windows (plus the actual Syslog evidence) to label the records.

Usage (from C:\\pt_syslog):
    python mark.py S1 normal start
    python mark.py S1 normal end
    python mark.py S1 rogue_pc start      "optional note"
    python mark.py S1 rogue_pc end
    python mark.py S1 rogue_switch start
    python mark.py S1 rogue_switch end
    python mark.py show                    # print everything recorded so far

Session ids: S1, S2, S3, ...   Scenarios: normal, rogue_pc, rogue_switch
"""

import csv
import os
import sys
from datetime import datetime
from pathlib import Path

BASE = Path(os.environ.get("PT_SYSLOG_DIR", r"C:\pt_syslog"))
FILE = BASE / "test_sessions.csv"
SCENARIOS = {"normal", "rogue_pc", "rogue_switch"}
ACTIONS = {"start", "end"}
COLUMNS = ["session", "scenario", "action", "time", "note"]


def show():
    if not FILE.exists():
        print("No marks yet.")
        return
    with open(FILE, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            print(f"{row['session']:<4} {row['scenario']:<13} {row['action']:<6} {row['time']}  {row['note']}")


def last_open(session, scenario):
    """Return True if this scenario was started in this session and not ended yet."""
    if not FILE.exists():
        return False
    state = False
    with open(FILE, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["session"] == session and row["scenario"] == scenario:
                state = row["action"] == "start"
    return state


def main(argv):
    if len(argv) == 1 and argv[0].lower() == "show":
        show()
        return 0
    if len(argv) < 3:
        print(__doc__)
        return 1

    session, scenario, action = argv[0].upper(), argv[1].lower(), argv[2].lower()
    note = " ".join(argv[3:])

    if not (session.startswith("S") and session[1:].isdigit()):
        print("Session must look like S1, S2, S3 ...")
        return 1
    if scenario not in SCENARIOS:
        print("Scenario must be one of:", ", ".join(sorted(SCENARIOS)))
        return 1
    if action not in ACTIONS:
        print("Action must be start or end")
        return 1

    is_open = last_open(session, scenario)
    if action == "start" and is_open:
        print(f"WARNING: {session} {scenario} is already started (no end yet). Recording anyway.")
    if action == "end" and not is_open:
        print(f"WARNING: {session} {scenario} was not started. Recording anyway.")

    BASE.mkdir(parents=True, exist_ok=True)
    new_file = not FILE.exists()
    now = datetime.now().isoformat(timespec="milliseconds")
    with open(FILE, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        if new_file:
            w.writeheader()
        w.writerow({"session": session, "scenario": scenario, "action": action, "time": now, "note": note})
    print(f"OK  {session}  {scenario}  {action}  {now}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
