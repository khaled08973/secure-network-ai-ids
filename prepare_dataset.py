"""
MIU Team 4 - Part 14: Dataset preparation

Reads (never modifies):
    raw_syslog.csv       <- collector.py (Part 13)
    test_sessions.csv    <- mark.py (test start/end times)
    cli_evidence.csv     <- optional, observations seen only in the CLI

Writes to <base>/dataset/:
    processed_dataset.csv   cleaned records + features + labels + split
    data_dictionary.csv     meaning of every column
    dataset_report.md       counts, cleaning log, label distribution, limitations

Usage:
    python prepare_dataset.py                    # last session = test set
    python prepare_dataset.py --test-sessions S3 S4
"""

import argparse
import os
from pathlib import Path

import pandas as pd

from features import MODEL_FEATURES, NA, SECURITY_EVENT_TYPES, build_features

BASE = Path(os.environ.get("PT_SYSLOG_DIR", r"C:\pt_syslog"))

# Which port each attack scenario targets (from the project document, Part 12)
TARGET_PORTS = {
    "rogue_pc": ("SW1", "FastEthernet0/1"),
    "rogue_switch": ("SW2", "FastEthernet0/3"),
}
ATTACK_SCENARIOS = set(TARGET_PORTS)
LINK_EVENT_TYPES = {"LINK-UPDOWN", "LINK-CHANGED", "LINEPROTO-UPDOWN"}


# --------------------------------------------------------------------------- windows
def load_windows(path, log):
    ts = pd.read_csv(path)
    ts["time"] = pd.to_datetime(ts["time"], errors="coerce")
    bad = ts["time"].isna().sum()
    if bad:
        log.append(f"test_sessions.csv: {bad} mark(s) with an invalid time were ignored.")
        ts = ts.dropna(subset=["time"])
    windows = []
    for (session, scenario), grp in ts.groupby(["session", "scenario"]):
        starts, ends = grp[grp.action == "start"], grp[grp.action == "end"]
        if starts.empty or ends.empty:
            log.append(f"{session}/{scenario}: missing start or end mark -> window ignored.")
            continue
        if len(starts) > 1:
            log.append(f"{session}/{scenario}: {len(starts)} start marks -> earliest start used.")
        if len(ends) > 1:
            log.append(f"{session}/{scenario}: {len(ends)} end marks -> latest end used.")
        notes = "; ".join(n for n in grp["note"].dropna().astype(str) if n.strip())
        windows.append({"session": session, "scenario": scenario,
                        "start": starts.time.min(), "end": ends.time.max(), "note": notes})
    return pd.DataFrame(windows).sort_values("start").reset_index(drop=True)


def assign_windows(df, windows):
    df["session"] = NA
    df["scenario"] = "outside"
    df["window_note"] = ""
    for w in windows.itertuples():
        mask = (df["collected_time"] >= w.start) & (df["collected_time"] <= w.end)
        df.loc[mask, ["session", "scenario", "window_note"]] = [w.session, w.scenario, w.note]
    return df


# --------------------------------------------------------------------------- labels
def label_row(r):
    """Evidence-based label. Returns (label, basis)."""
    if r.scenario == "outside":
        return "unlabeled", "not inside any recorded test window"
    if r.event_type in SECURITY_EVENT_TYPES:
        if r.scenario in ATTACK_SCENARIOS:
            return "suspicious", f"{r.event_type} during {r.scenario} test (direct Syslog evidence)"
        return "suspicious", f"{r.event_type} outside an attack window (unexpected - review)"
    if r.scenario in ATTACK_SCENARIOS:
        dev, port = TARGET_PORTS[r.scenario]
        if r.device == dev and r.interface == port and r.event_type in LINK_EVENT_TYPES:
            return "uncertain", ("link change on the attacked port during the test: cannot tell from "
                                 "Syslog alone if it is the rogue device, the restore, or the recovery")
        return "normal", "administrative event during an attack window, not attack evidence"
    return "normal", "recorded during a normal-activity window"


# --------------------------------------------------------------------------- report helpers
def md_table(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        lines.append("| " + " | ".join(map(str, row)) + " |")
    return "\n".join(lines)


DICTIONARY = [
    ("record_id", "string", "collector", "Unique id of the Syslog record (hash of time, host, priority, message)."),
    ("session", "string", "test_sessions.csv", "Test session (S1, S2, ...). N/A if outside every window."),
    ("scenario", "string", "test_sessions.csv", "normal / rogue_pc / rogue_switch / outside."),
    ("window_note", "string", "test_sessions.csv", "Note written with mark.py (e.g. 'no port-security')."),
    ("run_id", "string", "derived", "Date of collection; one Packet Tracer run (its clock restarts on reopen)."),
    ("collected_at", "datetime", "collector", "Windows time when the collector saved the record."),
    ("event_time", "datetime", "Syslog server", "Time stamped by the Packet Tracer Syslog server."),
    ("event_time_valid", "bool", "derived", "False if the server time could not be parsed."),
    ("latency_ms", "int", "collector", "Delay between export in Packet Tracer and collection."),
    ("origin", "string", "exporter", "event = live; snapshot = re-exported when the module started."),
    ("device", "string", "collector", "R1 / SW1 / SW2 (from the sender IP)."),
    ("host_ip", "string", "Syslog server", "IP address that sent the message."),
    ("facility", "string", "parsed", "Cisco facility, e.g. LINK, PORT_SECURITY."),
    ("severity", "int", "parsed", "Cisco severity 0 (worst) .. 7."),
    ("mnemonic", "string", "parsed", "Cisco mnemonic, e.g. PSECURE_VIOLATION."),
    ("event_type", "string", "parsed", "facility-mnemonic, e.g. LINK-UPDOWN."),
    ("interface", "string", "parsed", "Interface named in the message; short forms (0/3) kept as written."),
    ("interface_type", "string", "parsed", "FastEthernet / Serial / ... / short_form / N/A."),
    ("link_state", "string", "parsed", "up / down / admin_down / N/A."),
    ("mac_in_message", "string", "parsed", "MAC address in the message (port-security events), else N/A."),
    ("has_mac", "int", "feature", "1 if the message contains a MAC address."),
    ("is_security_event", "int", "feature", "1 for PSECURE_VIOLATION, BLOCK_BPDUGUARD or ERR_DISABLE."),
    ("secs_since_prev_device", "float", "feature", "Seconds since the previous event of the same device (3600 if none)."),
    ("secs_since_prev_same_type", "float", "feature", "Seconds since the previous event of the same type on the same device (3600 if none)."),
    ("count_device_60s", "int", "feature", "Events from the same device in the last 60 s (incl. this one)."),
    ("count_same_type_60s", "int", "feature", "Events of the same type on the same device in the last 60 s."),
    ("count_security_60s", "int", "feature", "Security events on the same device in the last 60 s."),
    ("message_text", "string", "parsed", "Message body after the %FACILITY-SEV-MNEMONIC prefix."),
    ("message", "string", "Syslog server", "Original message as received."),
    ("label", "string", "labeling", "normal / suspicious / uncertain / unlabeled."),
    ("label_basis", "string", "labeling", "Why the label was given (evidence used)."),
    ("split", "string", "split", "train / test / none (unlabeled or uncertain rows are not used)."),
]


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(BASE))
    ap.add_argument("--test-sessions", nargs="*", default=None,
                    help="sessions held out for testing (default: the last session)")
    args = ap.parse_args()
    base = Path(args.base)
    out_dir = base / "dataset"
    out_dir.mkdir(parents=True, exist_ok=True)
    log = []

    raw = pd.read_csv(base / "raw_syslog.csv", dtype=str, keep_default_na=False)
    n_raw = len(raw)
    log.append(f"Loaded raw_syslog.csv: {n_raw} records (file left unchanged).")

    # ---- cleaning / validation
    dup_ids = raw.duplicated("record_id").sum()
    if dup_ids:
        raw = raw.drop_duplicates("record_id")
    log.append(f"Duplicate record_id: {dup_ids} (removed).")

    dup_content = raw.duplicated(["pt_datetime", "host_ip", "message"]).sum()
    if dup_content:
        raw = raw.drop_duplicates(["pt_datetime", "host_ip", "message"])
    log.append(f"Duplicate content (same server time + host + message): {dup_content} (removed).")

    missing = {c: int((raw[c].str.strip().isin(["", NA])).sum()) for c in raw.columns}
    missing = {c: v for c, v in missing.items() if v}

    raw["latency_ms"] = pd.to_numeric(raw["latency_ms"], errors="coerce")
    df = build_features(raw)

    bad_collect = int(df["collected_time"].isna().sum())
    bad_event = int((~df["event_time_valid"]).sum())
    unparsed = int((~df["parse_ok"].astype(bool)).sum())
    unknown_dev = int((df["device"] == NA).sum())
    snapshots = int((df["origin"] == "snapshot").sum())
    high_latency = int((df["latency_ms"] > 5000).sum())
    log.append(f"Invalid collected_at: {bad_collect}; invalid server time: {bad_event} "
               f"(ordering falls back to collected_at).")
    log.append(f"Messages not matching %FACILITY-SEV-MNEMONIC: {unparsed} (kept, fields = N/A).")
    log.append(f"Records from an unknown device IP: {unknown_dev}.")
    log.append(f"Snapshot records (re-exported at module start): {snapshots}; "
               f"latency > 5 s: {high_latency} (collector was not running yet - not a detection delay).")
    log.append("seq_no / device_timestamp are N/A by design: Packet Tracer does not support "
               "'service sequence-numbers' and the server stores the time separately.")

    # ---- windows + labels
    windows = load_windows(base / "test_sessions.csv", log)
    df = assign_windows(df, windows)
    lab = df.apply(label_row, axis=1, result_type="expand")
    df["label"], df["label_basis"] = lab[0], lab[1]

    sessions = sorted(s for s in df["session"].unique() if s != NA)
    test_sessions = args.test_sessions or (sessions[-1:] if sessions else [])
    usable = df["label"].isin(["normal", "suspicious"])
    df["split"] = "none"
    df.loc[usable & df["session"].isin(test_sessions), "split"] = "test"
    df.loc[usable & ~df["session"].isin(test_sessions), "split"] = "train"
    log.append(f"Split by session (no record of a test session is used for training): "
               f"test = {test_sessions}, train = {[s for s in sessions if s not in test_sessions]}.")

    # ---- write processed dataset
    cols = ["record_id", "session", "scenario", "window_note", "run_id", "collected_at", "event_time",
            "event_time_valid", "latency_ms", "origin", "device", "host_ip", "facility", "severity",
            "mnemonic", "event_type", "interface", "interface_type", "link_state", "mac_in_message",
            *[c for c in MODEL_FEATURES if c not in ("device", "event_type", "interface_type",
                                                    "link_state", "severity")],
            "message_text", "message", "label", "label_basis", "split"]
    df[cols].to_csv(out_dir / "processed_dataset.csv", index=False)

    pd.DataFrame(DICTIONARY, columns=["column", "type", "source", "description"]).to_csv(
        out_dir / "data_dictionary.csv", index=False)

    # ---- CLI-only evidence (kept separate, never turned into Syslog rows)
    cli_path = base / "cli_evidence.csv"
    cli = pd.read_csv(cli_path) if cli_path.exists() else pd.DataFrame()

    # ---- report
    by_session = (df.groupby(["session", "scenario", "label"]).size()
                  .unstack(fill_value=0).reset_index())
    by_split = df[df.split != "none"].groupby(["split", "label"]).size().unstack(fill_value=0).reset_index()
    by_type = (df.groupby(["event_type", "label"]).size().unstack(fill_value=0).reset_index())
    win_tbl = windows.assign(start=windows.start.dt.strftime("%Y-%m-%d %H:%M:%S"),
                             end=windows.end.dt.strftime("%Y-%m-%d %H:%M:%S"))
    tr = {k: int(v) for k, v in df[df.split == "train"].label.value_counts().items()}
    te = {k: int(v) for k, v in df[df.split == "test"].label.value_counts().items()}

    report = f"""# Part 14 - Dataset Report

Generated by `prepare_dataset.py` from `raw_syslog.csv` ({n_raw} records) and `test_sessions.csv`.
The raw file is never modified; everything below is in `dataset/processed_dataset.csv`.

## 1. Record counts
| Item | Count |
|---|---|
| Raw records | {n_raw} |
| Records after cleaning | {len(df)} |
| Labeled normal | {(df.label == 'normal').sum()} |
| Labeled suspicious | {(df.label == 'suspicious').sum()} |
| Uncertain (excluded from train/test) | {(df.label == 'uncertain').sum()} |
| Unlabeled - outside test windows | {(df.label == 'unlabeled').sum()} |

## 2. Test windows (from mark.py)
{md_table(win_tbl)}

## 3. Cleaning and preprocessing log
""" + "\n".join(f"- {x}" for x in log) + f"""

Missing values in the raw file (empty or N/A):

{md_table(pd.DataFrame(list(missing.items()), columns=['column', 'missing'])) if missing else 'None.'}

## 4. Labeling rules (evidence-based)
| Rule | Label |
|---|---|
| PSECURE_VIOLATION, BLOCK_BPDUGUARD or ERR_DISABLE inside a rogue_pc / rogue_switch window | suspicious |
| Link / line-protocol change on the attacked port (SW1 Fa0/1 for rogue_pc, SW2 Fa0/3 for rogue_switch) inside the attack window | uncertain |
| Any other event inside a test window | normal |
| Event outside every test window | unlabeled |

Uncertain rows are kept in the file but not used for training or scoring: Syslog alone cannot tell
whether a link change on the attacked port came from plugging in the rogue device, restoring the
legitimate device, or recovering an err-disabled port. No Syslog rows were created from CLI output.

## 5. Label distribution per session
{md_table(by_session)}

## 6. Train / test split (by session, to avoid leakage)
{md_table(by_split) if len(by_split) else 'No usable rows.'}

Train: {tr} - Test: {te}

## 7. Events by type
{md_table(by_type)}

## 8. Features
Categorical: device, event_type, interface_type, link_state.
Numeric: severity, has_mac, is_security_event, secs_since_prev_device, secs_since_prev_same_type,
count_same_type_60s, count_device_60s, count_security_60s.
All time features are causal (computed only from earlier events of the same device in the same
Packet Tracer run), so the live IDS can compute them the same way. See `data_dictionary.csv`.

## 9. CLI-only evidence (kept separate)
{md_table(cli) if len(cli) else 'No cli_evidence.csv found.'}

## 10. Limitations
- Small dataset from a simulator; Packet Tracer emits a limited set of Syslog message types.
- Strong class imbalance in S1: the rogue switch stayed connected ~13 min with port security on,
  producing one PSECURE_VIOLATION every ~2 s (BPDU interval).
- In S1 BPDU Guard never fired because port security blocked the rogue switch first; in S2 port
  security on SW2 Fa0/3 was disabled temporarily (Part 12.3 note) and BPDU Guard fired within 2 s.
- Security events are visible by their mnemonic, so a simple rule already separates most attacks;
  the model must be compared against that baseline (Part 15).
- Packet Tracer's clock restarts when the file is reopened; time features are computed per run.
- seq_no and device_timestamp are not available in Packet Tracer Syslog records.
"""
    (out_dir / "dataset_report.md").write_text(report, encoding="utf-8")

    print(f"processed rows: {len(df)}  -> {out_dir}")
    print(df.groupby(["session", "scenario", "label"]).size().to_string())
    print("train:", tr, " test:", te)


if __name__ == "__main__":
    main()
