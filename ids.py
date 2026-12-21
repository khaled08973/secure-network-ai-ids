"""
MIU Team 4 - Part 16: Real-time intrusion detection

Watches raw_syslog.csv (filled live by collector.py), runs every NEW record through
the SAME feature pipeline used in training (features.py) and the saved model
(models/ids_model.joblib), and raises alerts.

Outputs (in <base>):
    ids_alerts.csv        one row per alert (suspicious events only)
    ids_predictions.csv   every processed event with its score (used in Part 17)
    ids_state.json        record_ids already processed -> no duplicates after restart
    ids.log               run log

Alert levels (from models/model_metadata.json):
    HIGH   score >= 0.8
    MEDIUM score >= 0.5
Repeated identical alerts (same device, event type, port and MAC) within 60 s are
logged in ids_predictions.csv but NOT written again to ids_alerts.csv (alert flood control).

Usage:
    python ids.py                 # watch for new records (Ctrl+C to stop)
    python ids.py --from-start    # also score the records that already exist
    python ids.py --once          # process what is pending and exit (testing)
"""

import argparse
import csv
import json
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from features import CATEGORICAL_FEATURES, MODEL_FEATURES, NA, NUMERIC_FEATURES, build_features

BASE = Path(os.environ.get("PT_SYSLOG_DIR", r"C:\pt_syslog"))
POLL_SECONDS = 1.0
SUPPRESS_SECONDS = 60

ALERT_COLUMNS = ["alert_id", "detection_time", "event_time", "collected_at", "detection_delay_ms",
                 "device", "source_ip", "event_type", "interface", "mac", "message",
                 "score", "prediction", "alert_level"]
PRED_COLUMNS = ["record_id", "detection_time", "event_time", "collected_at", "device", "source_ip",
                "event_type", "interface", "message", "score", "prediction", "alert_level", "suppressed"]


class IDS:
    def __init__(self, base, from_start):
        self.base = base
        self.raw = base / "raw_syslog.csv"
        self.alerts_file = base / "ids_alerts.csv"
        self.pred_file = base / "ids_predictions.csv"
        self.state_file = base / "ids_state.json"

        meta = json.loads((base / "models" / "model_metadata.json").read_text(encoding="utf-8"))
        self.model = joblib.load(base / "models" / "ids_model.joblib")
        self.threshold = float(meta["threshold"])
        self.levels = sorted(meta["alert_levels"].items(), key=lambda x: -x[1])
        trained_ver = meta["versions"]["scikit-learn"]
        if trained_ver != sklearn.__version__:
            logging.warning("model trained with scikit-learn %s, running %s - retrain if errors appear",
                            trained_ver, sklearn.__version__)

        self.processed = self._load_state()
        self.alerted = self._load_ids(self.alerts_file, "alert_id")
        self.last_alert = {}          # (device, event_type, interface, mac) -> time of last written alert
        self.stats = {"processed": 0, "alerts": 0, "suppressed": 0}

        if not self.processed and not from_start:
            # First run: existing history is the baseline, only NEW records are scored.
            existing = self._read_raw()
            if existing is not None:
                self.processed = set(existing["record_id"])
                self._save_state()
                logging.info("first run: %d existing records marked as history (use --from-start to score them)",
                             len(self.processed))
        logging.info("IDS ready | model trained %s on %s | threshold %.2f | already processed %d",
                     meta["created"], ",".join(meta["trained_on_sessions"]), self.threshold, len(self.processed))

    # ------------------------------------------------------------------ state
    def _load_state(self):
        if self.state_file.exists():
            try:
                return set(json.loads(self.state_file.read_text(encoding="utf-8")))
            except (ValueError, OSError):
                logging.warning("ids_state.json unreadable - rebuilding from ids_predictions.csv")
        return self._load_ids(self.pred_file, "record_id")

    @staticmethod
    def _load_ids(path, col):
        if not path.exists():
            return set()
        try:
            return set(pd.read_csv(path, usecols=[col], dtype=str)[col])
        except (ValueError, OSError, pd.errors.ParserError):
            return set()

    def _save_state(self):
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(sorted(self.processed)), encoding="utf-8")
        os.replace(tmp, self.state_file)

    # ------------------------------------------------------------------ io
    def _read_raw(self):
        if not self.raw.exists():
            return None
        try:
            df = pd.read_csv(self.raw, dtype=str, keep_default_na=False, on_bad_lines="skip")
        except (OSError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
            logging.warning("cannot read raw_syslog.csv yet (%s) - retrying", e)
            return None
        # a row still being written by the collector is incomplete -> skip it this time
        ok = df["record_id"].str.len().eq(20) & df["message"].str.len().gt(0) & df["raw_json"].str.endswith("}")
        return df[ok]

    @staticmethod
    def _append(path, columns, rows):
        new = not path.exists() or path.stat().st_size == 0
        with open(path, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=columns)
            if new:
                w.writeheader()
            w.writerows(rows)
            f.flush()
            os.fsync(f.fileno())

    # ------------------------------------------------------------------ detection
    def level(self, score):
        for name, cut in self.levels:
            if score >= cut:
                return name
        return "NONE"

    def poll(self):
        raw = self._read_raw()
        if raw is None or raw.empty:
            return
        new_ids = set(raw["record_id"]) - self.processed
        if not new_ids:
            return

        raw = raw.copy()
        raw["latency_ms"] = pd.to_numeric(raw["latency_ms"], errors="coerce")
        feats = build_features(raw)                       # same causal pipeline as training
        for c in CATEGORICAL_FEATURES:
            feats[c] = feats[c].fillna(NA).astype(str)
        for c in NUMERIC_FEATURES:
            feats[c] = pd.to_numeric(feats[c], errors="coerce").fillna(0.0)
        todo = feats[feats["record_id"].isin(new_ids)].sort_values("collected_time")

        scores = self.model.predict_proba(todo[MODEL_FEATURES])[:, 1]
        now = datetime.now()
        alerts, preds = [], []
        for r, score in zip(todo.itertuples(), scores):
            pred = "suspicious" if score >= self.threshold else "normal"
            lvl = self.level(score) if pred == "suspicious" else "NONE"
            suppressed = 0
            if pred == "suspicious":
                key = (r.device, r.event_type, r.interface, r.mac_in_message)
                last = self.last_alert.get(key)
                if r.record_id in self.alerted or (last and (r.collected_time - last).total_seconds() < SUPPRESS_SECONDS):
                    suppressed = 1
                    self.stats["suppressed"] += 1
                else:
                    self.last_alert[key] = r.collected_time
                    self.alerted.add(r.record_id)
                    delay = int((now - r.collected_time).total_seconds() * 1000) if pd.notna(r.collected_time) else NA
                    alerts.append({
                        "alert_id": r.record_id, "detection_time": now.isoformat(timespec="milliseconds"),
                        "event_time": str(r.event_time), "collected_at": r.collected_at,
                        "detection_delay_ms": delay, "device": r.device, "source_ip": r.host_ip,
                        "event_type": r.event_type, "interface": r.interface, "mac": r.mac_in_message,
                        "message": r.message, "score": round(float(score), 4), "prediction": pred,
                        "alert_level": lvl})
            preds.append({
                "record_id": r.record_id, "detection_time": now.isoformat(timespec="milliseconds"),
                "event_time": str(r.event_time), "collected_at": r.collected_at, "device": r.device,
                "source_ip": r.host_ip, "event_type": r.event_type, "interface": r.interface,
                "message": r.message, "score": round(float(score), 4), "prediction": pred,
                "alert_level": lvl, "suppressed": suppressed})

            tag = f"ALERT {lvl:<6}" if pred == "suspicious" and not suppressed else (
                "repeat (no new alert)" if suppressed else "ok")
            logging.info("%-22s %-4s %-32s score=%.2f | %s", tag, r.device, r.event_type, score, r.message[:70])

        # write results first, then remember them -> safe if stopped in between
        if alerts:
            self._append(self.alerts_file, ALERT_COLUMNS, alerts)
        self._append(self.pred_file, PRED_COLUMNS, preds)
        self.processed |= set(todo["record_id"])
        self._save_state()
        self.stats["processed"] += len(preds)
        self.stats["alerts"] += len(alerts)

    def run(self, once=False):
        try:
            while True:
                try:
                    self.poll()
                except Exception as e:                    # keep the IDS alive whatever happens
                    logging.exception("detection error: %s", e)
                if once:
                    break
                time.sleep(POLL_SECONDS)
        except KeyboardInterrupt:
            logging.info("Ctrl+C received")
        finally:
            logging.info("IDS stopped | processed=%d alerts=%d repeats_suppressed=%d",
                         self.stats["processed"], self.stats["alerts"], self.stats["suppressed"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(BASE))
    ap.add_argument("--from-start", action="store_true")
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()
    base = Path(args.base)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(base / "ids.log", encoding="utf-8"),
                                  logging.StreamHandler(sys.stdout)])
    IDS(base, args.from_start).run(once=args.once)


if __name__ == "__main__":
    main()
