"""
MIU Team 4 - Part 17: Test and evaluate the complete system

Checks the whole pipeline on a test session the model never saw:

    Packet Tracer -> PT Script exporter -> inbox/*.json -> collector.py -> raw_syslog.csv
                  -> ids.py (features.py + saved model) -> ids_predictions.csv / ids_alerts.csv

and compares every IDS decision with the evidence-based labels of Part 14.

Inputs (in <base>, default C:\\pt_syslog or the PT_SYSLOG_DIR variable):
    raw_syslog.csv, test_sessions.csv              Part 13
    ids_predictions.csv, ids_alerts.csv            Part 16 (live run)
    models/model_metadata.json, ids_model.joblib   Part 15
    ids.log, ids_state.json, cli_evidence.csv      optional (restart check / CLI evidence)
    results/metrics.json                           optional (offline results of Part 15)

Outputs (in <base>/results/part17/):
    system_test_report.md       Pass/Fail table, detection results, timing, discussion
    system_test_metrics.json    every number of the report
    system_test_events.csv      every event of the test period: label, IDS decision, outcome
    timeline_<sessions>.png     IDS score of each event over time, with the test windows
    confusion_matrix_ids.png    IDS decisions vs labels

Usage:
    python evaluate_system.py                 # sessions the model was NOT trained on
    python evaluate_system.py --session S5
"""

import argparse
import json
import os
import re
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from features import CATEGORICAL_FEATURES, MODEL_FEATURES, NA, NUMERIC_FEATURES, build_features  # noqa: E402
from prepare_dataset import ATTACK_SCENARIOS, assign_windows, label_row, load_windows, md_table  # noqa: E402

BASE = Path(os.environ.get("PT_SYSLOG_DIR", r"C:\pt_syslog"))

# Pass/Fail criteria (defined by the team for this project)
COLLECT_P95_TARGET_MS = 2000     # PT export -> row in raw_syslog.csv
DETECT_TARGET_MS = 5000          # PT export -> alert written (end to end)
SUPPRESS_SECONDS = 60            # same value as ids.py

# Chart colours (reference palette, light mode)
C_TEXT, C_TEXT2, C_GRID = "#191919", "#666666", "#e6e6e6"
C_LABEL = {"normal": "#257de0", "suspicious": "#f47230", "uncertain": "#00b894", "unlabeled": "#9c9c9c"}
M_LABEL = {"normal": "o", "suspicious": "^", "uncertain": "s", "unlabeled": "D"}


# --------------------------------------------------------------------------- helpers
def pct(x):
    return f"{x:.1%}" if x == x else "-"


def ratio(a, b):
    return a / b if b else float("nan")


def status(ok):
    return "PASS" if ok else "FAIL"


def read_csv(path, **kw):
    return pd.read_csv(path, dtype=str, keep_default_na=False, **kw) if path.exists() else None


def confusion(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true, bool), np.asarray(y_pred, bool)
    tp = int((y_true & y_pred).sum())
    fp = int((~y_true & y_pred).sum())
    fn = int((y_true & ~y_pred).sum())
    tn = int((~y_true & ~y_pred).sum())
    p, r = ratio(tp, tp + fp), ratio(tp, tp + fn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "n": tp + fp + fn + tn,
            "precision": p, "recall": r, "f1": ratio(2 * p * r, p + r) if p == p and r == r else float("nan"),
            "accuracy": ratio(tp + tn, tp + fp + fn + tn), "false_positive_rate": ratio(fp, fp + tn)}


def parse_ids_log(path):
    """Each IDS run from ids.log: start time, 'already processed', and the stop counters."""
    if not path.exists():
        return []
    ready = re.compile(r"^(\S+ \S+) IDS ready .*already processed (\d+)")
    first = re.compile(r"^(\S+ \S+) first run: (\d+) existing records")
    stop = re.compile(r"^(\S+ \S+) IDS stopped \| processed=(\d+) alerts=(\d+) repeats_suppressed=(\d+)")
    runs, baseline = [], None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if m := first.match(line):
            baseline = int(m.group(2))
        elif m := ready.match(line):
            runs.append({"started": m.group(1).split(",")[0], "already_processed": int(m.group(2)),
                         "first_run_baseline": baseline, "processed": None, "alerts": None, "repeats": None,
                         "stopped": None})
            baseline = None
        elif (m := stop.match(line)) and runs and runs[-1]["processed"] is None:
            runs[-1].update(stopped=m.group(1).split(",")[0], processed=int(m.group(2)),
                            alerts=int(m.group(3)), repeats=int(m.group(4)))
    return runs


# --------------------------------------------------------------------------- figures
def plot_timeline(ev, windows, threshold, path, title):
    """One panel per test session (shared score axis), so short windows stay readable."""
    sessions = list(dict.fromkeys(windows["session"]))
    widths = [max((windows[windows.session == s].end.max() - windows[windows.session == s].start.min())
                  .total_seconds(), 60) for s in sessions]
    fig, axes = plt.subplots(1, len(sessions), figsize=(11, 4.4), dpi=150, sharey=True, squeeze=False,
                             gridspec_kw={"width_ratios": widths, "wspace": 0.06})
    shown = set()
    for ax, s in zip(axes[0], sessions):
        ws = windows[windows.session == s].sort_values("start")
        pad = pd.Timedelta(seconds=30)
        lo, hi = ws.start.min() - pad, ws.end.max() + pad
        for k, w in enumerate(ws.itertuples()):
            attack = w.scenario in ATTACK_SCENARIOS
            ax.axvspan(w.start, w.end, color="#f3f3f3" if not attack else "#fbe9df", lw=0, zorder=0)
            ax.text(w.start + (w.end - w.start) / 2, 1.06 if k % 2 == 0 else 1.13, w.scenario.replace("_", " "),
                    ha="center", va="bottom", fontsize=7.5, color=C_TEXT2)
        ax.axhline(threshold, color=C_TEXT2, lw=1, ls=(0, (4, 3)), zorder=1)
        sub_ev = ev[(ev["collected_time"] >= lo) & (ev["collected_time"] <= hi)]
        for lab in ["normal", "uncertain", "unlabeled", "suspicious"]:
            sub = sub_ev[sub_ev["label"] == lab]
            if len(sub):
                ax.scatter(sub["collected_time"], sub["score"], s=70 if lab == "suspicious" else 34,
                           marker=M_LABEL[lab], c=C_LABEL[lab], edgecolors="white", linewidths=1.2, zorder=3,
                           label=f"{lab} ({int((ev['label'] == lab).sum())})" if lab not in shown else None)
                shown.add(lab)
        al = sub_ev[sub_ev["alert_written"] == 1]
        if len(al):
            ax.scatter(al["collected_time"], al["score"], s=150, facecolors="none", edgecolors=C_TEXT,
                       linewidths=1.4, zorder=4,
                       label=f"alert written ({int(ev['alert_written'].sum())})" if "alert" not in shown else None)
            shown.add("alert")
        ax.set_xlim(lo, hi)
        ax.set_ylim(-0.04, 1.22)
        ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_title(s, fontsize=9, color=C_TEXT, loc="left", pad=16)
        ax.xaxis.set_major_locator(mdates.MinuteLocator(byminute=range(0, 60, 5)))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        ax.grid(axis="y", color=C_GRID, lw=0.8)
        ax.set_axisbelow(True)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
        for sp in ["left", "bottom"]:
            ax.spines[sp].set_color("#bdbdbd")
        ax.tick_params(colors=C_TEXT2, labelsize=8)
    axes[0][0].set_ylabel("IDS score (P(suspicious))", fontsize=9, color=C_TEXT)
    axes[0][0].text(0.01, threshold + 0.02, f"alert threshold {threshold:.2f}", transform=axes[0][0].get_yaxis_transform(),
                    fontsize=7.5, color=C_TEXT2, va="bottom")
    fig.supxlabel("collected_at (Windows clock)", fontsize=9, color=C_TEXT)
    fig.suptitle(title, fontsize=10, color=C_TEXT, x=0.01, ha="left")
    fig.legend(loc="center left", bbox_to_anchor=(0.86, 0.5), frameon=False, fontsize=8)
    fig.subplots_adjust(left=0.07, right=0.85, top=0.82, bottom=0.14)
    fig.savefig(path)
    plt.close(fig)


def plot_confusion(cm, path, title):
    m = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(3.8, 3.4), dpi=150)
    ax.imshow(m, cmap="Blues", vmin=0, vmax=max(m.max(), 1) * 1.4)
    names = ["normal", "suspicious"]
    ax.set_xticks([0, 1], [f"pred. {n}" for n in names], fontsize=8)
    ax.set_yticks([0, 1], [f"true {n}" for n in names], fontsize=8)
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=13, color=C_TEXT)
    ax.set_title(title, fontsize=9, color=C_TEXT)
    for s in ax.spines.values():
        s.set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(BASE))
    ap.add_argument("--session", nargs="*", default=None, help="test session(s); default = not used in training")
    args = ap.parse_args()
    base = Path(args.base)
    out = base / "results" / "part17"
    out.mkdir(parents=True, exist_ok=True)
    notes = []

    # ---------------------------------------------------------------- load
    raw = read_csv(base / "raw_syslog.csv")
    preds = read_csv(base / "ids_predictions.csv")
    alerts = read_csv(base / "ids_alerts.csv")
    if raw is None or preds is None:
        raise SystemExit("raw_syslog.csv and ids_predictions.csv are required (run Parts 13 and 16 first).")
    if alerts is None:
        alerts = pd.DataFrame(columns=["alert_id", "detection_time", "collected_at", "device", "event_type",
                                       "interface", "mac", "score", "alert_level"])
    meta = json.loads((base / "models" / "model_metadata.json").read_text(encoding="utf-8"))
    trained_on = meta.get("trained_on_sessions", [])
    threshold = float(meta.get("threshold", 0.5))

    raw["latency_ms"] = pd.to_numeric(raw["latency_ms"], errors="coerce")
    feats = build_features(raw)
    windows = load_windows(base / "test_sessions.csv", notes)
    feats = assign_windows(feats, windows)
    lab = feats.apply(label_row, axis=1, result_type="expand")
    feats["label"], feats["label_basis"] = lab[0], lab[1]

    sessions = sorted(windows["session"].unique())
    eval_sessions = args.session or [s for s in sessions if s not in trained_on]
    if not eval_sessions:
        raise SystemExit("No unseen test session: record a new session (e.g. S5) or pass --session.")
    seen = [s for s in eval_sessions if s in trained_on]
    if seen:
        notes.append(f"WARNING: {seen} were used to train the model - results on them are optimistic.")
    ew = windows[windows["session"].isin(eval_sessions)].copy()
    p_start, p_end = ew["start"].min(), ew["end"].max()

    preds["score"] = pd.to_numeric(preds["score"], errors="coerce")
    preds["suppressed"] = pd.to_numeric(preds["suppressed"], errors="coerce").fillna(0).astype(int)
    preds["detection_dt"] = pd.to_datetime(preds["detection_time"], errors="coerce")
    alerts["detection_dt"] = pd.to_datetime(alerts["detection_time"], errors="coerce")
    alerts["collected_dt"] = pd.to_datetime(alerts["collected_at"], errors="coerce")
    alerts["score"] = pd.to_numeric(alerts["score"], errors="coerce")

    # Events of the test period (all records collected between the first start and the last end mark)
    period = feats[(feats["collected_time"] >= p_start) & (feats["collected_time"] <= p_end)].copy()
    p1 = preds.drop_duplicates("record_id", keep="first").set_index("record_id")
    period["score"] = period["record_id"].map(p1["score"])
    period["ids_prediction"] = period["record_id"].map(p1["prediction"]).fillna("not processed")
    period["alert_level"] = period["record_id"].map(p1["alert_level"]).fillna("")
    period["suppressed"] = period["record_id"].map(p1["suppressed"])
    period["detection_time"] = period["record_id"].map(p1["detection_time"]).fillna("")
    period["alert_written"] = period["record_id"].isin(set(alerts["alert_id"])).astype(int)
    flagged = period["ids_prediction"].eq("suspicious")

    def outcome(r):
        if r.ids_prediction == "not processed":
            return "NOT PROCESSED"
        if r.label in ("uncertain", "unlabeled"):
            return r.label
        truth, guess = r.label == "suspicious", r.ids_prediction == "suspicious"
        return {(True, True): "TP", (False, True): "FP", (True, False): "FN", (False, False): "TN"}[(truth, guess)]

    period["outcome"] = period.apply(outcome, axis=1)

    # ---------------------------------------------------------------- system tests
    tests = []

    # T1 automated collection
    def json_ok(s):
        try:
            json.loads(s)
            return True
        except ValueError:
            return False
    auto = period["origin"].eq("event") & period["source_file"].str.endswith(".json") & period["raw_json"].apply(json_ok)
    tests.append(("T1", "Automated collection",
                  "every test record came from the PT script -> JSON -> collector chain (origin=event)",
                  f"{int(auto.sum())}/{len(period)} records", status(auto.all() and len(period) > 0)))

    # T2 collection latency (events inside the test windows; gaps may hold events buffered while the
    # collector was stopped - those are checked in T12)
    lat = period.loc[period["scenario"].ne("outside"), "latency_ms"].dropna()
    lat_stats = {"median_ms": float(lat.median()), "p95_ms": float(lat.quantile(0.95)), "max_ms": float(lat.max())}
    tests.append(("T2", "Collection latency (PT export -> CSV)", f"95th percentile <= {COLLECT_P95_TARGET_MS} ms",
                  f"median {lat_stats['median_ms']:.0f} ms, p95 {lat_stats['p95_ms']:.0f} ms, "
                  f"max {lat_stats['max_ms']:.0f} ms", status(lat_stats["p95_ms"] <= COLLECT_P95_TARGET_MS)))

    # T3 duplicates in the raw data
    dup_id = int(raw["record_id"].duplicated().sum())
    dup_content = int(raw.duplicated(["pt_datetime", "host_ip", "message"]).sum())
    tests.append(("T3", "No duplicate records in raw_syslog.csv", "0 duplicate record_id and 0 duplicate content",
                  f"{dup_id} duplicate ids, {dup_content} duplicate contents (whole file, {len(raw)} records)",
                  status(dup_id == 0 and dup_content == 0)))

    # T4 IDS coverage
    raw_ids, pred_ids = set(raw["record_id"]), set(preds["record_id"])
    missing = period[~period["record_id"].isin(pred_ids)]
    orphan = pred_ids - raw_ids
    tests.append(("T4", "IDS coverage", "every record of the test period scored once; no prediction without a record",
                  f"{len(period) - len(missing)}/{len(period)} scored, {len(missing)} missed, {len(orphan)} orphan",
                  status(len(missing) == 0 and len(orphan) == 0)))

    # T5 duplicates in IDS outputs + alert/prediction consistency
    dup_pred = int(preds["record_id"].duplicated().sum())
    dup_alert = int(alerts["alert_id"].duplicated().sum())
    should_alert = set(preds.loc[preds["prediction"].eq("suspicious") & preds["suppressed"].eq(0), "record_id"])
    alert_ids = set(alerts["alert_id"])
    mismatch = len(should_alert ^ alert_ids)
    tests.append(("T5", "No duplicate predictions or alerts",
                  "0 duplicates; every alert = one non-repeat suspicious prediction",
                  f"{dup_pred} duplicate predictions, {dup_alert} duplicate alerts, {mismatch} inconsistencies",
                  status(dup_pred == 0 and dup_alert == 0 and mismatch == 0)))

    # T6 restart (state carried over, nothing scored twice)
    runs = parse_ids_log(base / "ids.log")
    state_path = base / "ids_state.json"
    pending = None
    if state_path.exists():
        state = set(json.loads(state_path.read_text(encoding="utf-8")))
        pending = len(raw_ids - state)
    restart_ok, restart_txt = None, ""
    complete = [r for r in runs if r["processed"] is not None]
    # each restart must begin with: previous start + what the previous run processed
    pairs = [(runs[i], runs[i + 1]) for i in range(len(runs) - 1) if runs[i]["processed"] is not None]
    if pairs:
        chain = [b["already_processed"] == a["already_processed"] + a["processed"] for a, b in pairs]
        restarts_after_work = [b for a, b in pairs if a["processed"]]
        restart_ok = all(chain) and dup_pred == 0
        running = " (last run still running)" if runs[-1]["processed"] is None else ""
        restart_txt = (f"{len(runs)} runs in ids.log{running}; state carried over in {sum(chain)}/{len(chain)} "
                       f"restarts; {dup_pred} records scored twice")
        if restarts_after_work:
            r = restarts_after_work[-1]
            restart_txt += f"; restart at {r['started']} resumed with {r['already_processed']} already processed"
    elif pending is not None:
        restart_ok = dup_pred == 0
        restart_txt = f"ids.log not found; ids_state.json covers {len(raw_ids) - pending}/{len(raw_ids)} records"
    if restart_ok is None:
        tests.append(("T6", "Restart without re-processing", "after a restart nothing is scored twice",
                      "ids.log / ids_state.json not found - use the restart screenshot", "MANUAL"))
    else:
        tests.append(("T6", "Restart without re-processing", "after a restart nothing is scored twice",
                      restart_txt, status(restart_ok)))

    # T7 detection delay
    al = alerts.merge(raw[["record_id", "latency_ms"]], left_on="alert_id", right_on="record_id", how="left")
    al["csv_to_alert_ms"] = (al["detection_dt"] - al["collected_dt"]).dt.total_seconds() * 1000
    al["end_to_end_ms"] = al["latency_ms"] + al["csv_to_alert_ms"]
    al_period = al[al["alert_id"].isin(set(period["record_id"]))]
    if len(al_period):
        delay = {"csv_to_alert_max_ms": float(al_period["csv_to_alert_ms"].max()),
                 "end_to_end_median_ms": float(al_period["end_to_end_ms"].median()),
                 "end_to_end_max_ms": float(al_period["end_to_end_ms"].max())}
        tests.append(("T7", "Detection delay (PT export -> alert)", f"every alert within {DETECT_TARGET_MS} ms",
                      f"median {delay['end_to_end_median_ms']:.0f} ms, max {delay['end_to_end_max_ms']:.0f} ms "
                      f"({len(al_period)} alerts)", status(delay["end_to_end_max_ms"] <= DETECT_TARGET_MS)))
    else:
        delay = {}
        tests.append(("T7", "Detection delay (PT export -> alert)", f"every alert within {DETECT_TARGET_MS} ms",
                      "no alert in the test period", "FAIL"))

    # T8 alert flood control
    alerts["key"] = alerts[["device", "event_type", "interface", "mac"]].astype(str).agg("|".join, axis=1)
    too_close = 0
    for _, g in alerts.sort_values("collected_dt").groupby("key"):
        too_close += int((g["collected_dt"].diff().dt.total_seconds() < SUPPRESS_SECONDS).sum())
    rep = int(period["suppressed"].fillna(0).sum())
    tests.append(("T8", "Alert flood control", f"no identical alert repeated within {SUPPRESS_SECONDS} s",
                  f"{int(flagged.sum())} suspicious events -> {int(period['alert_written'].sum())} alerts + "
                  f"{rep} repeats logged; {too_close} too-close duplicates", status(too_close == 0)))

    # T9 live vs offline consistency (same model, same features, whole file at once)
    consistency = {}
    try:
        import joblib
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = joblib.load(base / "models" / "ids_model.joblib")
            X = feats[feats["record_id"].isin(pred_ids)].copy()
            for c in CATEGORICAL_FEATURES:
                X[c] = X[c].fillna(NA).astype(str)
            for c in NUMERIC_FEATURES:
                X[c] = pd.to_numeric(X[c], errors="coerce").fillna(0.0)
            X["offline"] = model.predict_proba(X[MODEL_FEATURES])[:, 1]
        cmp_ = X[["record_id", "offline"]].merge(p1["score"].rename("live"), left_on="record_id", right_index=True)
        diff = (cmp_["offline"] - cmp_["live"]).abs()
        flips = int(((cmp_["offline"] >= threshold) != (cmp_["live"] >= threshold)).sum())
        consistency = {"compared": len(cmp_), "max_abs_score_diff": float(diff.max()), "decision_flips": flips}
        tests.append(("T9", "Live = offline (no training/serving skew)",
                      "same decisions when the whole file is re-scored at once",
                      f"{len(cmp_)} events, {flips} different decisions, max score difference {diff.max():.4f}",
                      status(flips == 0)))
    except Exception as e:  # model missing / version problem: report, do not crash
        tests.append(("T9", "Live = offline (no training/serving skew)",
                      "same decisions when the whole file is re-scored at once", f"skipped: {e}", "SKIPPED"))

    # T12 collector restart: events exported while the collector was stopped wait in inbox/ and are
    # collected when it starts again (large export->CSV latency), then scored by the IDS
    buffered = feats[(feats["collected_time"] >= p_start) & feats["origin"].eq("event")
                     & (feats["latency_ms"] > 5000)]
    if len(buffered):
        scored = int(buffered["record_id"].isin(pred_ids).sum())
        tests.append(("T12", "Collector restart without data loss",
                      "events produced while the collector was stopped are collected after restart, once",
                      f"{len(buffered)} buffered event(s) recovered after up to "
                      f"{buffered['latency_ms'].max() / 1000:.0f} s, {scored} scored by the IDS, "
                      f"{dup_id} duplicates", status(dup_id == 0 and scored == len(buffered))))
    else:
        tests.append(("T12", "Collector restart without data loss",
                      "events produced while the collector was stopped are collected after restart, once",
                      "no collector downtime with events in the test period", "INFO"))

    # ---------------------------------------------------------------- detection quality
    labeled = period[period["label"].isin(["normal", "suspicious"]) & period["ids_prediction"].ne("not processed")]
    cm = confusion(labeled["label"].eq("suspicious"), labeled["ids_prediction"].eq("suspicious"))
    base2 = confusion(labeled["label"].eq("suspicious"), pd.to_numeric(labeled["severity"], errors="coerce") <= 3)
    tests.append(("T10", "No false alarm on normal events", "0 normal events flagged",
                  f"{cm['fp']} of {cm['fp'] + cm['tn']} normal events flagged", status(cm["fp"] == 0)))
    tests.append(("T11", "No missed attack evidence", "every suspicious event flagged",
                  f"{cm['tp']} of {cm['tp'] + cm['fn']} suspicious events flagged", status(cm["fn"] == 0)))

    unc = period[period["label"].eq("uncertain")]
    unl = period[period["label"].eq("unlabeled")]
    sus_scores = labeled.loc[labeled["label"].eq("suspicious"), "score"]
    nor_scores = labeled.loc[labeled["label"].eq("normal"), "score"]
    separation = {"min_suspicious_score": float(sus_scores.min()) if len(sus_scores) else None,
                  "max_normal_score": float(nor_scores.max()) if len(nor_scores) else None,
                  "max_uncertain_score": float(unc["score"].max()) if len(unc) else None}

    # attack-level (incident) results
    incidents = []
    for w in ew.itertuples():
        ev = period[(period["collected_time"] >= w.start) & (period["collected_time"] <= w.end)]
        sus = ev[ev["label"].eq("suspicious")]
        written = ev[ev["alert_written"].eq(1)]
        row = {"session": w.session, "scenario": w.scenario,
               "window": f"{w.start:%H:%M:%S}-{w.end:%H:%M:%S}", "events": len(ev),
               "suspicious_events": len(sus), "flagged": int(ev["ids_prediction"].eq("suspicious").sum()),
               "alerts": len(written), "repeats": int(ev["suppressed"].fillna(0).sum())}
        if w.scenario in ATTACK_SCENARIOS:
            row["detected"] = "yes" if len(written) else "NO"
            if len(sus) and len(written):
                first_ev = sus["collected_time"].min()
                first_al = pd.to_datetime(written["detection_time"]).min()
                row["first_evidence"] = f"{first_ev:%H:%M:%S}"
                row["first_alert"] = f"{first_al:%H:%M:%S}"
                row["evidence_to_alert_s"] = round((first_al - first_ev).total_seconds(), 2)
            row["alerted_types"] = ", ".join(sorted(written["event_type"].unique())) or "-"
        else:
            row["detected"] = "n/a (normal)"
            row["alerted_types"] = ", ".join(sorted(written["event_type"].unique())) or "none (correct)"
        incidents.append(row)
    inc = pd.DataFrame(incidents).astype(object).fillna("-")
    attacks = inc[inc["scenario"].isin(ATTACK_SCENARIOS)]
    n_detected = int((attacks["detected"] == "yes").sum())

    tests.sort(key=lambda t: int(t[0][1:]))

    # ---------------------------------------------------------------- outputs
    tag = "_".join(eval_sessions)
    plot_timeline(period.assign(score=period["score"].fillna(0)), ew, threshold, out / f"timeline_{tag}.png",
                  f"Live IDS scores during {', '.join(eval_sessions)} (unseen by the model)")
    plot_confusion(cm, out / "confusion_matrix_ids.png", f"Live IDS on {', '.join(eval_sessions)}")

    ev_cols = ["record_id", "session", "scenario", "collected_at", "latency_ms", "device", "event_type", "interface",
               "message", "label", "label_basis", "score", "ids_prediction", "alert_level", "suppressed",
               "alert_written", "detection_time", "outcome"]
    period[ev_cols].to_csv(out / "system_test_events.csv", index=False)

    fp_rows = period[period["outcome"].eq("FP")]
    fn_rows = period[period["outcome"].eq("FN")]
    short = lambda d: d.assign(collected=d["collected_time"].dt.strftime("%H:%M:%S"),
                               score=d["score"].round(3))[["collected", "device", "event_type", "interface", "score"]]

    counts = {"test_events": len(period), "labeled": len(labeled), "uncertain": len(unc), "unlabeled": len(unl),
              "uncertain_flagged": int(unc["ids_prediction"].eq("suspicious").sum()),
              "unlabeled_flagged": int(unl["ids_prediction"].eq("suspicious").sum()),
              "history_records_not_rescored": len(raw_ids - pred_ids),
              "pending_after_stop": pending}
    summary = {"pass": sum(t[4] == "PASS" for t in tests), "fail": sum(t[4] == "FAIL" for t in tests),
               "other": sum(t[4] not in ("PASS", "FAIL") for t in tests)}

    offline = {}
    mpath = base / "results" / "metrics.json"
    if mpath.exists():
        m = json.loads(mpath.read_text(encoding="utf-8"))
        rf = "Random Forest (all features)"
        if rf in m.get("holdout", {}):
            offline["holdout"] = m["holdout"][rf]
        if rf in m.get("leave_one_session_out", {}):
            f1s = [x["f1"] for x in m["leave_one_session_out"][rf]]
            offline["loso_mean_f1"] = float(np.mean(f1s))

    metrics = {"generated": datetime.now().isoformat(timespec="seconds"), "test_sessions": eval_sessions,
               "model_trained_on": trained_on, "threshold": threshold, "tests": [
                   dict(zip(["id", "test", "criterion", "result", "status"], t)) for t in tests],
               "summary": summary, "ids_event_level": cm, "baseline2_same_events": base2,
               "score_separation": separation, "counts": counts, "collection_latency": lat_stats,
               "detection_delay": delay, "consistency": consistency, "attacks_detected": n_detected,
               "attacks_total": len(attacks), "incidents": incidents, "ids_runs": runs, "offline_part15": offline,
               "buffered_records": len(buffered), "notes": notes}
    (out / "system_test_metrics.json").write_text(json.dumps(metrics, indent=2, default=str), encoding="utf-8")

    # ---------------------------------------------------------------- report
    test_tbl = pd.DataFrame(tests, columns=["ID", "Test", "Pass criterion", "Result", "Status"])
    win_tbl = ew.assign(start=ew["start"].dt.strftime("%Y-%m-%d %H:%M:%S"),
                        end=ew["end"].dt.strftime("%Y-%m-%d %H:%M:%S"))[["session", "scenario", "start", "end", "note"]]
    cmp_tbl = pd.DataFrame([
        {"Method": "Live IDS (Random Forest)", **{k: cm[k] for k in ["tp", "fp", "fn", "tn"]},
         "Precision": round(cm["precision"], 3), "Recall": round(cm["recall"], 3), "F1": round(cm["f1"], 3)},
        {"Method": "Baseline 2 - severity <= 3 rule", **{k: base2[k] for k in ["tp", "fp", "fn", "tn"]},
         "Precision": round(base2["precision"], 3), "Recall": round(base2["recall"], 3), "F1": round(base2["f1"], 3)}])
    b2_fp = labeled[~labeled["label"].eq("suspicious") & (pd.to_numeric(labeled["severity"], errors="coerce") <= 3)]
    b2_fn = labeled[labeled["label"].eq("suspicious") & ~(pd.to_numeric(labeled["severity"], errors="coerce") <= 3)]
    timing = al_period.assign(
        event=al_period["event_type"], collected=al_period["collected_dt"].dt.strftime("%H:%M:%S.%f").str[:-3],
        export_to_csv_ms=al_period["latency_ms"].round(0).astype("Int64"),
        csv_to_alert_ms=al_period["csv_to_alert_ms"].round(0).astype("Int64"),
        total_ms=al_period["end_to_end_ms"].round(0).astype("Int64"))[
        ["event", "device", "collected", "score", "alert_level", "export_to_csv_ms", "csv_to_alert_ms", "total_ms"]]
    runs_tbl = pd.DataFrame([{k: ("-" if v is None else v) for k, v in r.items()} for r in runs])
    manual = read_csv(base / "manual_checks.csv")
    manual_txt = "No manual_checks.csv found."
    if manual is not None and len(manual):
        mc = manual["status"].str.upper().value_counts().to_dict()
        manual_txt = (", ".join(f"{v} {k}" for k, v in mc.items()) + "\n\n" +
                      md_table(manual[["id", "area", "device", "command", "observed", "status"]]
                               .apply(lambda c: c.str.replace("|", "\\|", regex=False))))
        summary_manual = mc
    else:
        summary_manual = {}
    cli = read_csv(base / "cli_evidence.csv")
    cli_s = cli[cli["session"].isin(eval_sessions)] if cli is not None else pd.DataFrame()
    unc_tbl = (unc.groupby(["scenario", "device", "event_type"])
               .agg(events=("record_id", "size"), max_score=("score", "max"),
                    flagged=("ids_prediction", lambda s: int((s == "suspicious").sum())))
               .reset_index().round(3)) if len(unc) else pd.DataFrame()
    off_tbl = pd.DataFrame()
    if offline.get("holdout"):
        h = offline["holdout"]
        off_tbl = pd.DataFrame([
            {"Evaluation": f"Part 15 offline hold-out ({meta.get('evaluation', {}).get('holdout_test', '?')})",
             "Events": h["n"], "Precision": h["precision"], "Recall": h["recall"], "F1": h["f1"]},
            {"Evaluation": f"Part 17 live IDS ({', '.join(eval_sessions)})", "Events": cm["n"],
             "Precision": round(cm["precision"], 3), "Recall": round(cm["recall"], 3), "F1": round(cm["f1"], 3)}])

    sep_txt = (f"lowest score of a suspicious event **{separation['min_suspicious_score']:.3f}**, highest score of a "
               f"normal event **{separation['max_normal_score']:.3f}**" if separation["min_suspicious_score"] is not None
               and separation["max_normal_score"] is not None else "not enough events to compare")
    report = f"""# Part 17 - Testing and Evaluating the Complete System

Generated by `evaluate_system.py` on {datetime.now():%Y-%m-%d %H:%M}.
Test session(s): **{', '.join(eval_sessions)}** - the model was trained on {', '.join(trained_on) or '?'} only,
so this is a test on data the model never saw. Decision threshold: {threshold:.2f}.

**Result: {summary['pass']} PASS, {summary['fail']} FAIL, {summary['other']} other** -
{n_detected} of {len(attacks)} attacks detected, {cm['fp']} false alarms on {cm['fp'] + cm['tn']} normal events.
Network checks recorded from Packet Tracer: {', '.join(f"{v} {k}" for k, v in summary_manual.items()) or 'none'}.

## 1. What was tested
The complete chain, running live while the attacks were performed in Packet Tracer:

`Packet Tracer Syslog server -> PT Script exporter -> inbox/*.json -> collector.py -> raw_syslog.csv -> ids.py -> ids_alerts.csv`

Ground truth = the evidence-based labels of Part 14 (test windows from `mark.py` + the Syslog security events),
cross-checked with CLI observations (section 10).

## 2. Test windows
{md_table(win_tbl)}

## 3. Pass/Fail summary
{md_table(test_tbl)}

### Network and configuration checks (Step 1a, from Packet Tracer screenshots)
{manual_txt}

## 4. Detection results (event level)
{len(labeled)} labeled events were scored by the live IDS ({len(unc)} uncertain and {len(unl)} unlabeled events are
reported separately in section 7).

| | predicted normal | predicted suspicious |
|---|---|---|
| **true normal** | {cm['tn']} (TN) | {cm['fp']} (FP) |
| **true suspicious** | {cm['fn']} (FN) | {cm['tp']} (TP) |

Precision {pct(cm['precision'])}, recall {pct(cm['recall'])}, F1 {pct(cm['f1'])},
false-positive rate {pct(cm['false_positive_rate'])}. Score separation: {sep_txt}.

Same events, compared with the simple rule of Part 15:
{md_table(cmp_tbl)}

Baseline 2 false alarms: {', '.join(f"{r.device} {r.event_type} {r.interface}" for r in b2_fp.itertuples()) or 'none'}.
Baseline 2 misses: {', '.join(f"{r.device} {r.event_type}" for r in b2_fn.itertuples()) or 'none'}.

![confusion matrix](confusion_matrix_ids.png)

## 5. Attack-level results
{md_table(inc)}

![timeline](timeline_{tag}.png)

## 6. False alarms and missed detections
**False positives:** {'none.' if fp_rows.empty else ''}
{'' if fp_rows.empty else md_table(short(fp_rows))}

**Missed (false negatives):** {'none.' if fn_rows.empty else ''}
{'' if fn_rows.empty else md_table(short(fn_rows))}

## 7. Uncertain and unlabeled events
Uncertain = link changes on the attacked port during an attack window (cannot tell from Syslog alone whether they
come from the rogue device, the cable restore or the recovery). They are not counted in section 4.
{md_table(unc_tbl) if len(unc_tbl) else 'None.'}

Unlabeled (between windows): {len(unl)} event(s), {counts['unlabeled_flagged']} flagged.

## 8. Timing of the alerts
{md_table(timing) if len(timing) else 'No alerts.'}

Collection latency over the {len(lat)} events inside the test windows: median {lat_stats['median_ms']:.0f} ms,
95th percentile {lat_stats['p95_ms']:.0f} ms, max {lat_stats['max_ms']:.0f} ms. The IDS polls the CSV every second,
so the CSV -> alert step is at most about one polling interval plus the scoring time.

## 9. Restart and duplicate checks
IDS runs found in `ids.log`:
{md_table(runs_tbl) if len(runs_tbl) else 'ids.log not found.'}

- A restart must start with *already processed* = previous start + records processed in the previous run,
  and then process 0 old records. Records scored twice in `ids_predictions.csv`: {dup_pred}.
- Records of the earlier sessions that were treated as history and never re-scored: {counts['history_records_not_rescored']}.
{f"- Records collected after the IDS was stopped and still waiting to be scored: {pending} (they are scored on the next start, not lost)." if pending else ""}

## 10. CLI evidence for the test session
{md_table(cli_s) if len(cli_s) else 'No CLI evidence recorded for this session.'}

## 11. Offline (Part 15) vs live (Part 17)
{md_table(off_tbl) if len(off_tbl) else 'results/metrics.json not found.'}

## 12. Discussion and limitations
- **Small test set.** The test session has {cm['tp'] + cm['fn']} suspicious events in {len(attacks)} attacks, so a perfect
  score here does not prove the model is perfect in general; it shows the full system works end to end on data it
  never saw.
- **What the IDS can see.** The IDS learns from the Syslog messages produced by the switch protections (port
  security, BPDU Guard). An attack that produces no Syslog message (for example on a port without protection) is
  invisible to it. The IDS adds a central, automatic view and alerting; it does not replace the protections.
- **Link events stay below the threshold.** Cable moves on the attacked ports (including operator mistakes during
  the session) produced up/down events; the highest score among them was
  {separation['max_uncertain_score'] if separation['max_uncertain_score'] is not None else '-'}, so they did not cause alerts.
- **Repeated evidence.** Port security logs the same violation every few seconds while the rogue device stays
  connected; the IDS writes one alert and logs the repeats, and writes a new alert if the attack lasts longer than
  {SUPPRESS_SECONDS} s.
- **Collector downtime.** The PT script keeps writing JSON files to `inbox/` while the collector is stopped;
  they are collected on the next start ({len(buffered)} such event(s) in the test period). Their large
  export->CSV time is waiting time, not detection delay, so they are excluded from T2.
- **Clocks.** Packet Tracer's clock differs from Windows; test windows use the collector clock (`collected_at`),
  event ordering uses the Packet Tracer time within one run.
{chr(10).join('- ' + n for n in notes if n.startswith("WARNING") or any(x in n for x in eval_sessions))}

## 13. How to reproduce
```
python evaluate_system.py --session {' '.join(eval_sessions)}
```
Network checks are read from `manual_checks.csv` (one row per Packet Tracer screenshot).
Files: `system_test_events.csv` (every event with its label, score and outcome), `system_test_metrics.json`.
"""
    (out / "system_test_report.md").write_text(report, encoding="utf-8")

    # ---------------------------------------------------------------- console
    print(f"test session(s): {eval_sessions} | trained on: {trained_on}")
    for t in tests:
        print(f"  {t[0]:<4} {t[4]:<8} {t[1]}: {t[3]}")
    print(f"event level: TP={cm['tp']} FP={cm['fp']} FN={cm['fn']} TN={cm['tn']} | F1={cm['f1']:.3f} "
          f"| baseline2 F1={base2['f1']:.3f}")
    print(f"attacks detected: {n_detected}/{len(attacks)}")
    print(f"summary: {summary['pass']} PASS, {summary['fail']} FAIL, {summary['other']} other -> {out}")


if __name__ == "__main__":
    main()
