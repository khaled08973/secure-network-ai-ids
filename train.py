"""
MIU Team 4 - Part 15: AI model development and evaluation

Input : <base>/dataset/processed_dataset.csv   (from prepare_dataset.py)
Output: <base>/models/ids_model.joblib          preprocessing + model in one pipeline
        <base>/models/model_metadata.json       features, threshold, versions, seed, sessions
        <base>/results/evaluation_report.md     all metrics + discussion tables
        <base>/results/metrics.json
        <base>/results/confusion_matrix_*.png

Models compared
  - Baseline 1: majority class (always predicts the most common training label)
  - Baseline 2: severity rule (alert when Cisco severity <= 3, a common SOC rule)
  - Main model: Random Forest classifier (all features)
  - Ablation : Random Forest without event-identity features (behaviour only)
  - Anomaly  : Isolation Forest trained on normal events only

Evaluation
  - Hold-out: train on all sessions except the test session (default: the last one)
  - Leave-one-session-out: every session is the test set once (no session leakage)
Preprocessing is inside the pipeline, so it is fitted on training data only.

Usage:
    python train.py                     # test session = last session
    python train.py --test-session S4
"""

import argparse
import json
import os
import platform
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CATEGORICAL_FEATURES, MODEL_FEATURES, NA, NUMERIC_FEATURES, FrequencyEncoder

BASE = Path(os.environ.get("PT_SYSLOG_DIR", r"C:\pt_syslog"))
SEED = 42
THRESHOLD = 0.5                       # probability of "suspicious" needed to raise an alert
ALERT_LEVELS = {"HIGH": 0.8, "MEDIUM": 0.5}
SEVERITY_RULE = 3                     # baseline 2: alert if severity <= 3
IF_NORMAL_QUANTILE = 0.95             # Isolation Forest threshold = 95th pct of normal training scores

BEHAVIOUR_CAT = ["device", "interface_type", "link_state"]
BEHAVIOUR_NUM = ["secs_since_prev_device", "secs_since_prev_same_type",
                 "count_same_type_60s", "count_device_60s"]


# --------------------------------------------------------------------------- data
def load(base):
    df = pd.read_csv(base / "dataset" / "processed_dataset.csv")
    for c in CATEGORICAL_FEATURES:
        df[c] = df[c].fillna(NA).astype(str)
    for c in NUMERIC_FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)
    df["y"] = (df["label"] == "suspicious").astype(int)
    return df


def labeled(df):
    return df[df["label"].isin(["normal", "suspicious"])].copy()


# --------------------------------------------------------------------------- models
def make_rf(cat, num):
    pre = ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cat),
                             ("num", "passthrough", num)])
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight="balanced",
                                random_state=SEED)
    return Pipeline([("pre", pre), ("model", rf)])


def make_if():
    pre = ColumnTransformer([("cat", FrequencyEncoder(CATEGORICAL_FEATURES), CATEGORICAL_FEATURES),
                             ("num", StandardScaler(), NUMERIC_FEATURES)])
    iso = IsolationForest(n_estimators=200, random_state=SEED)
    return Pipeline([("pre", pre), ("model", iso)])


def scores(y, p, score=None):
    cm = confusion_matrix(y, p, labels=[0, 1])
    auc = "-"
    if score is not None and len(set(y)) == 2:
        auc = round(roc_auc_score(y, score), 3)
    return {
        "auc": auc,
        "precision": round(precision_score(y, p, zero_division=0), 3),
        "recall": round(recall_score(y, p, zero_division=0), 3),
        "f1": round(f1_score(y, p, zero_division=0), 3),
        "tn": int(cm[0, 0]), "fp": int(cm[0, 1]), "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
        "n": int(len(y)),
    }


def run_all(train, test):
    """Fit every method on `train`, predict `test`. Returns {method: (pred, metrics)}."""
    out = {}
    ytr, yte = train["y"], test["y"]

    dummy = DummyClassifier(strategy="most_frequent").fit(train[MODEL_FEATURES], ytr)
    p = dummy.predict(test[MODEL_FEATURES])
    out["Baseline 1 - majority class"] = (p, scores(yte, p))

    p = (test["severity"] <= SEVERITY_RULE).astype(int).values
    out[f"Baseline 2 - severity <= {SEVERITY_RULE} rule"] = (p, scores(yte, p))

    rf = make_rf(CATEGORICAL_FEATURES, NUMERIC_FEATURES).fit(train[MODEL_FEATURES], ytr)
    prob = rf.predict_proba(test[MODEL_FEATURES])[:, 1]
    p = (prob >= THRESHOLD).astype(int)
    out["Random Forest (all features)"] = (p, scores(yte, p, prob))

    feats_b = BEHAVIOUR_CAT + BEHAVIOUR_NUM
    rfb = make_rf(BEHAVIOUR_CAT, BEHAVIOUR_NUM).fit(train[feats_b], ytr)
    prob_b = rfb.predict_proba(test[feats_b])[:, 1]
    p = (prob_b >= THRESHOLD).astype(int)
    out["Random Forest (behaviour only)"] = (p, scores(yte, p, prob_b))

    normal_train = train[train["y"] == 0]
    iso = make_if().fit(normal_train[MODEL_FEATURES])
    thr = np.quantile(-iso.score_samples(normal_train[MODEL_FEATURES]), IF_NORMAL_QUANTILE)
    if_score = -iso.score_samples(test[MODEL_FEATURES])
    p = (if_score > thr).astype(int)
    out["Isolation Forest (normal-only)"] = (p, scores(yte, p, if_score))
    return out, rf


# --------------------------------------------------------------------------- reporting
def md_table(rows, cols):
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in cols) + " |")
    return "\n".join(lines)


def plot_cm(m, title, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    cm = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
    fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=150)
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    ax.set_xticks([0, 1], ["normal", "suspicious"])
    ax.set_yticks([0, 1], ["normal", "suspicious"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return True


def feature_importance(rf):
    names = rf.named_steps["pre"].get_feature_names_out()
    imp = rf.named_steps["model"].feature_importances_
    agg = {}
    for n, v in zip(names, imp):
        base = n.split("__", 1)[1]
        for c in CATEGORICAL_FEATURES:
            if base.startswith(c + "_"):
                base = c
                break
        agg[base] = agg.get(base, 0) + v
    return sorted(agg.items(), key=lambda x: -x[1])


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(BASE))
    ap.add_argument("--test-session", default=None)
    args = ap.parse_args()
    base = Path(args.base)
    (base / "models").mkdir(exist_ok=True)
    res_dir = base / "results"
    res_dir.mkdir(exist_ok=True)

    df = load(base)
    lab = labeled(df)
    sessions = sorted(lab["session"].unique())
    test_s = args.test_session or sessions[-1]
    train_s = [s for s in sessions if s != test_s]
    train, test = lab[lab.session.isin(train_s)], lab[lab.session == test_s]

    # ---- 1. hold-out evaluation
    hold, rf_hold = run_all(train, test)
    for name, (_, m) in hold.items():
        safe = (name.lower().replace(" - ", "_").replace(" <= ", "_le_").replace("(", "")
                .replace(")", "").replace("-", "").replace(" ", "_"))
        plot_cm(m, f"{name}\ntest = {test_s}", res_dir / f"confusion_matrix_{safe}.png")

    # ---- 2. leave-one-session-out
    loso = {}
    for s in sessions:
        tr, te = lab[lab.session != s], lab[lab.session == s]
        if tr["y"].nunique() < 2:
            continue
        r, _ = run_all(tr, te)
        for name, (_, m) in r.items():
            loso.setdefault(name, []).append({"test_session": s, **m})

    # ---- 3. uncertain rows (not scored, for discussion)
    unc = df[df.label == "uncertain"]
    unc_pred = (rf_hold.predict_proba(unc[MODEL_FEATURES])[:, 1] >= THRESHOLD).astype(int) if len(unc) else []
    unc_flagged = int(np.sum(unc_pred))

    # ---- 4. errors of the main model on the test session
    p_main = hold["Random Forest (all features)"][0]
    errs = test.assign(pred=p_main)
    errs = errs[errs.pred != errs.y][["collected_at", "device", "event_type", "message_text", "label", "pred"]]

    # ---- 5. final model for the live IDS: trained on ALL labeled sessions
    final = make_rf(CATEGORICAL_FEATURES, NUMERIC_FEATURES).fit(lab[MODEL_FEATURES], lab["y"])
    joblib.dump(final, base / "models" / "ids_model.joblib")
    importances = feature_importance(final)

    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "model": "RandomForestClassifier(n_estimators=200, min_samples_leaf=2, class_weight='balanced')",
        "random_seed": SEED,
        "features_categorical": CATEGORICAL_FEATURES,
        "features_numeric": NUMERIC_FEATURES,
        "threshold": THRESHOLD,
        "alert_levels": ALERT_LEVELS,
        "trained_on_sessions": sessions,
        "evaluation": {"holdout_train": train_s, "holdout_test": test_s,
                       "leave_one_session_out": sessions},
        "training_rows": {"normal": int((lab.y == 0).sum()), "suspicious": int((lab.y == 1).sum())},
        "versions": {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
    }
    (base / "models" / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    metrics = {"holdout": {k: v[1] for k, v in hold.items()}, "leave_one_session_out": loso,
               "uncertain_rows": {"count": int(len(unc)), "flagged_by_rf": unc_flagged},
               "feature_importance": {k: round(float(v), 4) for k, v in importances}}
    (res_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # ---- report
    cols = ["method", "precision", "recall", "f1", "auc", "tp", "fp", "fn", "tn", "n"]
    hold_rows = [{"method": k, **v[1]} for k, v in hold.items()]
    loso_rows = []
    for name, folds in loso.items():
        row = {"method": name}
        for f in folds:
            row[f["test_session"]] = f"{f['f1']:.2f}"
        row["mean F1"] = f"{np.mean([f['f1'] for f in folds]):.2f}"
        row["total FP"] = sum(f["fp"] for f in folds)
        row["total FN"] = sum(f["fn"] for f in folds)
        loso_rows.append(row)
    loso_cols = ["method", *sessions, "mean F1", "total FP", "total FN"]
    split_counts = lambda d: f"normal {int((d.y == 0).sum())}, suspicious {int((d.y == 1).sum())}"

    report = f"""# Part 15 - Model Evaluation Report

Generated {meta['created']} by `train.py` (seed {SEED}).
Positive class = **suspicious**. Threshold = {THRESHOLD} on the Random Forest probability.
AUC (area under the ROC curve) measures how well a score ranks attacks above normal events,
independent of the threshold; it is shown only for methods that output a score.

## 1. Data split (by test session - no leakage between sessions)
| Set | Sessions | Rows |
|---|---|---|
| Train | {', '.join(train_s)} | {split_counts(train)} |
| Test | {test_s} | {split_counts(test)} |

Uncertain ({len(unc)}) and unlabeled rows are excluded from training and scoring.
Preprocessing (one-hot encoding, scaling) is part of each pipeline and is fitted on the training rows only.

## 2. Methods
| Method | Idea |
|---|---|
| Baseline 1 - majority class | Always predicts the most common training label |
| Baseline 2 - severity rule | Alert when Cisco severity <= {SEVERITY_RULE} (error level or worse) |
| Random Forest (all features) | **Main model**: supervised classifier, class_weight=balanced |
| Random Forest (behaviour only) | Ablation: no event type / severity / MAC; only device, port, link state and timing |
| Isolation Forest (normal-only) | Unsupervised: learns normal events only (categories frequency-encoded, so never-seen event types stand out); flags scores above the 95th percentile of normal training scores |

## 3. Hold-out results (test = {test_s})
{md_table(hold_rows, cols)}

## 4. Leave-one-session-out (F1 per held-out session)
{md_table(loso_rows, loso_cols)}

## 5. Main model errors on {test_s}
{md_table(errs.astype(str).to_dict("records"), list(errs.columns)) if len(errs) else 'No errors on the test session.'}

## 6. Uncertain rows (not scored)
{len(unc)} link-change rows on the attacked ports were left unlabeled on purpose.
The hold-out Random Forest flags {unc_flagged} of them as suspicious. They are not counted as
false positives or detections because the ground truth is unknown.

## 7. Feature importance (final model, summed per original feature)
{md_table([{'feature': k, 'importance': f'{v:.3f}'} for k, v in importances], ['feature', 'importance'])}

## 8. Discussion
- **Comparison with baselines.** The majority-class baseline flags everything (high recall, many false
  positives). The severity rule misses ERR_DISABLE (severity 4) and would also alert on every physical
  link-down (severity 3).
- **What the model learns.** In Packet Tracer the attacks are visible through a small set of Syslog
  message types (PSECURE_VIOLATION, BLOCK_BPDUGUARD, ERR_DISABLE), so the full model mainly learns the
  event type. This is expected and is why the behaviour-only ablation is reported: it shows how much
  can be detected from timing / port / link-state alone.
- **Behaviour-only ablation.** Without event type / severity / MAC the model still separates the
  classes mostly through `link_state` and `interface_type`: security messages name a port but carry no
  up/down state, while normal port events always do, plus the timing of repeated violations.
- **Isolation Forest.** Trained on normal events only, it cannot learn from features that never vary in
  normal Packet Tracer traffic (severity is always 5, no security events, no MAC), and an Isolation Forest
  only splits inside the value range seen in training. Its AUC shows it ranks attacks somewhat higher, but
  no unsupervised threshold separates them reliably. With reliable labels available from the test
  sessions, the supervised Random Forest is the justified choice; anomaly detection stays as a comparison.
- **Class imbalance.** Session S1 contains 207 repeated violations (rogue switch connected for ~13 min),
  so suspicious rows dominate training. class_weight='balanced' compensates; results are reported per
  session so one long session does not hide errors in the others.
- **Overfitting.** The dataset is small and simulator-generated; perfect scores on a held-out session
  show that the patterns are separable in this lab, not that the model would generalise to a real network.
- **An alert is not proof of an attack.** A model score only says an event resembles the labeled
  attack evidence; confirmation still needs the CLI checks (show port-security, show interfaces status).

## 9. Saved artifacts
- `models/ids_model.joblib` - final pipeline (preprocessing + Random Forest) trained on all labeled sessions
  ({', '.join(sessions)}), used by the real-time IDS in Part 16.
- `models/model_metadata.json` - features, threshold, alert levels, seed, sessions, software versions.
- `results/metrics.json`, `results/confusion_matrix_*.png`.
"""
    (res_dir / "evaluation_report.md").write_text(report, encoding="utf-8")

    print(f"train={train_s} test={test_s}")
    for k, (_, m) in hold.items():
        print(f"  {k:<36} P={m['precision']:.2f} R={m['recall']:.2f} F1={m['f1']:.2f} "
              f"(tp={m['tp']} fp={m['fp']} fn={m['fn']} tn={m['tn']})")
    print("leave-one-session-out mean F1:")
    for r in loso_rows:
        print(f"  {r['method']:<36} {r['mean F1']}")
    print(f"saved -> {base / 'models'} and {res_dir}")


if __name__ == "__main__":
    main()
