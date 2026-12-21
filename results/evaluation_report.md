# Part 15 - Model Evaluation Report

Generated 2026-12-11T05:39:39 by `train.py` (seed 42).
Positive class = **suspicious**. Threshold = 0.5 on the Random Forest probability.
AUC (area under the ROC curve) measures how well a score ranks attacks above normal events,
independent of the threshold; it is shown only for methods that output a score.

## 1. Data split (by test session - no leakage between sessions)
| Set | Sessions | Rows |
|---|---|---|
| Train | S1, S2, S3 | normal 56, suspicious 223 |
| Test | S4 | normal 25, suspicious 6 |

Uncertain (76) and unlabeled rows are excluded from training and scoring.
Preprocessing (one-hot encoding, scaling) is part of each pipeline and is fitted on the training rows only.

## 2. Methods
| Method | Idea |
|---|---|
| Baseline 1 - majority class | Always predicts the most common training label |
| Baseline 2 - severity rule | Alert when Cisco severity <= 3 (error level or worse) |
| Random Forest (all features) | **Main model**: supervised classifier, class_weight=balanced |
| Random Forest (behaviour only) | Ablation: no event type / severity / MAC; only device, port, link state and timing |
| Isolation Forest (normal-only) | Unsupervised: learns normal events only (categories frequency-encoded, so never-seen event types stand out); flags scores above the 95th percentile of normal training scores |

## 3. Hold-out results (test = S4)
| method | precision | recall | f1 | auc | tp | fp | fn | tn | n |
|---|---|---|---|---|---|---|---|---|---|
| Baseline 1 - majority class | 0.194 | 1.0 | 0.324 | - | 6 | 25 | 0 | 0 | 31 |
| Baseline 2 - severity <= 3 rule | 1.0 | 0.833 | 0.909 | - | 5 | 0 | 1 | 25 | 31 |
| Random Forest (all features) | 1.0 | 1.0 | 1.0 | 1.0 | 6 | 0 | 0 | 25 | 31 |
| Random Forest (behaviour only) | 1.0 | 1.0 | 1.0 | 1.0 | 6 | 0 | 0 | 25 | 31 |
| Isolation Forest (normal-only) | 0.0 | 0.0 | 0.0 | 0.82 | 0 | 1 | 6 | 24 | 31 |

## 4. Leave-one-session-out (F1 per held-out session)
| method | S1 | S2 | S3 | S4 | mean F1 | total FP | total FN |
|---|---|---|---|---|---|---|---|
| Baseline 1 - majority class | 0.00 | 0.31 | 0.32 | 0.32 | 0.24 | 77 | 211 |
| Baseline 2 - severity <= 3 rule | 1.00 | 0.91 | 0.91 | 0.91 | 0.93 | 0 | 3 |
| Random Forest (all features) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0 | 0 |
| Random Forest (behaviour only) | 1.00 | 0.59 | 1.00 | 1.00 | 0.90 | 6 | 1 |
| Isolation Forest (normal-only) | 0.02 | 0.60 | 0.22 | 0.00 | 0.21 | 5 | 223 |

## 5. Main model errors on S4
No errors on the test session.

## 6. Uncertain rows (not scored)
76 link-change rows on the attacked ports were left unlabeled on purpose.
The hold-out Random Forest flags 2 of them as suspicious. They are not counted as
false positives or detections because the ground truth is unknown.

## 7. Feature importance (final model, summed per original feature)
| feature | importance |
|---|---|
| event_type | 0.169 |
| count_security_60s | 0.160 |
| severity | 0.139 |
| is_security_event | 0.137 |
| has_mac | 0.130 |
| secs_since_prev_same_type | 0.074 |
| count_same_type_60s | 0.066 |
| count_device_60s | 0.056 |
| link_state | 0.035 |
| secs_since_prev_device | 0.019 |
| interface_type | 0.008 |
| device | 0.007 |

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
  (S1, S2, S3, S4), used by the real-time IDS in Part 16.
- `models/model_metadata.json` - features, threshold, alert levels, seed, sessions, software versions.
- `results/metrics.json`, `results/confusion_matrix_*.png`.
