# Secure Multi-Site Network · AI-Based Intrusion Detection System

A two-person team project for **INF420 IT Security / CSC430 Network Security** at Misr International University (Fall 2026).

We built, secured, attacked and monitored a multi-site enterprise network in **Cisco Packet Tracer 9.0.1**, then added a **machine-learning intrusion detection system** that reads the network's Syslog in real time and raises alerts.

![Packet Tracer and the IDS side by side](evidence/ids_screens/pt_ids_side_by_side.jpg)

## Results at a glance

| | |
|---|---|
| Live test on two unseen sessions (S5, S6) | **12 / 12** attack events caught, **0 / 39** false alarms |
| Precision · Recall · F1 | **1.00 · 1.00 · 1.00** |
| Detection delay (Packet Tracer → alert) | median **1.09 s**, max 1.57 s |
| Score separation | lowest attack 0.861 vs highest normal 0.225 |
| Automated system tests | **12 PASS**, 0 FAIL |
| Network checks | 16 PASS, 1 FIXED, 1 INFO |

Full details: [`results/part17/system_test_report.md`](results/part17/system_test_report.md) and [`results/evaluation_report.md`](results/evaluation_report.md).
Slides: [`docs/Team4_Project_Presentation.pdf`](docs/Team4_Project_Presentation.pdf).

## 1. The network

Three sites (branch, headquarters with a guest LAN, and an ASA-protected DMZ) connected through an ISP to Internet servers.

| Control | What we configured |
|---|---|
| OSPF authentication | HMAC-SHA-256 key chain |
| Site-to-site IPsec VPN (R1 ↔ R2) | IKEv1, AES-256, pre-shared key, DH group 5, ESP-AES + ESP-SHA-HMAC, tunnel mode |
| Zone-based firewall (R2) | INSIDE, GUEST and OUTSIDE zones; guests can only browse and are isolated from staff |
| Extended ACL (R1) | Per-host web, FTP and ICMP blocks |
| Cisco ASA | Security levels (INSIDE 100, DMZ 60, OUTSIDE 0), PAT, static NAT to the DMZ, DHCP, SSH |
| AAA | RADIUS login with local fallback |
| NTP + Syslog | One clock for all devices; every event sent to one Syslog server |
| Layer 2 security | Port security, PortFast + BPDU Guard, unused VLAN, DHCP snooping |

**Attacks:** a *rogue PC* (port-security violation) and a *rogue switch* (BPDU Guard puts the port in err-disabled). Both were stopped at the switch port.

> The Packet Tracer project file and the running configurations are not included in this repository.

## 2. The AI-based IDS

```
Packet Tracer Syslog server
  → syslog_exporter.pts (Packet Tracer Script Module, one JSON file per entry)
  → inbox/*.json
  → collector.py   (every second, no duplicates via a SHA-256 record_id)
  → raw_syslog.csv
  → ids.py         (Random Forest score per record)
  → ids_alerts.csv
```

- **Dataset:** 408 labeled Syslog records from four test sessions (S1–S4): 81 normal, 229 suspicious, 76 uncertain (left out of training), 22 unlabeled. Labels come from the test windows marked with `mark.py`.
- **Features:** 12 per record: device, event type, severity, and how many events happened in the last 60 seconds.
- **Model:** Random Forest, 200 trees, `min_samples_leaf=2`, balanced class weights. Alert at score ≥ 0.5, HIGH at ≥ 0.8.
- **Evaluation:** trained on S1–S3, tested on the whole of S4, plus leave-one-session-out.

| Model (F1 on S4) | F1 |
|---|---|
| **Random Forest** | **1.00** |
| Random Forest, behaviour features only | 1.00 |
| Rule: severity ≤ 3 | 0.91 |
| Majority class | 0.32 |
| Isolation Forest | 0.00 |

## 3. Run it

Tested on Windows with Python 3.13.

1. Put this folder at `C:\pt_syslog`, or set the `PT_SYSLOG_DIR` environment variable for the Python scripts (the exporter writes to `C:/pt_syslog/inbox/`).
2. `pip install -r requirements.txt`
3. In Packet Tracer, open the Script Module, load `syslog_exporter.pts` and press **Start**.
4. Start the live system:

| Window | Command | What it does |
|---|---|---|
| 1 | `python collector.py` | Moves new records from `inbox\` to `raw_syslog.csv` |
| 2 | `python ids.py` | Scores every new record and writes `ids_alerts.csv` |
| 3 | `python mark.py S7 normal start` … `end` | Marks the start and end of each test phase |

- Evaluate a session: `python evaluate_system.py --session S7`
- Rebuild the model: `python prepare_dataset.py --test-sessions S4`, then `python train.py --test-session S4`

## 4. Repository contents

| Path | Content |
|---|---|
| `syslog_exporter.pts`, `collector.py` | Automated collection from Packet Tracer |
| `prepare_dataset.py`, `dataset/` | Labeled dataset, data dictionary, dataset report |
| `features.py`, `train.py`, `models/`, `results/` | Features, trained model, baselines, metrics, confusion matrices |
| `ids.py`, `ids_alerts.csv`, `ids_predictions.csv`, `ids_state.json` | Real-time IDS and its output |
| `evaluate_system.py`, `results/part17/`, `manual_checks.csv`, `cli_evidence.csv` | End-to-end system tests |
| `raw_syslog.csv`, `test_sessions.csv`, `*.log` | Raw collected data, test windows S1–S6, run logs |
| `evidence/` | Screenshots of the attack tests, network checks and the IDS |
| `docs/` | Project presentation (PPTX and PDF) |

## Limitations

- The dataset is small and comes from a simulator, so the results show the system works in our lab, not on a production network.
- An alert should still be confirmed on the device CLI.

## Team

Khaled Elfeshawy · Ali Ashraf — Misr International University, Faculty of Computers and Informatics.
