"""
MIU Team 4 - Shared parsing + feature extraction (Parts 14, 15, 16)

The SAME functions are used for:
  - building the training dataset (prepare_dataset.py)
  - live detection (ids.py, Part 16)
so training and real-time detection always see identical features.

All features are CAUSAL: a record's features only use that record and
records that came BEFORE it on the same device, so nothing from the
future leaks into a prediction.
"""

import re

import numpy as np
import pandas as pd

NA = "N/A"

# Cisco message: %FACILITY-SEVERITY-MNEMONIC: text
# Packet Tracer sometimes prefixes a short time ("17:31:11: %OSPF-...")
CISCO_RE = re.compile(
    r"%(?P<facility>[A-Z0-9_]+)-(?P<severity>[0-7])-(?P<mnemonic>[A-Z0-9_]+)\s*:\s*(?P<text>.*)$",
    re.DOTALL,
)
IFACE_RE = re.compile(r"\b(FastEthernet|GigabitEthernet|Serial|Ethernet|Vlan|Loopback)\s?(\d+(?:/\d+)*)")
SHORT_IFACE_RE = re.compile(r"\bon (\d+/\d+)\b")          # e.g. ERR_DISABLE "... on 0/3, ..."
MAC_RE = re.compile(r"\b([0-9A-Fa-f]{4}\.[0-9A-Fa-f]{4}\.[0-9A-Fa-f]{4})\b")
PT_TIME_FORMAT = "%m.%d.%Y %I:%M:%S.%f %p"                  # 12.09.2026 07:23:53.131 PM

# Event types that are direct security evidence from the switches
SECURITY_EVENT_TYPES = {
    "PORT_SECURITY-PSECURE_VIOLATION",
    "SPANTREE-BLOCK_BPDUGUARD",
    "PM-ERR_DISABLE",
}

WINDOW_SECONDS = 60

# Columns the model uses (Part 15). Kept here so training and live IDS match.
CATEGORICAL_FEATURES = ["device", "event_type", "interface_type", "link_state"]
NUMERIC_FEATURES = [
    "severity",
    "has_mac",
    "is_security_event",
    "secs_since_prev_device",
    "secs_since_prev_same_type",
    "count_same_type_60s",
    "count_device_60s",
    "count_security_60s",
]
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES


def parse_message(message):
    """Split one Cisco syslog message into fields. Missing parts -> N/A."""
    msg = "" if message is None or (isinstance(message, float) and np.isnan(message)) else str(message)
    msg = msg.strip()
    out = {"facility": NA, "severity": np.nan, "mnemonic": NA, "event_type": NA,
           "message_text": msg if msg else NA, "parse_ok": False}
    m = CISCO_RE.search(msg)
    if m:
        out.update(
            facility=m.group("facility"),
            severity=int(m.group("severity")),
            mnemonic=m.group("mnemonic"),
            event_type=f"{m.group('facility')}-{m.group('mnemonic')}",
            message_text=m.group("text").strip(),
            parse_ok=True,
        )
    return out


def extract_interface(text):
    """Return (interface, interface_type). Short forms like '0/3' are kept as written."""
    if not isinstance(text, str):
        return NA, NA
    m = IFACE_RE.search(text)
    if m:
        return f"{m.group(1)}{m.group(2)}", m.group(1)
    m = SHORT_IFACE_RE.search(text)
    if m:
        return m.group(1), "short_form"
    return NA, NA


def extract_link_state(text):
    if not isinstance(text, str):
        return NA
    t = text.lower()
    if "administratively down" in t:
        return "admin_down"
    if "changed state to down" in t:
        return "down"
    if "changed state to up" in t:
        return "up"
    return NA


def extract_mac(text):
    if not isinstance(text, str):
        return NA
    m = MAC_RE.search(text)
    return m.group(1).upper() if m else NA


def parse_pt_time(series):
    return pd.to_datetime(series, format=PT_TIME_FORMAT, errors="coerce")


def add_parsed_columns(df):
    """Per-record parsing (no dependence on other records)."""
    parsed = df["message"].apply(parse_message).apply(pd.Series)
    df = df.drop(columns=[c for c in parsed.columns if c in df.columns], errors="ignore")
    df = pd.concat([df, parsed], axis=1)

    iface = df["message_text"].apply(extract_interface)
    df["interface"] = iface.str[0]
    df["interface_type"] = iface.str[1]
    df["link_state"] = df["message_text"].apply(extract_link_state)
    df["mac_in_message"] = df["message_text"].apply(extract_mac)
    df["has_mac"] = (df["mac_in_message"] != NA).astype(int)
    df["is_security_event"] = df["event_type"].isin(SECURITY_EVENT_TYPES).astype(int)

    df["collected_time"] = pd.to_datetime(df["collected_at"], errors="coerce")
    df["event_time"] = parse_pt_time(df["pt_datetime"])
    df["event_time_valid"] = df["event_time"].notna()
    # Fallback ordering clock when the Packet Tracer time is missing/invalid
    df["order_time"] = df["event_time"].where(df["event_time_valid"], df["collected_time"])
    # A "run" = one Packet Tracer session (its clock restarts when PT is reopened).
    df["run_id"] = df["collected_time"].dt.strftime("%Y-%m-%d").fillna(NA)
    return df


def _rolling_count(times, window_s):
    """For each event, how many events of the same stream happened in the last window (incl. itself)."""
    t = times.values.astype("datetime64[ns]").astype(np.int64) / 1e9
    counts = np.empty(len(t), dtype=int)
    start = 0
    for i in range(len(t)):
        while t[i] - t[start] > window_s:
            start += 1
        counts[i] = i - start + 1
    return counts


def add_causal_features(df):
    """Time/frequency features computed per (run, device) stream, using only past records."""
    df = df.sort_values(["run_id", "device", "order_time", "collected_time"]).copy()
    g = df.groupby(["run_id", "device"], sort=False)

    df["secs_since_prev_device"] = g["order_time"].diff().dt.total_seconds()
    df["secs_since_prev_same_type"] = (
        df.groupby(["run_id", "device", "event_type"], sort=False)["order_time"].diff().dt.total_seconds()
    )

    df["count_device_60s"] = 0
    df["count_same_type_60s"] = 0
    df["count_security_60s"] = 0
    for _, idx in g.groups.items():
        sub = df.loc[idx]
        df.loc[idx, "count_device_60s"] = _rolling_count(sub["order_time"], WINDOW_SECONDS)
        sec = sub[sub["is_security_event"] == 1]
        if len(sec):
            # security events seen in the last 60 s on this device (incl. this one if it is one)
            sec_t = sec["order_time"].values.astype("datetime64[ns]").astype(np.int64) / 1e9
            all_t = sub["order_time"].values.astype("datetime64[ns]").astype(np.int64) / 1e9
            df.loc[idx, "count_security_60s"] = [
                int(((sec_t <= x) & (sec_t > x - WINDOW_SECONDS)).sum()) for x in all_t
            ]
    for _, idx in df.groupby(["run_id", "device", "event_type"], sort=False).groups.items():
        sub = df.loc[idx]
        df.loc[idx, "count_same_type_60s"] = _rolling_count(sub["order_time"], WINDOW_SECONDS)

    # First event of a stream has no "previous": use a large value (documented assumption)
    for c in ["secs_since_prev_device", "secs_since_prev_same_type"]:
        df[c + "_missing"] = df[c].isna().astype(int)
        df[c] = df[c].fillna(3600.0).clip(lower=0)
    return df.sort_values(["collected_time"]).reset_index(drop=True)


def build_features(raw_df):
    """Full pipeline used by both training and live detection."""
    df = add_parsed_columns(raw_df.copy())
    df = add_causal_features(df)
    return df


class FrequencyEncoder:
    """For anomaly detection: replace each category by how often it appeared in the
    training data (0 for never-seen categories, so rare/new events stand out).
    Fitted on training rows only."""

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        self.freq_ = {c: X[c].astype(str).value_counts(normalize=True).to_dict() for c in self.columns}
        return self

    def transform(self, X):
        return np.column_stack([X[c].astype(str).map(self.freq_[c]).fillna(0.0).values
                                for c in self.columns])

    def get_params(self, deep=True):
        return {"columns": self.columns}

    def set_params(self, **params):
        for k, v in params.items():
            setattr(self, k, v)
        return self
