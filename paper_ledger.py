import os
import json
from typing import Dict, Any, Optional, List

import numpy as np
import pandas as pd
import yaml


LEDGER_PATH = os.path.join("logs", "paper_ledger.csv")
INTENTS_PATH = os.path.join("logs", "intents.json")


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _ensure_dirs():
    os.makedirs("logs", exist_ok=True)


def _read_last_bar(sym: str) -> Optional[pd.Series]:
    fp = os.path.join("data", f"{sym}_M15.csv")
    if not os.path.exists(fp):
        return None
    try:
        df = pd.read_csv(fp)
        need = {"time", "open", "high", "low", "close"}
        if not need.issubset(df.columns):
            return None
        df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
        df = df.dropna(subset=["time"]).sort_values("time")
        if df.empty:
            return None
        return df.iloc[-1]
    except Exception:
        return None


def _safe_float(x, default=np.nan) -> float:
    try:
        v = float(x)
        if not np.isfinite(v):
            return float(default)
        return v
    except Exception:
        return float(default)


def _load_intents() -> List[Dict[str, Any]]:
    if not os.path.exists(INTENTS_PATH):
        return []
    try:
        with open(INTENTS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _load_ledger() -> pd.DataFrame:
    if not os.path.exists(LEDGER_PATH):
        return pd.DataFrame()

    df = pd.read_csv(LEDGER_PATH)
    if df.empty:
        return df

    # Backward/forward compatibility renames
    rename = {}
    if "stop_init" in df.columns and "stop0" not in df.columns:
        rename["stop_init"] = "stop0"
    if "tp1" in df.columns and "tp1_level" not in df.columns:
        rename["tp1"] = "tp1_level"
    if "tp2" in df.columns and "tp2_level" not in df.columns:
        rename["tp2"] = "tp2_level"
    if "tp3" in df.columns and "tp3_level" not in df.columns:
        rename["tp3"] = "tp3_level"
    if rename:
        df = df.rename(columns=rename)

    defaults = {
        "symbol": "",
        "side": "",
        "status": "open",
        "time_open": "",
        "time_close": "",
        "entry": np.nan,
        "stop0": np.nan,
        "stop": np.nan,
        "tp1_level": np.nan,
        "tp2_level": np.nan,
        "tp3_level": np.nan,
        "tp1_hit": 0,
        "tp2_hit": 0,
        "tp3_hit": 0,
        "tp1_frac": 0.50,
        "tp2_frac": 0.25,
        "tp3_frac": 0.25,
        "qty_open_frac": 1.0,
        "realized_r": 0.0,
        "unrealized_r": 0.0,
        "last_price": np.nan,
    }
    for k, v in defaults.items():
        if k not in df.columns:
            df[k] = v

    num_cols = [
        "entry","stop0","stop","tp1_level","tp2_level","tp3_level",
        "tp1_frac","tp2_frac","tp3_frac","qty_open_frac","realized_r","unrealized_r","last_price",
    ]
    for c in num_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    for c in ["tp1_hit", "tp2_hit", "tp3_hit"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)

    df["status"] = df["status"].astype(str).str.lower().replace({"": "open"})
    df["side"] = df["side"].astype(str).str.lower()
    df["symbol"] = df["symbol"].astype(str)

    m = df["stop0"].isna() & df["stop"].notna()
    df.loc[m, "stop0"] = df.loc[m, "stop"]

    m = df["stop"].isna() & df["stop0"].notna()
    df.loc[m, "stop"] = df.loc[m, "stop0"]

    return df


def _save_ledger(df: pd.DataFrame):
    _ensure_dirs()
    df.to_csv(LEDGER_PATH, index=False)


def _dir(side: str) -> float:
    return 1.0 if str(side).lower() == "long" else -1.0


def _r_from_move(entry: float, exit_price: float, stop0: float, side: str) -> float:
    d = abs(entry - stop0)
    if d <= 0 or not np.isfinite(d):
        return 0.0
    sign = _dir(side)
    return float(sign * (exit_price - entry) / d)


def _hit_stop(side: str, stop: float, bar_high: float, bar_low: float) -> bool:
    if side == "long":
        return bar_low <= stop
    return bar_high >= stop


def _hit_tp(side: str, level: float, bar_high: float, bar_low: float) -> bool:
    if not np.isfinite(level):
        return False
    if side == "long":
        return bar_high >= level
    return bar_low <= level


def _apply_tp_and_trailing(row: Dict[str, Any], bar_high: float, bar_low: float, bar_time: str) -> Dict[str, Any]:
    side = row["side"]
    entry = float(row["entry"])
    stop0 = float(row["stop0"])
    stop = float(row["stop"])
    qty = float(row.get("qty_open_frac", 1.0))

    tp1 = _safe_float(row.get("tp1_level"))
    tp2 = _safe_float(row.get("tp2_level"))
    tp3 = _safe_float(row.get("tp3_level"))

    tp1_hit = int(row.get("tp1_hit", 0))
    tp2_hit = int(row.get("tp2_hit", 0))
    tp3_hit = int(row.get("tp3_hit", 0))

    f1 = float(row.get("tp1_frac", 0.50))
    f2 = float(row.get("tp2_frac", 0.25))
    f3 = float(row.get("tp3_frac", 0.25))

    def dist_from_entry(level: float) -> float:
        return abs(level - entry)

    events = []
    if _hit_stop(side, stop, bar_high, bar_low):
        events.append(("stop", stop, dist_from_entry(stop)))

    if tp1_hit == 0 and _hit_tp(side, tp1, bar_high, bar_low):
        events.append(("tp1", tp1, dist_from_entry(tp1)))
    if tp1_hit == 1 and tp2_hit == 0 and _hit_tp(side, tp2, bar_high, bar_low):
        events.append(("tp2", tp2, dist_from_entry(tp2)))
    if tp2_hit == 1 and tp3_hit == 0 and _hit_tp(side, tp3, bar_high, bar_low):
        events.append(("tp3", tp3, dist_from_entry(tp3)))

    events.sort(key=lambda x: x[2])

    for name, level, _d in events:
        if qty <= 0:
            break

        if name == "stop":
            r = _r_from_move(entry, level, stop0, side)
            row["realized_r"] = float(row.get("realized_r", 0.0)) + qty * r
            row["qty_open_frac"] = 0.0
            row["status"] = "closed"
            row["time_close"] = bar_time
            break

        if name == "tp1" and tp1_hit == 0:
            take = min(qty, f1)
            r = _r_from_move(entry, level, stop0, side)
            row["realized_r"] = float(row.get("realized_r", 0.0)) + take * r
            qty -= take
            row["qty_open_frac"] = float(round(qty, 6))
            row["tp1_hit"] = 1
            tp1_hit = 1
            row["stop"] = entry  # breakeven
            stop = entry
            continue

        if name == "tp2" and tp1_hit == 1 and tp2_hit == 0:
            take = min(qty, f2)
            r = _r_from_move(entry, level, stop0, side)
            row["realized_r"] = float(row.get("realized_r", 0.0)) + take * r
            qty -= take
            row["qty_open_frac"] = float(round(qty, 6))
            row["tp2_hit"] = 1
            tp2_hit = 1
            if np.isfinite(tp1):
                row["stop"] = float(tp1)
                stop = float(tp1)
            continue

        if name == "tp3" and tp2_hit == 1 and tp3_hit == 0:
            take = min(qty, f3)
            r = _r_from_move(entry, level, stop0, side)
            row["realized_r"] = float(row.get("realized_r", 0.0)) + take * r
            qty -= take
            row["qty_open_frac"] = float(round(qty, 6))
            row["tp3_hit"] = 1
            row["status"] = "closed"
            row["time_close"] = bar_time
            break

    return row


def _open_from_intents(df: pd.DataFrame, intents: List[Dict[str, Any]]) -> pd.DataFrame:
    if not intents:
        return df

    existing_open = set(df[df["status"] == "open"]["symbol"].astype(str)) if not df.empty and "status" in df.columns else set()

    for t in intents:
        sym = str(t.get("symbol", ""))
        if not sym or sym in existing_open:
            continue

        tp_fracs = t.get("tp_fracs", [0.5, 0.25, 0.25])
        try:
            f1, f2, f3 = [float(x) for x in tp_fracs]
        except Exception:
            f1, f2, f3 = 0.5, 0.25, 0.25

        row = {
            "symbol": sym,
            "side": str(t.get("side", "")).lower(),
            "status": "open",
            "time_open": str(t.get("time", "")),
            "time_close": "",
            "entry": float(t.get("entry")),
            "stop0": float(t.get("stop0")),
            "stop": float(t.get("stop", t.get("stop0"))),
            "tp1_level": _safe_float(t.get("tp1_level")),
            "tp2_level": _safe_float(t.get("tp2_level")),
            "tp3_level": _safe_float(t.get("tp3_level")),
            "tp1_hit": 0,
            "tp2_hit": 0,
            "tp3_hit": 0,
            "tp1_frac": f1,
            "tp2_frac": f2,
            "tp3_frac": f3,
            "qty_open_frac": 1.0,
            "realized_r": 0.0,
            "unrealized_r": 0.0,
            "last_price": float(t.get("entry")),
        }
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
        existing_open.add(sym)

    return df


def _update_open_positions(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df

    out_rows = []
    for _, r in df.iterrows():
        row = r.to_dict()
        if str(row.get("status", "open")).lower() != "open":
            out_rows.append(row)
            continue

        sym = str(row.get("symbol", ""))
        bar = _read_last_bar(sym)
        if bar is None:
            out_rows.append(row)
            continue

        bar_high = _safe_float(bar.get("high"))
        bar_low = _safe_float(bar.get("low"))
        bar_close = _safe_float(bar.get("close"))
        bar_time = str(pd.to_datetime(bar.get("time"), utc=True, errors="coerce"))

        row["last_price"] = bar_close

        entry = float(row.get("entry"))
        stop0 = float(row.get("stop0"))
        qty = float(row.get("qty_open_frac", 1.0))
        row["unrealized_r"] = qty * _r_from_move(entry, bar_close, stop0, row.get("side", "long"))

        row = _apply_tp_and_trailing(row, bar_high=bar_high, bar_low=bar_low, bar_time=bar_time)
        out_rows.append(row)

    return pd.DataFrame(out_rows)


def main():
    _ensure_dirs()
    _ = load_config("config.yaml")  # reserved for future enhancements

    df = _load_ledger()
    if df.empty:
        df = pd.DataFrame(columns=[
            "symbol","side","status","time_open","time_close",
            "entry","stop0","stop","tp1_level","tp2_level","tp3_level",
            "tp1_hit","tp2_hit","tp3_hit",
            "tp1_frac","tp2_frac","tp3_frac",
            "qty_open_frac","realized_r","unrealized_r","last_price"
        ])

    intents = _load_intents()
    df = _open_from_intents(df, intents)
    df = _update_open_positions(df)

    _save_ledger(df)

    open_positions = int((df.get("status", "").astype(str).str.lower() == "open").sum()) if not df.empty else 0
    print(f"paper_ledger updated. open_positions={open_positions}")
    if not df.empty:
        show_cols = ["symbol","side","entry","stop0","stop","tp1_level","tp2_level","tp3_level","tp1_hit","tp2_hit","tp3_hit","qty_open_frac","realized_r","unrealized_r","time_open","time_close","status"]
        keep = [c for c in show_cols if c in df.columns]
        print(df[keep].tail(20).to_string(index=False))


if __name__ == "__main__":
    main()
