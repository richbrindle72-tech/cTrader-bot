import os
import yaml
import pandas as pd
import numpy as np
from zoneinfo import ZoneInfo
from datetime import datetime, time
from volume_profile import volume_profile_nodes

def load_config():
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def parse_session_window(tz_name: str, start_str: str, end_str: str):
    tz = ZoneInfo(tz_name)
    sh, sm = map(int, start_str.split(":"))
    eh, em = map(int, end_str.split(":"))
    return tz, time(sh, sm), time(eh, em)

def in_window(local_dt: datetime, start_t: time, end_t: time) -> bool:
    # Handles same-day windows (London/NY are same-day in this setup)
    t = local_dt.time()
    return (t >= start_t) and (t <= end_t)

def add_indicators(df: pd.DataFrame):
    # EMA examples
    for n in (20, 50, 200):
        df[f"ema{n}"] = df["close"].ewm(span=n, adjust=False).mean()

    # RSI (14)
    delta = df["close"].diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    roll = 14
    rs = up.ewm(alpha=1/roll, adjust=False).mean() / (down.ewm(alpha=1/roll, adjust=False).mean() + 1e-9)
    df["rsi14"] = 100 - (100 / (1 + rs))

    # MACD (12,26,9)
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # Stochastic (14)
    ll = df["low"].rolling(14).min()
    hh = df["high"].rolling(14).max()
    df["stoch_k"] = 100 * (df["close"] - ll) / ((hh - ll) + 1e-9)
    df["stoch_d"] = df["stoch_k"].rolling(3).mean()

    # Williams %R (14)
    df["wpr14"] = -100 * (hh - df["close"]) / ((hh - ll) + 1e-9)

    return df

def add_session_vwap(df: pd.DataFrame):
    # VWAP per (UTC) day as baseline; later we'll do session VWAP properly per London/NY
    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    df["date"] = df["time"].dt.date
    pv = tp * df["volume"].astype(float).fillna(0.0)
    df["vwap_day"] = (pv.groupby(df["date"]).cumsum()) / (df["volume"].groupby(df["date"]).cumsum() + 1e-9)
    return df

def main():
    cfg = load_config()

    vp_cfg = cfg["volume_profile"]
    default_bin = float(vp_cfg["default_bin_size"])

    os.makedirs("features_out", exist_ok=True)

    # Session definitions
    sessions = cfg["sessions"]["enabled"]
    sess_defs = {}
    for s in sessions:
        info = cfg["sessions"][s]
        sess_defs[s] = parse_session_window(info["tz"], info["start"], info["end"])

    for name, meta in cfg["symbols"].items():
        path = os.path.join("data", f"{name}_M15.csv")
        if not os.path.exists(path):
            print(f"Missing {path} (put your bars there). Skipping {name}.")
            continue

        df = pd.read_csv(path)
        # parse time
        if np.issubdtype(df["time"].dtype, np.number):
            df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
        else:
            df["time"] = pd.to_datetime(df["time"], utc=True)

        df = df.sort_values("time").reset_index(drop=True)

        # Basic indicators
        df = add_indicators(df)
        df = add_session_vwap(df)

        # Build volume profile nodes per session per day
        # We'll compute a daily VP for each enabled session using only bars in that session window
        df["date_utc"] = df["time"].dt.date
        df["hvn"] = np.nan
        df["lvn"] = np.nan

        for d, day_slice in df.groupby("date_utc"):
            for sess_name, (tz, st, et) in sess_defs.items():
                # filter bars that fall within session in local time
                local = day_slice["time"].dt.tz_convert(tz)
                mask = local.apply(lambda x: in_window(x.to_pydatetime(), st, et))
                sess_bars = day_slice[mask]
                if sess_bars.empty:
                    continue

                vp, hvn_levels, lvn_levels = volume_profile_nodes(
                    sess_bars,
                    bin_size=default_bin,
                    hvn_count=int(vp_cfg["hvn_count"]),
                    lvn_count=int(vp_cfg["lvn_count"]),
                    smooth_bins=int(vp_cfg["smooth_bins"]),
                )

                # Store the closest HVN/LVN to each bar as a feature (you can expand later)
                if hvn_levels:
                    df.loc[sess_bars.index, "hvn"] = hvn_levels[0]
                if lvn_levels:
                    df.loc[sess_bars.index, "lvn"] = lvn_levels[0]

        out = os.path.join("features_out", f"{name}_M15_features.csv")
        df.to_csv(out, index=False)
        print("Wrote:", out)

if __name__ == "__main__":
    main()