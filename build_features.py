import os
import yaml
import numpy as np
import pandas as pd
from datetime import datetime, time
from zoneinfo import ZoneInfo

# ---------- helpers ----------
def load_config():
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def parse_time(hhmm: str) -> time:
    h, m = map(int, hhmm.split(":"))
    return time(h, m)

def in_window(local_dt: datetime, start_t: time, end_t: time) -> bool:
    t = local_dt.time()
    return (t >= start_t) and (t <= end_t)

def volume_profile_nodes(tp: np.ndarray, vol: np.ndarray, bin_size: float, smooth_bins: int, hvn_count: int, lvn_count: int):
    """
    Volume-at-price approximation: assign bar volume to typical price, bin it.
    Returns hvn_bins, lvn_bins (price levels at bin centers).
    """
    if len(tp) == 0:
        return [], []

    bins = np.floor(tp / bin_size) * bin_size
    df = pd.DataFrame({"bin": bins, "vol": vol})
    vp = df.groupby("bin", as_index=False)["vol"].sum().sort_values("bin").reset_index(drop=True)

    # smooth
    if smooth_bins and smooth_bins > 1:
        vp["v"] = vp["vol"].rolling(smooth_bins, center=True, min_periods=1).mean()
    else:
        vp["v"] = vp["vol"]

    hvn = vp.nlargest(hvn_count, "v")["bin"].tolist()

    # LVN: avoid empty/near-empty bins
    if len(vp) >= 10:
        thr = np.percentile(vp["v"].values, 10)
    else:
        thr = vp["v"].min()
    candidates = vp[vp["v"] > thr]
    lvn = candidates.nsmallest(lvn_count, "v")["bin"].tolist()

    return hvn, lvn

def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    # EMA
    for n in (20, 50, 200):
        df[f"ema{n}"] = df["close"].ewm(span=n, adjust=False).mean()

    # RSI 14
    delta = df["close"].diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    roll = 14
    rs = up.ewm(alpha=1/roll, adjust=False).mean() / (down.ewm(alpha=1/roll, adjust=False).mean() + 1e-9)
    df["rsi14"] = 100 - (100 / (1 + rs))

    # MACD 12/26/9
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # Stochastic 14
    ll = df["low"].rolling(14).min()
    hh = df["high"].rolling(14).max()
    df["stoch_k"] = 100 * (df["close"] - ll) / ((hh - ll) + 1e-9)
    df["stoch_d"] = df["stoch_k"].rolling(3).mean()

    # Williams %R 14
    df["wpr14"] = -100 * (hh - df["close"]) / ((hh - ll) + 1e-9)

    return df

def add_session_features(df: pd.DataFrame, sessions_cfg: dict, vp_cfg: dict, symbol_name: str):
    """
    Adds:
      - session labels (london/newyork/none)
      - session VWAP
      - nearest HVN/LVN level for the session-day
    """
    df = df.copy()
    df["session"] = "none"
    df["session_vwap"] = np.nan
    df["hvn0"] = np.nan
    df["lvn0"] = np.nan

    # precompute typical price + volume
    df["tp"] = (df["high"] + df["low"] + df["close"]) / 3.0
    df["vol"] = df["volume"].astype(float).fillna(0.0)

    # bin size per symbol
    bin_size = float(vp_cfg["bins"].get(symbol_name, vp_cfg.get("default_bin_size", 10)))
    hvn_count = int(vp_cfg.get("hvn_count", 3))
    lvn_count = int(vp_cfg.get("lvn_count", 3))
    smooth_bins = int(vp_cfg.get("smooth_bins", 3))

    enabled = sessions_cfg["enabled"]
    sess_defs = {}
    for s in enabled:
        info = sessions_cfg[s]
        sess_defs[s] = {
            "tz": ZoneInfo(info["tz"]),
            "start": parse_time(info["start"]),
            "end": parse_time(info["end"]),
        }

    # assign session label
    for sess_name, sd in sess_defs.items():
        local = df["time"].dt.tz_convert(sd["tz"])
        mask = local.apply(lambda x: in_window(x.to_pydatetime(), sd["start"], sd["end"]))
        df.loc[mask, "session"] = sess_name

    # session VWAP per day+session
    df["day_utc"] = df["time"].dt.date
    for (d, sess), g in df[df["session"].isin(enabled)].groupby(["day_utc", "session"]):
        pv = (g["tp"] * g["vol"]).cumsum()
        vv = g["vol"].cumsum() + 1e-9
        df.loc[g.index, "session_vwap"] = (pv / vv).values

        # volume profile nodes for this day+session
        hvn, lvn = volume_profile_nodes(g["tp"].values, g["vol"].values, bin_size, smooth_bins, hvn_count, lvn_count)
        if hvn:
            df.loc[g.index, "hvn0"] = hvn[0]
        if lvn:
            df.loc[g.index, "lvn0"] = lvn[0]

    # cleanup
    df.drop(columns=["tp", "vol"], inplace=True)
    return df

def main():
    cfg = load_config()
    sessions_cfg = cfg["sessions"]
    vp_cfg = cfg.get("volume_profile", {"default_bin_size": 10, "bins": {}})

    os.makedirs("features_out", exist_ok=True)

    for sym in cfg["symbols"].keys():
        path = os.path.join("data", f"{sym}_M15.csv")
        if not os.path.exists(path):
            print("Missing:", path)
            continue

        df = pd.read_csv(path)
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df = df.sort_values("time").reset_index(drop=True)

        df = add_indicators(df)
        df = add_session_features(df, sessions_cfg, vp_cfg, sym)

        # ---------------------------------------------------------
        # ADD MISSING ML FEATURES (models expect these exact names)
        # ---------------------------------------------------------

        # returns
        df["ret1"] = df["close"].pct_change(1)
        df["ret4"] = df["close"].pct_change(4)
        df["ret16"] = df["close"].pct_change(16)

        # ATR14 (ensure it exists even if add_indicators didn't add it)
        high = df["high"].astype(float)
        low = df["low"].astype(float)
        close = df["close"].astype(float)

        tr = pd.concat([
            (high - low),
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs()
        ], axis=1).max(axis=1)

        df["atr14"] = tr.rolling(14).mean()

        # distance-in-ATR features (avoid div/0)
        atrv = df["atr14"].replace(0, np.nan)

        # IMPORTANT: your session VWAP column is named session_vwap
        df["dist_vwap_atr"] = (df["close"] - df["session_vwap"]).abs() / atrv
        df["dist_hvn_atr"] = (df["close"] - df["hvn0"]).abs() / atrv
        df["dist_lvn_atr"] = (df["close"] - df["lvn0"]).abs() / atrv

        # EMA stack flags
        df["bull_ema_stack"] = ((df["ema20"] > df["ema50"]) & (df["ema50"] > df["ema200"])).astype(float)
        df["bear_ema_stack"] = ((df["ema20"] < df["ema50"]) & (df["ema50"] < df["ema200"])).astype(float)

        # fill NaNs created by pct_change/rolling/division
        for c in [
            "ret1", "ret4", "ret16",
            "atr14",
            "dist_vwap_atr", "dist_hvn_atr", "dist_lvn_atr",
            "bull_ema_stack", "bear_ema_stack",
        ]:
            df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

        # ---------------------------------------------------------

        out = os.path.join("features_out", f"{sym}_M15_features.csv")
        df.to_csv(out, index=False)
        print("Wrote features:", out)

if __name__ == "__main__":
    main()
