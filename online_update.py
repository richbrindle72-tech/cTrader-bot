import os
import yaml
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "ret1", "ret4", "ret16",
    "ema20", "ema50", "ema200",
    "rsi14", "macd", "macd_signal", "macd_hist",
    "stoch_k", "stoch_d", "wpr14",
    "session_vwap", "hvn0", "lvn0",
    "atr14",
    "dist_vwap_atr", "dist_hvn_atr", "dist_lvn_atr",
    "bull_ema_stack", "bear_ema_stack",
]

def load_cfg():
    with open("config.yaml","r",encoding="utf-8") as f:
        return yaml.safe_load(f)

def compute_atr(df, n=14):
    high = df["high"]; low = df["low"]; close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([(high-low), (high-prev_close).abs(), (low-prev_close).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, adjust=False).mean()

def add_features(df):
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)

    df["ret1"] = df["close"].pct_change()
    df["ret4"] = df["close"].pct_change(4)
    df["ret16"] = df["close"].pct_change(16)
    if "atr14" not in df.columns:
        df["atr14"] = compute_atr(df, 14)

    df["bull_ema_stack"] = ((df["ema20"] > df["ema50"]) & (df["ema50"] > df["ema200"])).astype(int)
    df["bear_ema_stack"] = ((df["ema20"] < df["ema50"]) & (df["ema50"] < df["ema200"])).astype(int)

    eps = 1e-9
    df["dist_vwap_atr"] = (df["close"] - df["session_vwap"]).abs() / (df["atr14"] + eps)
    df["dist_hvn_atr"] = (df["close"] - df["hvn0"]).abs() / (df["atr14"] + eps)
    df["dist_lvn_atr"] = (df["close"] - df["lvn0"]).abs() / (df["atr14"] + eps)
    return df

def label_last(df, horizon=16, atr_sl=1.0, atr_tp=1.2):
    """
    Label the *most recent fully-labelable row* (needs horizon future bars).
    We'll label the row at index = len(df)-1-horizon.
    """
    if len(df) < horizon + 50:
        return None

    i = len(df) - 1 - horizon
    row = df.iloc[i]
    atr = float(row["atr14"])
    if not np.isfinite(atr) or atr <= 0:
        return None

    sl = atr_sl * atr
    tp = atr_tp * atr

    fut = df.iloc[i+1:i+1+horizon]
    fut_high = fut["high"].max()
    fut_low = fut["low"].min()
    entry = float(row["close"])

    y_long = int((fut_high >= entry + tp) and not (fut_low <= entry - sl))
    y_short = int((fut_low <= entry - tp) and not (fut_high >= entry + sl))

    # ambiguous case: both hit -> skip
    if (fut_high >= entry + tp) and (fut_low <= entry - sl):
        return None

    feat = row.reindex(FEATURES).astype(float).replace([np.inf, -np.inf], np.nan)
    if feat.isna().any():
        return None

    return feat.values.reshape(1, -1), y_long, y_short

def load_or_init(sym, side):
    path = os.path.join("models", f"{sym}_{side}.joblib")
    if os.path.exists(path):
        return joblib.load(path)

    scaler = StandardScaler()
    clf = SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=1, tol=None, random_state=42)
    return {"scaler": scaler, "clf": clf, "features": FEATURES, "is_fitted": False}

def save_model(sym, side, pack):
    os.makedirs("models", exist_ok=True)
    joblib.dump(pack, os.path.join("models", f"{sym}_{side}.joblib"))

def partial_fit_pack(pack, X, y):
    clf = pack["clf"]
    scaler = pack["scaler"]

    if not pack.get("is_fitted", False):
        # fit scaler on first sample
        scaler.mean_ = np.zeros(X.shape[1])
        scaler.scale_ = np.ones(X.shape[1])
        scaler.n_features_in_ = X.shape[1]
        Xs = scaler.transform(X)
        clf.partial_fit(Xs, np.array([y]), classes=np.array([0,1]))
        pack["is_fitted"] = True
        return pack

    Xs = scaler.transform(X)
    clf.partial_fit(Xs, np.array([y]))
    return pack

def main():
    cfg = load_cfg()
    horizon = int(cfg["model"]["horizon_bars"])
    atr_sl = float(cfg["model"]["atr_sl_mult"])
    atr_tp = float(cfg["model"]["atr_tp_mult"])

    for sym in cfg["symbols"].keys():
        fp = os.path.join("features_out", f"{sym}_M15_features.csv")
        if not os.path.exists(fp):
            continue

        df = pd.read_csv(fp)
        df = add_features(df)

        labeled = label_last(df, horizon=horizon, atr_sl=atr_sl, atr_tp=atr_tp)
        if labeled is None:
            print(sym, "no new label to update yet")
            continue

        X, y_long, y_short = labeled

        # LONG
        pack_l = load_or_init(sym, "long")
        pack_l = partial_fit_pack(pack_l, X, y_long)
        save_model(sym, "long", pack_l)

        # SHORT
        pack_s = load_or_init(sym, "short")
        pack_s = partial_fit_pack(pack_s, X, y_short)
        save_model(sym, "short", pack_s)

        print(sym, "updated models with 1 new sample")

if __name__ == "__main__":
    main()