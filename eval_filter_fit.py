import os
import sys
import joblib
import numpy as np
import pandas as pd

WFO_PATH = os.path.join("logs", "wfo_trades.csv")
FEATURES_DIR = "features_out"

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

def _pick_col(df: pd.DataFrame, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def load_wfo():
    if not os.path.exists(WFO_PATH):
        raise SystemExit(f"Missing {WFO_PATH}")

    df = pd.read_csv(WFO_PATH)
    if df.empty:
        raise SystemExit("wfo_trades.csv is empty")

    sym_col   = _pick_col(df, ["symbol", "sym", "instrument"])
    side_col  = _pick_col(df, ["side", "direction", "dir"])
    et_col    = _pick_col(df, ["open_time", "entry_time", "open_ts", "time", "ts", "timestamp"])
    pnl_col   = _pick_col(df, ["pnl_points", "pnl", "pnl_pts", "profit", "net_pnl", "r_mult", "R", "pnl_r"])
    win_col   = _pick_col(df, ["win", "is_win", "outcome", "result"])

    if sym_col is None or side_col is None or et_col is None:
        raise SystemExit(f"Could not auto-detect columns. Found: {df.columns.tolist()}")

    df = df.copy()
    df["symbol"] = df[sym_col].astype(str).str.strip()

    side_raw = df[side_col].astype(str).str.lower().str.strip()
    df["side"] = side_raw.replace({
        "buy": "long", "sell": "short",
        "1": "long", "-1": "short",
        "longs": "long", "shorts": "short",
    })

    df["entry_time"] = pd.to_datetime(df[et_col], utc=True, errors="coerce")

    # y_win
    if win_col is not None:
        wr = df[win_col].astype(str).str.lower()
        y = wr.isin(["1","true","t","yes","y","win","tp","target"]).astype(int)
        loss_mask = wr.isin(["0","false","f","no","n","loss","sl","stop"])
        y = y.where(~loss_mask, other=0)
        df["y_win"] = y
    elif pnl_col is not None:
        pnl = pd.to_numeric(df[pnl_col], errors="coerce")
        df["y_win"] = (pnl > 0).astype(int)
    else:
        raise SystemExit("Need win/outcome or pnl column to infer win/loss")

    df = df.dropna(subset=["symbol","side","entry_time","y_win"])
    df = df[df["side"].isin(["long","short"])].copy()
    return df

def load_features(sym: str) -> pd.DataFrame:
    fp = os.path.join(FEATURES_DIR, f"{sym}_M15_features.csv")
    if not os.path.exists(fp):
        return pd.DataFrame()
    df = pd.read_csv(fp)
    if "time" not in df.columns:
        return pd.DataFrame()
    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df = df.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)
    return df

def build_dataset(df_wfo: pd.DataFrame, sym: str, side: str, max_time_diff_min: int = 20) -> pd.DataFrame:
    trades = df_wfo[(df_wfo["symbol"] == sym) & (df_wfo["side"] == side)].copy()
    if trades.empty:
        return pd.DataFrame()

    feat = load_features(sym)
    if feat.empty:
        return pd.DataFrame()

    missing = [c for c in FEATURES if c not in feat.columns]
    if missing:
        raise SystemExit(f"{sym}: missing features columns: {missing}")

    trades = trades.sort_values("entry_time").reset_index(drop=True)
    feat = feat.sort_values("time").reset_index(drop=True)

    merged = pd.merge_asof(
        trades,
        feat[["time"] + FEATURES],
        left_on="entry_time",
        right_on="time",
        direction="backward",
        tolerance=pd.Timedelta(minutes=max_time_diff_min)
    )
    merged = merged.dropna(subset=FEATURES)
    return merged

def score(pack, data: pd.DataFrame):
    feats = pack["features"]
    scaler = pack["scaler"]
    clf = pack["clf"]
    flip = bool(pack.get("flip", False))

    X = data[feats].astype(float).replace([np.inf,-np.inf], np.nan).fillna(0.0).values
    Xs = scaler.transform(X)

    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(Xs)
        classes = list(getattr(clf, "classes_", []))
        idx1 = classes.index(1) if 1 in classes else -1
        p = proba[:, idx1]
    else:
        s = clf.decision_function(Xs)
        p = 1.0 / (1.0 + np.exp(-s))

    p = np.clip(p.astype(float), 0.01, 0.99)
    if flip:
        p = 1.0 - p
    return p

def main():
    sym = sys.argv[1] if len(sys.argv) > 1 else "XAUUSD"
    side = sys.argv[2] if len(sys.argv) > 2 else "long"

    model_path = os.path.join("models", f"{sym}_{side}_filter.joblib")
    if not os.path.exists(model_path):
        raise SystemExit(f"Missing filter model: {model_path}")

    pack = joblib.load(model_path)
    df_wfo = load_wfo()
    ds = build_dataset(df_wfo, sym, side)

    if ds.empty:
        raise SystemExit(f"No dataset built for {sym} {side}")

    p = score(pack, ds)
    y = ds["y_win"].astype(int).values

    m1 = float(np.mean(p[y == 1])) if np.any(y == 1) else float("nan")
    m0 = float(np.mean(p[y == 0])) if np.any(y == 0) else float("nan")

    # simple AUC-like direction test (not full AUC)
    direction_ok = m1 > m0

    print(f"=== FIT CHECK {sym} {side} ===")
    print("n:", len(y), "wins:", int((y==1).sum()), "losses:", int((y==0).sum()))
    print("mean p | win:", round(m1, 4))
    print("mean p | loss:", round(m0, 4))
    print("direction_ok (mean_win > mean_loss):", direction_ok)

    # How extreme are outputs?
    print("p percentiles:", [float(x) for x in np.percentile(p, [1,5,25,50,75,95,99])])

if __name__ == "__main__":
    main()