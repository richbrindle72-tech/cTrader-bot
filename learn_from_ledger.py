import os
import yaml
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

LEDGER_PATH = os.path.join("logs", "paper_ledger.csv")
FEATURES_DIR = "features_out"
OUT_DIR = "models"

# Must match training feature order (same as labels_and_train.py FEATURES)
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
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def load_ledger() -> pd.DataFrame:
    if not os.path.exists(LEDGER_PATH):
        raise SystemExit(f"Missing {LEDGER_PATH}. Run paper_ledger.py to create it.")

    df = pd.read_csv(LEDGER_PATH)
    if df.empty:
        raise SystemExit("paper_ledger.csv is empty.")

    # normalize columns
    df["status"] = df.get("status", "").astype(str).str.lower()
    df["symbol"] = df.get("symbol", "").astype(str)
    df["side"] = df.get("side", "").astype(str).str.lower()

    df["open_time"] = pd.to_datetime(df.get("open_time", ""), utc=True, errors="coerce")
    df["close_time"] = pd.to_datetime(df.get("close_time", ""), utc=True, errors="coerce")

    for c in ["entry", "stop", "target", "close_price", "pnl_points"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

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

def build_trade_dataset(df_ledger: pd.DataFrame, sym: str, side: str, max_time_diff_min: int = 20) -> pd.DataFrame:
    """
    Builds training set from CLOSED trades only:
      y=1 if pnl_points > 0 else 0
      X = feature row aligned to open_time (nearest <= open_time, by asof merge)
    """
    trades = df_ledger[
        (df_ledger["status"] == "closed") &
        (df_ledger["symbol"] == sym) &
        (df_ledger["side"] == side) &
        (df_ledger["open_time"].notna())
    ].copy()

    if trades.empty:
        return pd.DataFrame()

    feat = load_features(sym)
    if feat.empty:
        return pd.DataFrame()

    # Ensure features exist
    missing = [c for c in FEATURES if c not in feat.columns]
    if missing:
        print(f"{sym} {side}: missing feature columns in features_out: {missing}")
        return pd.DataFrame()

    trades = trades.sort_values("open_time").reset_index(drop=True)
    feat = feat.sort_values("time").reset_index(drop=True)

    # asof merge: use last available feature row at or before open_time
    merged = pd.merge_asof(
        trades,
        feat[["time"] + FEATURES],
        left_on="open_time",
        right_on="time",
        direction="backward",
        tolerance=pd.Timedelta(minutes=max_time_diff_min)
    )

    merged = merged.dropna(subset=FEATURES)

    # realized outcome label
    merged["y_realized"] = (pd.to_numeric(merged["pnl_points"], errors="coerce") > 0).astype(int)

    return merged

def train_filter_model(sym: str, side: str, data: pd.DataFrame, out_dir: str):
    """
    Train a realized-outcome classifier:
      P(win | features at entry)
    Saved as {sym}_{side}_filter.joblib
    """
    if data.empty:
        print(f"{sym}: no realized data for {side}")
        return

    X = data[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    y = data.loc[X.index, "y_realized"].astype(int)

    if len(X) < 80:
        print(f"{sym}: not enough realized {side} samples ({len(X)}). Need ~80+.")
        return

    # Must have both classes to train
    if y.nunique() < 2:
        print(f"{sym}: realized {side} has only one class (all wins or all losses) — skipping.")
        return

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X.values)

    # Slightly stronger regularization than directional model (helps stability on small data)
    clf = SGDClassifier(
        loss="log_loss",
        alpha=3e-4,
        max_iter=4000,
        tol=1e-3,
        random_state=42
    )
    clf.fit(Xs, y.values)

    ensure_dir(out_dir)
    out = os.path.join(out_dir, f"{sym}_{side}_filter.joblib")
    joblib.dump({"scaler": scaler, "clf": clf, "features": FEATURES}, out)
    print(f"{sym}: trained {side.upper()} FILTER on {len(X)} realized samples (winrate={float(y.mean()):.3f})")

def main():
    cfg = load_cfg()
    ensure_dir(OUT_DIR)

    df_ledger = load_ledger()

    symbols = list((cfg.get("symbols") or {}).keys())
    if not symbols:
        # fallback if config missing
        symbols = sorted(set(df_ledger["symbol"].dropna().unique().tolist()))

    for sym in symbols:
        for side in ("long", "short"):
            ds = build_trade_dataset(df_ledger, sym, side, max_time_diff_min=20)
            train_filter_model(sym, side, ds, OUT_DIR)

    print("Done. Realized filter models saved in ./models")

if __name__ == "__main__":
    main()