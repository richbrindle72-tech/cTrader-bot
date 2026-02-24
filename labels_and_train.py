import os
import glob
import yaml
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler

FEATURES = [
    # price/returns
    "ret1", "ret4", "ret16",
    # EMAs
    "ema20", "ema50", "ema200",
    # oscillators/momentum
    "rsi14", "macd", "macd_signal", "macd_hist",
    "stoch_k", "stoch_d", "wpr14",
    # session context
    "session_vwap", "hvn0", "lvn0",
    # volatility
    "atr14",
    # distances
    "dist_vwap_atr", "dist_hvn_atr", "dist_lvn_atr",
    # trend flags
    "bull_ema_stack", "bear_ema_stack",
]


def load_cfg():
    with open("config.yaml", "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dir(p):
    os.makedirs(p, exist_ok=True)


def compute_atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs()
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1/n, adjust=False).mean()


def add_basic_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = df.copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)

    # returns
    df["ret1"] = df["close"].pct_change()
    df["ret4"] = df["close"].pct_change(4)
    df["ret16"] = df["close"].pct_change(16)

    # ATR
    atr_n = int(cfg["model"]["atr_period"])
    df["atr14"] = compute_atr(df, atr_n)

    # trend flags (EMA stack)
    df["bull_ema_stack"] = ((df["ema20"] > df["ema50"]) & (df["ema50"] > df["ema200"])).astype(int)
    df["bear_ema_stack"] = ((df["ema20"] < df["ema50"]) & (df["ema50"] < df["ema200"])).astype(int)

    # distances in ATR units
    eps = 1e-9
    df["dist_vwap_atr"] = ((df["close"] - df["session_vwap"]).abs()) / (df["atr14"] + eps)
    df["dist_hvn_atr"] = ((df["close"] - df["hvn0"]).abs()) / (df["atr14"] + eps)
    df["dist_lvn_atr"] = ((df["close"] - df["lvn0"]).abs()) / (df["atr14"] + eps)

    return df


def label_outcomes(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Creates y_long and y_short based on whether TP is hit before SL in next H bars.
    TP/SL are ATR-based for label creation (execution later uses hybrid stops).
    """
    df = df.copy()
    H = int(cfg["model"]["horizon_bars"])
    atr_sl = float(cfg["model"]["atr_sl_mult"])
    atr_tp = float(cfg["model"]["atr_tp_mult"])

    # future highs/lows over horizon
    fut_high = df["high"].shift(-1).rolling(H).max()
    fut_low = df["low"].shift(-1).rolling(H).min()

    sl_dist = atr_sl * df["atr14"]
    tp_dist = atr_tp * df["atr14"]

    # Long: TP before SL approximation using horizon extremes
    long_tp_hit = fut_high >= (df["close"] + tp_dist)
    long_sl_hit = fut_low <= (df["close"] - sl_dist)

    # Short
    short_tp_hit = fut_low <= (df["close"] - tp_dist)
    short_sl_hit = fut_high >= (df["close"] + sl_dist)

    # If both hit within horizon, we mark as 0 (ambiguous) for training stability.
    df["y_long"] = (long_tp_hit & ~long_sl_hit).astype(int)
    df["y_short"] = (short_tp_hit & ~short_sl_hit).astype(int)

    # remove ambiguous both-hit cases
    both_long = (long_tp_hit & long_sl_hit)
    both_short = (short_tp_hit & short_sl_hit)
    df.loc[both_long, "y_long"] = np.nan
    df.loc[both_short, "y_short"] = np.nan

    return df


def prep_xy(df: pd.DataFrame, target_col: str):
    X = df[FEATURES].astype(float)
    y = df[target_col].astype(float)
    good = y.notna()
    X = X.loc[good].replace([np.inf, -np.inf], np.nan).dropna()
    y = y.loc[X.index].astype(int)
    return X, y


def train_symbol_models(sym: str, df: pd.DataFrame, out_dir: str):
    """
    Train separate models for long and short.
    We store (scaler, clf) using joblib.
    """
    ensure_dir(out_dir)

    # Long model
    Xl, yl = prep_xy(df, "y_long")
    if len(Xl) > 200:
        scaler_l = StandardScaler()
        Xl_s = scaler_l.fit_transform(Xl.values)
        clf_l = SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=2000, tol=1e-3, random_state=42)
        clf_l.fit(Xl_s, yl.values)
        joblib.dump({"scaler": scaler_l, "clf": clf_l, "features": FEATURES}, os.path.join(out_dir, f"{sym}_long.joblib"))
        print(f"{sym}: trained LONG on {len(Xl)} samples")
    else:
        print(f"{sym}: not enough LONG samples ({len(Xl)})")

    # Short model
    Xs, ys = prep_xy(df, "y_short")
    if len(Xs) > 200:
        scaler_s = StandardScaler()
        Xs_s = scaler_s.fit_transform(Xs.values)
        clf_s = SGDClassifier(loss="log_loss", alpha=1e-4, max_iter=2000, tol=1e-3, random_state=42)
        clf_s.fit(Xs_s, ys.values)
        joblib.dump({"scaler": scaler_s, "clf": clf_s, "features": FEATURES}, os.path.join(out_dir, f"{sym}_short.joblib"))
        print(f"{sym}: trained SHORT on {len(Xs)} samples")
    else:
        print(f"{sym}: not enough SHORT samples ({len(Xs)})")


def main():
    cfg = load_cfg()
    in_dir = "features_out"
    out_dir = "models"
    ensure_dir(out_dir)

    files = sorted(glob.glob(os.path.join(in_dir, "*_M15_features.csv")))
    if not files:
        raise SystemExit("No feature files found in features_out/. Run build_features.py first.")

    for fp in files:
        sym = os.path.basename(fp).replace("_M15_features.csv", "")
        df = pd.read_csv(fp)
        df = add_basic_features(df, cfg)
        df = label_outcomes(df, cfg)

        # Persist labeled dataset (optional but helpful)
        ensure_dir("labeled_out")
        df.to_csv(os.path.join("labeled_out", f"{sym}_M15_labeled.csv"), index=False)

        train_symbol_models(sym, df, out_dir)

    print("Done. Models saved in ./models")


if __name__ == "__main__":
    main()