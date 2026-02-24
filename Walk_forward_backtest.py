import os
import math
import yaml
import joblib
import numpy as np
import pandas as pd
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta


# ============================
# Config / IO
# ============================

DATA_DIR = "data"
LOGS_DIR = "logs"
MODELS_DIR = "models"
FEATURES_DIR = "features_out"  # optional; only used if you enable extra scoring

os.makedirs(LOGS_DIR, exist_ok=True)


def load_cfg(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def load_model(sym: str, side: str):
    fp = os.path.join(MODELS_DIR, f"{sym}_{side}.joblib")
    if not os.path.exists(fp):
        return None
    return joblib.load(fp)


def model_probability(sym: str, side: str, feat_row: pd.Series) -> float | None:
    """
    Robust probability(y=1) for trained model packs saved by labels_and_train.py:
      pack = {"features": [...], "scaler": ..., "clf": ...}
    """
    pack = load_model(sym, side)
    if pack is None:
        return None

    feats = pack.get("features")
    scaler = pack.get("scaler")
    clf = pack.get("clf")
    if feats is None or scaler is None or clf is None:
        return None

    X = feat_row.reindex(feats)
    X = pd.to_numeric(X, errors="coerce").fillna(0.0).values.reshape(1, -1)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    Xs = scaler.transform(X)

    def prob_class1_from_proba(proba_row):
        if hasattr(clf, "classes_") and clf.classes_ is not None:
            classes = list(clf.classes_)
            if 1 in classes:
                return float(proba_row[classes.index(1)])
        return float(proba_row[-1])

    if hasattr(clf, "predict_proba"):
        p = prob_class1_from_proba(clf.predict_proba(Xs)[0])
    elif hasattr(clf, "decision_function"):
        s = float(clf.decision_function(Xs)[0])
        p = _sigmoid(s)
    else:
        return None

    return float(max(0.01, min(0.99, p)))


def read_bars(sym: str, tf_min: int) -> pd.DataFrame:
    fp = os.path.join(DATA_DIR, f"{sym}_M{tf_min}.csv")
    if not os.path.exists(fp):
        return pd.DataFrame()

    df = pd.read_csv(fp)
    if "time" not in df.columns:
        return pd.DataFrame()

    df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
    df = df.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)

    for c in ("open", "high", "low", "close"):
        if c not in df.columns:
            return pd.DataFrame()
        df[c] = pd.to_numeric(df[c], errors="coerce")

    df = df.dropna(subset=["open", "high", "low", "close"]).reset_index(drop=True)
    return df


# ============================
# Indicators (minimal for WFO)
# ============================

def ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    tr = pd.concat(
        [
            (high - low),
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss.replace(0, np.nan))
    out = 100 - (100 / (1 + rs))
    return out.fillna(50.0)


def build_feature_row(df: pd.DataFrame) -> pd.Series:
    """
    Build a small feature row that matches your *training* pack features
    IF you trained with those exact names.

    If your training pack uses a larger feature set from features_out,
    you can optionally switch to reading the latest row from features_out.
    """
    close = df["close"].astype(float)
    e20 = ema(close, 20).iloc[-1]
    e50 = ema(close, 50).iloc[-1]
    e200 = ema(close, 200).iloc[-1]
    a14 = atr(df, 14).iloc[-1]
    r14 = rsi(close, 14).iloc[-1]

    # Provide some common names; model_probability() will reindex to expected
    return pd.Series(
        {
            "ema20": float(e20),
            "ema50": float(e50),
            "ema200": float(e200),
            "atr14": float(a14) if np.isfinite(a14) else 0.0,
            "rsi14": float(r14),
        }
    )


# ============================
# Trade simulation
# ============================

@dataclass
class Trade:
    symbol: str
    side: str
    open_time: pd.Timestamp
    close_time: pd.Timestamp
    entry: float
    stop: float
    target: float
    close_price: float
    exit_reason: str
    pnl_points: float
    r_mult: float
    score: int
    model_prob: float
    stop_atr_mult: float
    rr: float
    fold: int


def _pf_from_r(r: np.ndarray) -> float:
    wins = r[r > 0]
    losses = r[r < 0]
    gw = float(wins.sum()) if len(wins) else 0.0
    gl = float((-losses).sum()) if len(losses) else 0.0
    if gl > 0:
        return gw / gl
    return 999.0 if gw > 0 else 0.0


def _max_dd_r(r: np.ndarray) -> float:
    eq = np.cumsum(r)
    peak = np.maximum.accumulate(eq)
    dd = eq - peak
    return float(dd.min()) if len(dd) else 0.0


def simulate_one_trade(
    df: pd.DataFrame,
    i_entry: int,
    side: str,
    stop_atr_mult: float,
    rr: float,
    atr_period: int = 14,
    max_hold_bars: int = 16,
) -> tuple[int, Trade | None]:
    """
    Enter at close of i_entry, then check forward bars for stop/target.
    Returns (next_index, trade_or_none)
    """
    if i_entry < 220:
        return i_entry + 1, None

    ts = df.loc[i_entry, "time"]
    entry = float(df.loc[i_entry, "close"])

    a = atr(df.iloc[: i_entry + 1], atr_period).iloc[-1]
    if not np.isfinite(a) or a <= 0:
        return i_entry + 1, None

    stop_dist = stop_atr_mult * float(a)
    if side == "long":
        stop = entry - stop_dist
        target = entry + rr * stop_dist
    else:
        stop = entry + stop_dist
        target = entry - rr * stop_dist

    # walk forward
    end = min(len(df) - 1, i_entry + max_hold_bars)
    exit_reason = "timeout"
    close_time = df.loc[end, "time"]
    close_price = float(df.loc[end, "close"])

    for j in range(i_entry + 1, end + 1):
        hi = float(df.loc[j, "high"])
        lo = float(df.loc[j, "low"])
        t = df.loc[j, "time"]

        if side == "long":
            hit_stop = lo <= stop
            hit_tp = hi >= target
            if hit_stop and hit_tp:
                # conservative: assume stop first
                exit_reason = "stop"
                close_time = t
                close_price = stop
                break
            if hit_stop:
                exit_reason = "stop"
                close_time = t
                close_price = stop
                break
            if hit_tp:
                exit_reason = "target"
                close_time = t
                close_price = target
                break
        else:
            hit_stop = hi >= stop
            hit_tp = lo <= target
            if hit_stop and hit_tp:
                exit_reason = "stop"
                close_time = t
                close_price = stop
                break
            if hit_stop:
                exit_reason = "stop"
                close_time = t
                close_price = stop
                break
            if hit_tp:
                exit_reason = "target"
                close_time = t
                close_price = target
                break

    # pnl points (price units)
    if side == "long":
        pnl_points = close_price - entry
        r_mult = pnl_points / max(1e-9, (entry - stop))
    else:
        pnl_points = entry - close_price
        r_mult = pnl_points / max(1e-9, (stop - entry))

    # next index: after close bar
    next_i = int(df.index[df["time"] == close_time][0]) + 1 if (df["time"] == close_time).any() else (end + 1)

    trade = Trade(
        symbol="",
        side=side,
        open_time=pd.to_datetime(ts, utc=True),
        close_time=pd.to_datetime(close_time, utc=True),
        entry=float(entry),
        stop=float(stop),
        target=float(target),
        close_price=float(close_price),
        exit_reason=str(exit_reason),
        pnl_points=float(pnl_points),
        r_mult=float(r_mult),
        score=0,
        model_prob=0.50,
        stop_atr_mult=float(stop_atr_mult),
        rr=float(rr),
        fold=0,
    )
    return next_i, trade


# ============================
# Walk-forward
# ============================

def make_folds(
    df: pd.DataFrame,
    train_days: int = 40,
    test_days: int = 10,
    step_days: int = 10,
):
    """
    Produces rolling folds by time.
    """
    t0 = df["time"].min()
    t1 = df["time"].max()
    if pd.isna(t0) or pd.isna(t1):
        return []

    folds = []
    start_train = t0

    fold_id = 1
    while True:
        end_train = start_train + pd.Timedelta(days=train_days)
        end_test = end_train + pd.Timedelta(days=test_days)

        if end_test > t1:
            break

        folds.append((fold_id, start_train, end_train, end_train, end_test))
        fold_id += 1
        start_train = start_train + pd.Timedelta(days=step_days)

    return folds


def score_side_simple(df: pd.DataFrame) -> tuple[int, int]:
    """
    Lightweight "score" so wfo_trades.csv has score column.
    (Your real scoring is in signal_engine; WFO just needs something stable.)
    """
    close = df["close"].astype(float)
    e20 = ema(close, 20).iloc[-1]
    e50 = ema(close, 50).iloc[-1]
    e200 = ema(close, 200).iloc[-1]
    r14 = rsi(close, 14).iloc[-1]

    L = 0
    S = 0
    if e20 > e50 > e200:
        L += 40
    if e20 < e50 < e200:
        S += 40
    if r14 < 35:
        L += 20
    if r14 > 65:
        S += 20
    return int(L), int(S)


def run_fold_for_params(
    sym: str,
    df: pd.DataFrame,
    t_test0: pd.Timestamp,
    t_test1: pd.Timestamp,
    stop_atr_mult: float,
    rr: float,
    prob_gate: float,
    use_model_gate: bool,
    fold_id: int,
) -> list[Trade]:
    """
    Simulate trades in the TEST window only, using dominant direction
    from simple scoring and optional ML probability gating.
    """
    sub = df[(df["time"] >= t_test0) & (df["time"] < t_test1)].copy().reset_index(drop=True)
    if len(sub) < 260:
        return []

    trades: list[Trade] = []
    i = 220

    while i < len(sub) - 2:
        window = sub.iloc[: i + 1]
        long_score, short_score = score_side_simple(window)

        if long_score == short_score:
            i += 1
            continue

        side = "long" if long_score > short_score else "short"
        score = long_score if side == "long" else short_score

        # model gating (optional)
        model_p = 0.50
        if use_model_gate:
            feat_row = build_feature_row(window)
            p = model_probability(sym, side, feat_row)
            if p is None:
                i += 1
                continue
            model_p = float(p)
            if model_p < prob_gate:
                i += 1
                continue

        next_i, tr = simulate_one_trade(
            sub, i, side=side, stop_atr_mult=stop_atr_mult, rr=rr,
            atr_period=14, max_hold_bars=16
        )
        if tr is None:
            i += 1
            continue

        tr.symbol = sym
        tr.score = int(score)
        tr.model_prob = float(model_p)
        tr.fold = int(fold_id)

        trades.append(tr)
        i = max(next_i, i + 1)

    return trades


def summarize_trades(trades: list[Trade]) -> dict:
    if not trades:
        return {"trades": 0, "win_rate": 0.0, "avg_r": 0.0, "pf": 0.0, "sum_r": 0.0, "max_dd_r": 0.0}
    r = np.array([t.r_mult for t in trades], dtype=float)
    return {
        "trades": int(len(r)),
        "win_rate": float((r > 0).mean()),
        "avg_r": float(r.mean()),
        "pf": float(_pf_from_r(r)),
        "sum_r": float(r.sum()),
        "max_dd_r": float(_max_dd_r(r)),
    }


def trades_to_df(trades: list[Trade]) -> pd.DataFrame:
    rows = []
    for t in trades:
        rows.append(
            {
                "symbol": t.symbol,
                "group": "",  # optional placeholder
                "side": t.side,
                "open_time": t.open_time.isoformat(),
                "close_time": t.close_time.isoformat(),
                "entry": t.entry,
                "stop": t.stop,
                "target": t.target,
                "close_price": t.close_price,
                "exit_reason": t.exit_reason,
                "pnl_points": t.pnl_points,
                "r_mult": t.r_mult,
                "score": t.score,
                "model_prob": t.model_prob,
                "stop_atr_mult": t.stop_atr_mult,
                "rr": t.rr,
                "fold": t.fold,
            }
        )
    return pd.DataFrame(rows)


def main():
    cfg = load_cfg()

    tf_min = int((cfg.get("timeframe", {}) or {}).get("minutes", 15))
    lookback_days = int((cfg.get("timeframe", {}) or {}).get("lookback_days", 365))

    symbols = list((cfg.get("symbols") or {}).keys())
    if not symbols:
        symbols = ["XAUUSD", "XAGUSD", "UK100", "SP500", "NAS100", "DAX30"]

    # Fold settings (you can tune these in config later if you want)
    train_days = int((cfg.get("wfo", {}) or {}).get("train_days", 40))
    test_days = int((cfg.get("wfo", {}) or {}).get("test_days", 10))
    step_days = int((cfg.get("wfo", {}) or {}).get("step_days", 10))

    # Parameter grid
    stop_grid = (cfg.get("wfo", {}) or {}).get("stop_atr_mult_grid", [1.0, 1.25, 1.5, 1.75, 2.0])
    rr_grid = (cfg.get("wfo", {}) or {}).get("rr_grid", [0.8, 1.0, 1.2, 1.4])

    stop_grid = [float(x) for x in stop_grid]
    rr_grid = [float(x) for x in rr_grid]

    # Optional model gate during WFO (recommend True because your system relies on it)
    use_model_gate = bool((cfg.get("wfo", {}) or {}).get("use_model_gate", True))
    prob_gate = float((cfg.get("wfo", {}) or {}).get("prob_gate", 0.55))

    all_fold_rows = []
    all_test_trades: list[Trade] = []

    # Use a common date range anchor: last lookback_days
    end = pd.Timestamp.now(tz="UTC")
    start = end - pd.Timedelta(days=lookback_days)

    # Load once per symbol
    sym_dfs = {}
    for sym in symbols:
        df = read_bars(sym, tf_min)
        if df.empty:
            print(f"[SKIP] {sym}: missing/empty data/{sym}_M{tf_min}.csv")
            continue
        df = df[(df["time"] >= start) & (df["time"] <= end)].copy().reset_index(drop=True)
        if len(df) < 600:
            print(f"[SKIP] {sym}: not enough bars in lookback window")
            continue
        sym_dfs[sym] = df

    if not sym_dfs:
        print("No symbols have sufficient data. Aborting.")
        return

    # Build folds based on the first symbol's calendar (good enough for aligned 15m CFDs)
    ref_df = next(iter(sym_dfs.values()))
    folds = make_folds(ref_df, train_days=train_days, test_days=test_days, step_days=step_days)
    if not folds:
        print("Not enough history to create folds. Increase lookback_days or reduce train/test.")
        return

    for fold_id, t_train0, t_train1, t_test0, t_test1 in folds:
        print("\n" + "=" * 80)
        print(f"FOLD {fold_id}: TRAIN {t_train0} -> {t_train1} | TEST {t_test0} -> {t_test1}")
        print("=" * 80)

        # Pick best params on TRAIN by running train-window trades (same simulator)
        best = None
        best_obj = -1e18
        best_train_metrics = None

        for s_mult in stop_grid:
            for rr in rr_grid:
                train_trades = []
                for sym, df in sym_dfs.items():
                    # run the same logic in train window (for selection only)
                    tr = run_fold_for_params(
                        sym, df,
                        t_test0=t_train0, t_test1=t_train1,
                        stop_atr_mult=s_mult, rr=rr,
                        prob_gate=prob_gate, use_model_gate=use_model_gate,
                        fold_id=fold_id
                    )
                    train_trades.extend(tr)

                m = summarize_trades(train_trades)
                # objective: PF + avg_r, small reward for more trades, penalize big DD
                obj = (0.9 * m["pf"]) + (1.4 * m["avg_r"]) + (0.002 * m["trades"]) + (0.01 * m["max_dd_r"])
                if obj > best_obj:
                    best_obj = obj
                    best = (float(s_mult), float(rr))
                    best_train_metrics = m

        # Now evaluate TEST using best params
        test_trades = []
        if best is not None:
            s_mult, rr = best
            for sym, df in sym_dfs.items():
                tr = run_fold_for_params(
                    sym, df,
                    t_test0=t_test0, t_test1=t_test1,
                    stop_atr_mult=s_mult, rr=rr,
                    prob_gate=prob_gate, use_model_gate=use_model_gate,
                    fold_id=fold_id
                )
                test_trades.extend(tr)

            test_metrics = summarize_trades(test_trades)

            print(f"BEST (train): {best} | train metrics: {best_train_metrics}")
            print(f"TEST metrics: {test_metrics}")

            # fold log row
            all_fold_rows.append(
                {
                    "fold": fold_id,
                    "train_start": t_train0.isoformat(),
                    "train_end": t_train1.isoformat(),
                    "test_start": t_test0.isoformat(),
                    "test_end": t_test1.isoformat(),
                    "best_stop_atr_mult": s_mult,
                    "best_rr": rr,
                    "train_trades": best_train_metrics["trades"] if best_train_metrics else 0,
                    "train_pf": best_train_metrics["pf"] if best_train_metrics else 0.0,
                    "train_avg_r": best_train_metrics["avg_r"] if best_train_metrics else 0.0,
                    "test_trades": test_metrics["trades"],
                    "test_pf": test_metrics["pf"],
                    "test_avg_r": test_metrics["avg_r"],
                    "test_sum_r": test_metrics["sum_r"],
                    "test_max_dd_r": test_metrics["max_dd_r"],
                }
            )

            all_test_trades.extend(test_trades)

    # Summary (test only)
    print("\n" + "=" * 80)
    print("WALK-FORWARD SUMMARY (TEST TRADES ONLY)")
    print("=" * 80)
    summary = summarize_trades(all_test_trades)
    print(summary)

    # Save outputs
    df_folds = pd.DataFrame(all_fold_rows)
    df_trades = trades_to_df(all_test_trades)

    folds_path = os.path.join(LOGS_DIR, "wfo_folds.csv")
    trades_path = os.path.join(LOGS_DIR, "wfo_trades.csv")

    df_folds.to_csv(folds_path, index=False)
    df_trades.to_csv(trades_path, index=False)

    print("\nSaved:")
    print(f" - {folds_path}")
    print(f" - {trades_path}")


if __name__ == "__main__":
    main()
