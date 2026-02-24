import os
import yaml
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score


WFO_PATH = os.path.join("logs", "wfo_trades.csv")
FEATURES_DIR = "features_out"
OUT_DIR = "models"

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

def save_cfg(cfg: dict):
    with open("config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

def ensure_dir(p):
    os.makedirs(p, exist_ok=True)

def _pick_col(df: pd.DataFrame, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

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

def load_wfo() -> pd.DataFrame:
    if not os.path.exists(WFO_PATH):
        raise SystemExit(f"Missing {WFO_PATH}")

    df = pd.read_csv(WFO_PATH)
    if df.empty:
        raise SystemExit("wfo_trades.csv is empty")

    sym_col   = _pick_col(df, ["symbol", "sym", "instrument"])
    side_col  = _pick_col(df, ["side", "direction", "dir"])
    et_col    = _pick_col(df, ["open_time", "entry_time", "time", "ts", "timestamp"])
    pnl_col   = _pick_col(df, ["pnl_points", "pnl", "profit", "net_pnl", "r_mult", "R"])
    win_col   = _pick_col(df, ["win", "is_win", "outcome", "result"])

    if sym_col is None or side_col is None or et_col is None:
        raise SystemExit(
            "Could not auto-detect required columns in wfo_trades.csv.\n"
            f"Found columns: {df.columns.tolist()}\n"
            "Need at least symbol + side + open_time/entry_time."
        )

    df = df.copy()
    df["symbol"] = df[sym_col].astype(str).str.strip()

    side_raw = df[side_col].astype(str).str.lower().str.strip()
    df["side"] = side_raw.replace({
        "buy": "long",
        "sell": "short",
        "1": "long",
        "-1": "short",
        "longs": "long",
        "shorts": "short",
    })

    df["entry_time"] = pd.to_datetime(df[et_col], utc=True, errors="coerce")

    if win_col is not None:
        wr = df[win_col].astype(str).str.lower()
        y = wr.isin(["1", "true", "t", "yes", "y", "win", "tp", "target"]).astype(int)
        loss_mask = wr.isin(["0", "false", "f", "no", "n", "loss", "sl", "stop"])
        y = y.where(~loss_mask, other=0)
        df["y_win"] = y
    elif pnl_col is not None:
        pnl = pd.to_numeric(df[pnl_col], errors="coerce")
        df["y_win"] = (pnl > 0).astype(int)
    else:
        raise SystemExit("Need win/outcome or pnl column to infer win/loss.")

    df = df.dropna(subset=["symbol", "side", "entry_time", "y_win"])
    df = df[df["side"].isin(["long", "short"])].copy()
    return df

def build_dataset_for_symbol(df_wfo: pd.DataFrame, sym: str, side: str, max_time_diff_min: int = 20) -> pd.DataFrame:
    trades = df_wfo[(df_wfo["symbol"] == sym) & (df_wfo["side"] == side)].copy()
    if trades.empty:
        return pd.DataFrame()

    feat = load_features(sym)
    if feat.empty:
        return pd.DataFrame()

    missing = [c for c in FEATURES if c not in feat.columns]
    if missing:
        print(f"{sym} {side}: missing feature columns: {missing}")
        return pd.DataFrame()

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

def train_filter_model(sym: str, side: str, data: pd.DataFrame):
    if data.empty:
        print(f"{sym}: no WFO data for {side}")
        return

    X = data[FEATURES].astype(float).replace([np.inf, -np.inf], np.nan).dropna()
    y = data.loc[X.index, "y_win"].astype(int)

    if len(X) < 50:
        print(f"{sym}: not enough WFO {side} samples ({len(X)}). Need ~50+.")
        return

    if y.nunique() < 2:
        print(f"{sym}: WFO {side} has only one class — skipping.")
        return

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X.values)

    clf = SGDClassifier(
        loss="log_loss",
        alpha=3e-4,
        max_iter=4000,
        tol=1e-3,
        random_state=42,
        class_weight="balanced"
    )
    clf.fit(Xs, y.values)

    # ---- detect inversion on training set (quick sanity) ----
    flip = False
    try:
        p = clf.predict_proba(Xs)
        # probability of class 1 (win)
        if hasattr(clf, "classes_") and clf.classes_ is not None:
            classes = list(clf.classes_)
            idx1 = classes.index(1) if 1 in classes else -1
        else:
            idx1 = -1

        p1 = p[:, idx1].astype(float)
        m1 = float(p1[y.values == 1].mean()) if (y.values == 1).any() else 0.0
        m0 = float(p1[y.values == 0].mean()) if (y.values == 0).any() else 0.0
        # if inverted by margin, mark flip
        if (m0 - m1) > 0.05:
            flip = True
    except Exception:
        flip = False

    ensure_dir(OUT_DIR)
    out = os.path.join(OUT_DIR, f"{sym}_{side}_filter.joblib")
    joblib.dump(
        {
            "scaler": scaler,
            "clf": clf,
            "features": FEATURES,
            "n_samples": int(len(X)),
            "flip": bool(flip),
        },
        out
    )

    wr = float(y.mean())
    flip_txt = " [FLIP]" if flip else ""
    print(f"{sym}: trained {side.upper()} FILTER on {len(X)} samples (winrate={wr:.3f}){flip_txt}")



def _pf_from_r(r: np.ndarray) -> float:
    wins = r[r > 0]
    losses = r[r < 0]
    gross_win = float(wins.sum()) if len(wins) else 0.0
    gross_loss = float((-losses).sum()) if len(losses) else 0.0
    if gross_loss > 0:
        return gross_win / gross_loss
    return 999.0 if gross_win > 0 else 0.0

def pick_best_sl_tp_per_symbol(df_wfo: pd.DataFrame, min_trades: int = 20) -> dict:
    required = {"symbol", "stop_atr_mult", "rr", "r_mult"}
    missing = [c for c in required if c not in df_wfo.columns]
    if missing:
        print(f"[WARN] Cannot learn SL/TP — missing columns: {missing}")
        return {}

    df = df_wfo.copy()
    df["symbol"] = df["symbol"].astype(str).str.strip()
    df["stop_atr_mult"] = pd.to_numeric(df["stop_atr_mult"], errors="coerce")
    df["rr"] = pd.to_numeric(df["rr"], errors="coerce")
    df["r_mult"] = pd.to_numeric(df["r_mult"], errors="coerce")
    df = df.dropna(subset=["symbol", "stop_atr_mult", "rr", "r_mult"])

    out = {}
    for sym, gsym in df.groupby("symbol"):
        best = None
        best_obj = -1e18

        for (s_mult, rr), gp in gsym.groupby(["stop_atr_mult", "rr"]):
            r = gp["r_mult"].astype(float).values
            if len(r) < min_trades:
                continue

            pf = _pf_from_r(r)
            avg_r = float(np.mean(r)) if len(r) else 0.0
            win_rate = float((r > 0).mean()) if len(r) else 0.0
            obj = (0.65 * pf) + (1.25 * avg_r) + (0.10 * win_rate) + (0.01 * len(r))

            if obj > best_obj:
                best_obj = obj
                best = {
                    "stop_atr_mult": float(s_mult),
                    "rr": float(rr),
                    "trades": int(len(r)),
                    "pf": float(pf),
                    "avg_r": float(avg_r),
                    "win_rate": float(win_rate),
                }

        if best is not None:
            out[sym] = best
    return out

def write_per_symbol_sl_tp(cfg: dict, best_map: dict, min_stop_atr_mult_default: float = 0.8) -> dict:
    trade_cfg = cfg.setdefault("trade", {})
    per_sym = trade_cfg.setdefault("per_symbol", {})
    for sym, v in best_map.items():
        per_sym.setdefault(sym, {})
        per_sym[sym]["stop_atr_mult"] = float(v["stop_atr_mult"])
        per_sym[sym]["rr"] = float(v["rr"])
        per_sym[sym].setdefault("min_stop_atr_mult", float(min_stop_atr_mult_default))
    return cfg

def _ema_update(old: float, new: float, alpha: float) -> float:
    alpha = max(0.0, min(1.0, float(alpha)))
    return float((1.0 - alpha) * float(old) + alpha * float(new))

def learn_side_thresholds_smoothed(cfg: dict, df_wfo: pd.DataFrame):
    """
    Writes into:
      model.per_symbol.<sym>.<side>.score_threshold
      model.per_symbol.<sym>.<side>.prob_threshold

    Smoothed so no sudden behaviour changes.
    """
    thcfg = (cfg.get("model", {}) or {}).get("threshold_learning", {}) or {}
    if not bool(thcfg.get("enabled", True)):
        return cfg

    min_trades = int(thcfg.get("min_trades", 120))
    alpha = float(thcfg.get("alpha", 0.15))  # smoothing factor

    base_prob = float((cfg.get("model", {}) or {}).get("prob_threshold", 0.65))
    bad_pf_raise = float(thcfg.get("bad_pf_raise_prob", 0.05))
    good_pf_lower = float(thcfg.get("good_pf_lower_prob", 0.02))

    m = cfg.setdefault("model", {})
    per = m.setdefault("per_symbol", {})

    print("\n[THRESH] Learning side-aware thresholds (smoothed):")

    for (sym, side), g in df_wfo.groupby(["symbol", "side"]):
        g = g.copy()
        if len(g) < min_trades:
            print(f"  {sym} {side}: skip (trades={len(g)} < {min_trades})")
            continue

        # compute PF/avgR from r_mult
        if "r_mult" not in g.columns:
            print(f"  {sym} {side}: skip (missing r_mult)")
            continue
        r = pd.to_numeric(g["r_mult"], errors="coerce").dropna().values
        if len(r) < min_trades:
            print(f"  {sym} {side}: skip (valid r={len(r)} < {min_trades})")
            continue

        pf = _pf_from_r(r)
        avg_r = float(np.mean(r)) if len(r) else 0.0

        # candidate score threshold based on trade score distribution (stronger tail)
        if "score" in g.columns:
            scores = pd.to_numeric(g["score"], errors="coerce").dropna().values
            if len(scores) >= min_trades:
                cand_score = int(np.percentile(scores, 60))  # keep only stronger half-ish
            else:
                cand_score = None
        else:
            cand_score = None

        # candidate prob threshold based on PF regime
        cand_prob = base_prob
        if pf < 0.95:
            cand_prob = min(0.75, base_prob + bad_pf_raise)
        elif pf > 1.05 and avg_r > 0:
            cand_prob = max(0.52, base_prob - good_pf_lower)

        per.setdefault(sym, {})
        per[sym].setdefault(side, {})

        old_score = per[sym][side].get("score_threshold", m.get("score_threshold", 45))
        old_prob = per[sym][side].get("prob_threshold", m.get("prob_threshold", base_prob))

        if cand_score is None:
            new_score = int(old_score)
        else:
            new_score = int(round(_ema_update(float(old_score), float(cand_score), alpha)))

        new_prob = float(_ema_update(float(old_prob), float(cand_prob), alpha))
        new_prob = max(0.50, min(0.75, new_prob))

        per[sym][side]["score_threshold"] = int(new_score)
        per[sym][side]["prob_threshold"] = float(round(new_prob, 4))

        # keep override >= score+5
        ov = per[sym][side].get("override_score", m.get("override_score", 55))
        per[sym][side]["override_score"] = int(max(int(ov), int(new_score) + 5))

        print(f"  {sym} {side}: trades={len(r)} score_th {old_score}->{new_score} "
              f"(cand={cand_score}) prob_th={new_prob:.2f} pf={pf:.2f} avgR={avg_r:.3f}")

    return cfg

def main():
    cfg = load_cfg()
    df_wfo = load_wfo()

    # --- SL/TP learning ---
    best = pick_best_sl_tp_per_symbol(df_wfo, min_trades=20)
    if best:
        print("\n[SL/TP] Best per-symbol params from WFO:")
        for sym, v in best.items():
            print(f"  {sym}: stop_atr_mult={v['stop_atr_mult']:.2f} rr={v['rr']:.2f} "
                  f"(trades={v['trades']} pf={v['pf']:.2f} avgR={v['avg_r']:.3f} win={v['win_rate']:.2f})")
        cfg = write_per_symbol_sl_tp(cfg, best, min_stop_atr_mult_default=0.8)
        print("[SL/TP] Updated trade.per_symbol in config (in-memory).")
    else:
        print("[SL/TP] No per-symbol SL/TP learned.")

    # --- Side threshold learning (smoothed) ---
    cfg.setdefault("model", {}).setdefault("threshold_learning", {
        "enabled": True,
        "min_trades": 120,
        "alpha": 0.15,
        "bad_pf_raise_prob": 0.05,
        "good_pf_lower_prob": 0.02,
    })
    cfg = learn_side_thresholds_smoothed(cfg, df_wfo)

    save_cfg(cfg)
    print("\n[CFG] Saved updated config.yaml (SL/TP + side-aware thresholds).")

    # --- Filter training ---
    symbols = list((cfg.get("symbols") or {}).keys())
    if not symbols:
        symbols = sorted(df_wfo["symbol"].unique().tolist())

    for sym in symbols:
        for side in ("long", "short"):
            ds = build_dataset_for_symbol(df_wfo, sym, side, max_time_diff_min=20)
            train_filter_model(sym, side, ds)

    print("Done. WFO filter models saved in ./models")

if __name__ == "__main__":
    main()
