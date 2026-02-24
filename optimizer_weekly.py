import os
import yaml
import pandas as pd
import numpy as np

"""Weekly optimizer

Reads logs/paper_ledger.csv (closed trades) and produces models/optimizer_params.yaml.

Tightened vs prior version:
- Requires a minimum number of closed trades overall and per candidate parameter set.
- Uses a shrinkage (Bayesian) estimate for mean R to reduce overfitting.
- Penalizes volatility and max drawdown more strongly.
- Only writes new params when the best candidate beats the current/default params
  by a configurable improvement margin.
- Clamps TP fractions and RR multiples to safe ranges.

This optimizer does NOT change symbol enablement; it only suggests TP stage params.
"""

LEDGER_PATH = os.path.join("logs", "paper_ledger.csv")
OUT_PATH = os.path.join("models", "optimizer_params.yaml")


def load_cfg(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def save_yaml(path: str, obj: dict):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False)


def max_drawdown(equity: np.ndarray) -> float:
    if equity.size == 0:
        return 0.0
    peak = np.maximum.accumulate(equity)
    dd = equity - peak
    return float(dd.min())


def _to_num(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")


def _profit_factor(r: np.ndarray) -> float:
    r = r[np.isfinite(r)]
    if r.size == 0:
        return 0.0
    pos = r[r > 0].sum()
    neg = -r[r < 0].sum()
    if neg <= 1e-12:
        return float("inf") if pos > 0 else 0.0
    return float(pos / neg)


def objective(r_series: pd.Series, *, shrink_k: float, std_w: float, mdd_w: float, pf_w: float) -> float:
    """Risk-adjusted objective to maximize.

    We optimize for higher mean R, higher PF, lower volatility, lower MDD.
    Mean R is shrinkage-estimated: (sum_r)/(n + k)

    Larger is better.
    """
    r = _to_num(r_series).dropna()
    if len(r) < 2:
        return -1e12

    r_np = r.to_numpy(dtype=float)
    n = float(len(r_np))

    # shrinkage mean: prior mean=0R with strength k
    mu_shrunk = float(r_np.sum() / (n + float(shrink_k)))

    sd = float(np.std(r_np, ddof=1)) if len(r_np) > 1 else 0.0

    eq = np.cumsum(r_np)
    mdd = -max_drawdown(eq)  # positive

    pf = _profit_factor(r_np)
    pf_term = 0.0 if not np.isfinite(pf) else np.log(max(1e-6, pf))

    return float(mu_shrunk - std_w * sd - mdd_w * mdd + pf_w * pf_term)


def rr_from_levels(row: pd.Series, level_col: str) -> float:
    try:
        entry = float(row["entry"])
        stop0 = float(row["stop0"])
        lvl = float(row[level_col])
    except Exception:
        return np.nan

    d = abs(entry - stop0)
    if d <= 0 or not np.isfinite(d) or not np.isfinite(lvl):
        return np.nan
    return float(abs(lvl - entry) / d)


def clamp_fracs(fracs, *, min_frac=0.05, max_frac=0.90) -> list:
    out = [float(f) for f in fracs]
    out = [min(max_frac, max(min_frac, f)) for f in out]
    s = sum(out)
    if s <= 0:
        return [0.5, 0.25, 0.25]
    return [float(f / s) for f in out]


def clamp_rrs(rrs, *, min_rr=0.25, max_rr=5.0) -> list:
    out = []
    for r in rrs:
        try:
            x = float(r)
        except Exception:
            x = np.nan
        if not np.isfinite(x):
            out.append(np.nan)
        else:
            out.append(float(min(max_rr, max(min_rr, x))))
    return out


def _get_default_tp_from_cfg(cfg: dict, sym: str):
    trade = (cfg.get("trade", {}) or {})
    per = (trade.get("per_symbol", {}) or {}).get(sym, {}) or {}

    stages = per.get("tp_stages", trade.get("tp_stages", None))
    if not isinstance(stages, dict):
        return None

    fracs = stages.get("fractions")
    rrs = stages.get("rr_multiples")
    if not (isinstance(fracs, (list, tuple)) and isinstance(rrs, (list, tuple))):
        return None
    if len(fracs) != 3 or len(rrs) != 3:
        return None
    return {
        "fractions": clamp_fracs(fracs),
        "rr_multiples": clamp_rrs(rrs),
    }


def main():
    cfg = load_cfg("config.yaml")
    opt_cfg = (cfg.get("optimizer", {}) or {})

    if not bool(opt_cfg.get("enabled", True)):
        print("optimizer disabled in config.yaml (optimizer.enabled=false)")
        return

    lookback_days = int(opt_cfg.get("lookback_days", 30))

    # Tightening knobs (safe defaults)
    min_closed_total = int(opt_cfg.get("min_closed_trades_total", 20))
    min_trades_per_candidate = int(opt_cfg.get("min_trades_per_candidate", 6))
    min_improvement = float(opt_cfg.get("min_improvement", 0.03))  # objective delta

    shrink_k = float(opt_cfg.get("shrinkage_k", 10.0))
    std_w = float(opt_cfg.get("std_weight", 0.60))
    mdd_w = float(opt_cfg.get("mdd_weight", 0.20))
    pf_w = float(opt_cfg.get("pf_weight", 0.10))

    # safety bounds
    frac_min = float(opt_cfg.get("frac_min", 0.05))
    frac_max = float(opt_cfg.get("frac_max", 0.90))
    rr_min = float(opt_cfg.get("rr_min", 0.25))
    rr_max = float(opt_cfg.get("rr_max", 5.0))

    if not os.path.exists(LEDGER_PATH):
        print("No paper ledger found.")
        return

    df = pd.read_csv(LEDGER_PATH)
    if df.empty:
        print("Paper ledger is empty.")
        return

    if "status" in df.columns:
        df["status"] = df["status"].astype(str).str.lower()
        df = df[df["status"] == "closed"].copy()

    if df.empty:
        print("No closed trades yet; nothing to optimize.")
        return

    if "time_close" in df.columns:
        df["time_close"] = pd.to_datetime(df["time_close"], utc=True, errors="coerce")
        cutoff = pd.Timestamp.utcnow() - pd.Timedelta(days=lookback_days)
        df = df[df["time_close"].notna() & (df["time_close"] >= cutoff)].copy()

    if df.empty:
        print("No closed trades within lookback window; nothing to optimize.")
        return

    if len(df) < min_closed_total:
        print(f"Not enough closed trades to optimize safely (have {len(df)}, need {min_closed_total}).")
        return

    # Ensure required columns exist
    required = [
        "symbol", "realized_r",
        "tp1_frac", "tp2_frac", "tp3_frac",
        "tp1_level", "tp2_level", "tp3_level",
        "entry", "stop0",
    ]
    for c in required:
        if c not in df.columns:
            df[c] = np.nan

    df["symbol"] = df["symbol"].astype(str)

    # compute RRs from levels (more stable than saved rr columns if schema changes)
    for c in ["tp1_level", "tp2_level", "tp3_level"]:
        rr_col = c.replace("_level", "_rr")
        df[rr_col] = df.apply(lambda r: rr_from_levels(r, c), axis=1)

    # normalize / round candidate keys
    for col in ["tp1_frac", "tp2_frac", "tp3_frac"]:
        df[col] = _to_num(df[col]).round(3)
    for col in ["tp1_rr", "tp2_rr", "tp3_rr"]:
        df[col] = _to_num(df[col]).round(2)

    out = {"generated_utc": str(pd.Timestamp.utcnow()), "per_symbol": {}}

    for sym, g in df.groupby("symbol"):
        g = g.copy()

        # candidate key
        key_cols = ["tp1_frac", "tp2_frac", "tp3_frac", "tp1_rr", "tp2_rr", "tp3_rr"]
        # drop rows with missing key parts
        g = g.dropna(subset=key_cols + ["realized_r"], how="any")
        if g.empty:
            continue

        # clamp candidates (safety)
        def _clamp_row(row):
            fr = clamp_fracs([row["tp1_frac"], row["tp2_frac"], row["tp3_frac"]], min_frac=frac_min, max_frac=frac_max)
            rr = clamp_rrs([row["tp1_rr"], row["tp2_rr"], row["tp3_rr"]], min_rr=rr_min, max_rr=rr_max)
            return pd.Series({
                "tp1_frac": round(fr[0], 3), "tp2_frac": round(fr[1], 3), "tp3_frac": round(fr[2], 3),
                "tp1_rr": round(rr[0], 2), "tp2_rr": round(rr[1], 2), "tp3_rr": round(rr[2], 2),
            })

        g[key_cols] = g.apply(_clamp_row, axis=1)

        # current/default params baseline
        baseline = _get_default_tp_from_cfg(cfg, sym)
        baseline_score = None
        if baseline is not None:
            b_fr = [round(x, 3) for x in baseline["fractions"]]
            b_rr = [round(x, 2) for x in baseline["rr_multiples"]]
            mask = (
                (g["tp1_frac"] == b_fr[0]) & (g["tp2_frac"] == b_fr[1]) & (g["tp3_frac"] == b_fr[2]) &
                (g["tp1_rr"] == b_rr[0]) & (g["tp2_rr"] == b_rr[1]) & (g["tp3_rr"] == b_rr[2])
            )
            gg = g.loc[mask]
            if len(gg) >= min_trades_per_candidate:
                baseline_score = objective(gg["realized_r"], shrink_k=shrink_k, std_w=std_w, mdd_w=mdd_w, pf_w=pf_w)

        best_key = None
        best_score = -1e18
        best_n = 0
        best_avg = 0.0
        best_pf = 0.0

        for key, gg in g.groupby(key_cols, dropna=False):
            if len(gg) < min_trades_per_candidate:
                continue
            score = objective(gg["realized_r"], shrink_k=shrink_k, std_w=std_w, mdd_w=mdd_w, pf_w=pf_w)
            if score > best_score:
                rvals = _to_num(gg["realized_r"]).dropna().to_numpy(dtype=float)
                best_score = score
                best_key = key
                best_n = int(len(gg))
                best_avg = float(np.mean(rvals)) if rvals.size else 0.0
                best_pf = _profit_factor(rvals)

        if best_key is None:
            # Not enough per-setting trades to do anything safe
            continue

        # improvement gate
        if baseline_score is not None and (best_score < baseline_score + min_improvement):
            print(f"{sym}: best candidate improves baseline by < {min_improvement:.3f}; keeping baseline")
            continue

        tp1f, tp2f, tp3f, tp1rr, tp2rr, tp3rr = best_key
        out["per_symbol"][sym] = {
            "tp_stages": {
                "fractions": [float(tp1f), float(tp2f), float(tp3f)],
                "rr_multiples": [float(tp1rr), float(tp2rr), float(tp3rr)],
            },
            "score": float(best_score),
            "n_trades": int(best_n),
            "avg_R": float(best_avg),
            "profit_factor": float(best_pf) if np.isfinite(best_pf) else None,
            "baseline_score": None if baseline_score is None else float(baseline_score),
        }

    if not out["per_symbol"]:
        print("No symbols met minimum candidate-trade requirements; nothing written.")
        return

    save_yaml(OUT_PATH, out)
    print(f"Wrote optimizer params -> {OUT_PATH}")
    print(yaml.safe_dump(out, sort_keys=False))


if __name__ == "__main__":
    main()
