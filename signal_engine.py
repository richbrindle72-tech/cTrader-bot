import os
import json
import math
from typing import Optional, Tuple, Dict, List

import numpy as np
import pandas as pd
import yaml
import joblib


# ----------------------------
# Model inversion auto-detect (cache)
# ----------------------------
_FLIP_CACHE = {}        # (sym, side) -> bool
_FLIP_PRINTED = set()   # (sym, side) -> printed once


# ----------------------------
# Optimizer params (weekly) loader
# ----------------------------
_OPT_PARAMS_CACHE = None  # loaded dict or None
_OPT_PARAMS_MTIME = None  # float mtime


def load_optimizer_params(path: str = os.path.join("models", "optimizer_params.yaml")) -> dict:
    """Load weekly-optimized parameters if present. Cached + auto-reloads on file change."""
    global _OPT_PARAMS_CACHE, _OPT_PARAMS_MTIME
    try:
        if not os.path.exists(path):
            _OPT_PARAMS_CACHE, _OPT_PARAMS_MTIME = None, None
            return {}
        mtime = os.path.getmtime(path)
        if _OPT_PARAMS_CACHE is not None and _OPT_PARAMS_MTIME == mtime:
            return _OPT_PARAMS_CACHE or {}
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        _OPT_PARAMS_CACHE, _OPT_PARAMS_MTIME = data, mtime
        return data
    except Exception as e:
        print(f"[WARN] Failed loading optimizer params {path}: {e}")
        _OPT_PARAMS_CACHE, _OPT_PARAMS_MTIME = None, None
        return {}


def get_optimizer_tp_stages(cfg: dict, sym: str) -> Optional[dict]:
    """Return optimizer tp_stages override for symbol if enabled and present."""
    trade_cfg = (cfg.get("trade", {}) or {})
    tp_cfg = (trade_cfg.get("tp_stages", {}) or {})

    # If user explicitly disables optimizer usage, do nothing
    use_opt = tp_cfg.get("use_optimizer_params", None)
    if use_opt is False:
        return None

    params = load_optimizer_params()
    ps = (params.get("per_symbol", {}) or {}).get(sym, {}) or {}
    opt_tp = ps.get("tp_stages", None)
    if isinstance(opt_tp, dict) and opt_tp:
        return opt_tp

    # Also allow flat keys under per_symbol: tp_rr_multiples / tp_fractions
    rr = ps.get("tp_rr_multiples", None)
    fr = ps.get("tp_fractions", None)
    if isinstance(rr, (list, tuple)) and isinstance(fr, (list, tuple)) and rr and fr:
        return {"rr_multiples": list(rr), "fractions": list(fr)}

    return None


# ----------------------------
# Config / I/O
# ----------------------------
def load_cfg(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_dirs():
    os.makedirs("logs", exist_ok=True)
    os.makedirs("models", exist_ok=True)


# ----------------------------
# Side-aware config merge
# ----------------------------
def get_effective_side_cfg(cfg: dict, sym: str, side: str) -> dict:
    """
    Merge config in this order:
      1) model global defaults
      2) model.per_symbol[sym] (top level)
      3) model.per_symbol[sym][side] (side overrides)
    Returns a flat dict of the effective settings for this sym/side.
    """
    m = (cfg.get("model", {}) or {})

    out = {
        "enabled": True,
        "score_threshold": int(m.get("score_threshold", 45)),
        "prob_threshold": float(m.get("prob_threshold", 0.65)),
        "override_score": int(m.get("override_score", 55)),
        "min_override_prob": float(m.get("min_override_prob", 0.55)),
        "pwin_threshold": float(m.get("pwin_threshold", 0.55)),
        "pwin_gate_enabled": bool(m.get("pwin_gate_enabled", False)),
        "min_filter_samples_for_gate": int(m.get("min_filter_samples_for_gate", 150)),
    }

    ps = (m.get("per_symbol", {}) or {}).get(sym, {}) or {}

    # allow top-level enable flags too
    if "enabled_long" in ps and side == "long":
        out["enabled"] = bool(ps.get("enabled_long", True))
    if "enabled_short" in ps and side == "short":
        out["enabled"] = bool(ps.get("enabled_short", True))
    if "enabled" in ps:
        out["enabled"] = bool(ps.get("enabled", True))

    # top level overrides (applies to both sides)
    for k in (
        "score_threshold",
        "prob_threshold",
        "override_score",
        "min_override_prob",
        "pwin_threshold",
        "pwin_gate_enabled",
        "min_filter_samples_for_gate",
    ):
        if k in ps and isinstance(ps.get(k), (int, float, bool)):
            out[k] = ps[k]

    # side overrides
    side_ps = ps.get(side, {}) if isinstance(ps.get(side), dict) else {}
    if isinstance(side_ps, dict) and side_ps:
        if "enabled" in side_ps:
            out["enabled"] = bool(side_ps.get("enabled", True))
        for k in (
            "score_threshold",
            "prob_threshold",
            "override_score",
            "min_override_prob",
            "pwin_threshold",
            "pwin_gate_enabled",
            "min_filter_samples_for_gate",
        ):
            if k in side_ps and isinstance(side_ps.get(k), (int, float, bool)):
                out[k] = side_ps[k]

    # keep override >= score (at least +5)
    out["override_score"] = int(max(int(out["override_score"]), int(out["score_threshold"]) + 5))
    return out


# ----------------------------
# Probability helpers
# ----------------------------
def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    else:
        z = math.exp(x)
        return z / (1.0 + z)


def _clamp01(p: float) -> float:
    return max(0.01, min(0.99, float(p)))


def _logit(p: float) -> float:
    p = _clamp01(p)
    return math.log(p / (1.0 - p))


def apply_temperature(p: float, T: float) -> float:
    """
    Temperature scaling on probability:
      p' = sigmoid(logit(p) / T)
    T > 1 softens (less extreme), T < 1 sharpens.
    """
    try:
        T = float(T)
    except Exception:
        T = 1.0

    if not np.isfinite(T) or T <= 0:
        return _clamp01(p)
    if abs(T - 1.0) < 1e-9:
        return _clamp01(p)

    try:
        z = _logit(float(p)) / T
        return _clamp01(_sigmoid(z))
    except Exception:
        return _clamp01(p)


# ----------------------------
# ML model loading + proba
# ----------------------------
def _safe_joblib_load(path: str):
    """
    Safe loader that avoids hard crashes on PermissionError / transient locks.
    If load fails, returns None.
    """
    try:
        return joblib.load(path)
    except PermissionError as e:
        print(f"[WARN] PermissionError loading {path}: {e}")
        return None
    except Exception as e:
        print(f"[WARN] Failed loading {path}: {e}")
        return None


def filter_probability(sym: str, side: str, feat_row: pd.Series) -> Tuple[Optional[float], int]:
    """
    Returns (p_win, n_samples).
    If no filter model exists, returns (None, 0).
    Applies saved filter flip if pack["flip"] is True.
    """
    path = os.path.join("models", f"{sym}_{side}_filter.joblib")
    if not os.path.exists(path):
        return None, 0

    pack = _safe_joblib_load(path)
    if pack is None or not isinstance(pack, dict):
        return None, 0

    feats = pack.get("features")
    scaler = pack.get("scaler")
    clf = pack.get("clf")
    n_samples = int(pack.get("n_samples", 0) or 0)
    flip = bool(pack.get("flip", False))

    if feats is None or scaler is None or clf is None:
        return None, n_samples

    X = feat_row.reindex(feats)
    X = pd.to_numeric(X, errors="coerce").fillna(0.0).values.reshape(1, -1)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    try:
        Xs = scaler.transform(X)
    except Exception as e:
        print(f"[WARN] Filter scaler.transform failed for {sym} {side}: {e}")
        return None, n_samples

    def prob_of_class1(proba_row):
        if hasattr(clf, "classes_") and clf.classes_ is not None:
            classes = list(clf.classes_)
            if 1 in classes:
                return float(proba_row[classes.index(1)])
        return float(proba_row[-1])

    if hasattr(clf, "predict_proba"):
        p = prob_of_class1(clf.predict_proba(Xs)[0])
    elif hasattr(clf, "decision_function"):
        s = float(clf.decision_function(Xs)[0])
        p = _sigmoid(s)
        if hasattr(clf, "classes_") and clf.classes_ is not None:
            classes = list(clf.classes_)
            if len(classes) == 2 and classes[1] != 1:
                p = 1.0 - p
    else:
        return None, n_samples

    p = _clamp01(float(p))
    if flip:
        p = 1.0 - p

    return _clamp01(p), n_samples


def load_model(sym: str, side: str):
    fname = os.path.join("models", f"{sym}_{side}.joblib")
    if not os.path.exists(fname):
        return None
    return _safe_joblib_load(fname)


def _model_probability_raw(sym: str, side: str, feat_row: pd.Series) -> Optional[float]:
    pack = load_model(sym, side)
    if pack is None or not isinstance(pack, dict):
        return None

    feats = pack.get("features")
    scaler = pack.get("scaler")
    clf = pack.get("clf")
    if feats is None or scaler is None or clf is None:
        return None

    X = feat_row.reindex(feats)
    X = pd.to_numeric(X, errors="coerce").fillna(0.0).values.reshape(1, -1)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    try:
        Xs = scaler.transform(X)
    except Exception as e:
        print(f"[WARN] Model scaler.transform failed for {sym} {side}: {e}")
        return None

    def prob_of_class1_from_proba(proba_row):
        if hasattr(clf, "classes_") and clf.classes_ is not None:
            classes = list(clf.classes_)
            if 1 in classes:
                return float(proba_row[classes.index(1)])
        return float(proba_row[-1])

    if hasattr(clf, "predict_proba"):
        p = prob_of_class1_from_proba(clf.predict_proba(Xs)[0])
        return _clamp01(p)

    if hasattr(clf, "decision_function"):
        s = float(clf.decision_function(Xs)[0])
        return _clamp01(_sigmoid(s))

    return None


def _should_flip_model(sym: str, side: str, N: int = 400) -> bool:
    """
    Use recent labeled data to test whether model probability is inverted.
    Flip only if inverted by a meaningful margin, and enough samples per class.
    Cached per (sym, side).
    """
    key = (sym, side)
    if key in _FLIP_CACHE:
        return bool(_FLIP_CACHE[key])

    labeled_path = os.path.join("labeled_out", f"{sym}_M15_labeled.csv")
    feat_path = os.path.join("features_out", f"{sym}_M15_features.csv")
    label_col = "y_long" if side == "long" else "y_short"

    if not (os.path.exists(labeled_path) and os.path.exists(feat_path)):
        _FLIP_CACHE[key] = False
        return False

    try:
        df_lab = pd.read_csv(labeled_path)
        if label_col not in df_lab.columns:
            _FLIP_CACHE[key] = False
            return False

        y = pd.to_numeric(df_lab[label_col], errors="coerce")
        mask = y.notna()
        if not mask.any():
            _FLIP_CACHE[key] = False
            return False

        y = y.loc[mask].astype(int).values
        feat = pd.read_csv(feat_path)

        n = min(len(y), len(feat), int(N))
        if n < 80:
            _FLIP_CACHE[key] = False
            return False

        y = y[-n:]
        feat = feat.tail(n).reset_index(drop=True)

        probs = np.array([(_model_probability_raw(sym, side, feat.iloc[i]) or 0.5) for i in range(n)], dtype=float)

        c1 = int((y == 1).sum())
        c0 = int((y == 0).sum())
        if c1 < 50 or c0 < 50:
            _FLIP_CACHE[key] = False
            return False

        m1 = float(probs[y == 1].mean())
        m0 = float(probs[y == 0].mean())

        flip = bool((m0 - m1) > 0.05)  # 5pp margin
        _FLIP_CACHE[key] = flip
        return flip

    except Exception:
        _FLIP_CACHE[key] = False
        return False


def model_probability(sym: str, side: str, feat_row: pd.Series, cfg: dict) -> Optional[float]:
    """
    Raw model probability with:
      - optional auto_flip
      - optional temperature scaling (cfg['model']['prob_temperature'])
    """
    p = _model_probability_raw(sym, side, feat_row)
    if p is None:
        return None

    mcfg = (cfg.get("model", {}) or {})
    auto_flip = bool(mcfg.get("auto_flip", True))
    T = float(mcfg.get("prob_temperature", 1.0) or 1.0)

    if auto_flip and _should_flip_model(sym, side):
        p = 1.0 - float(p)
        key = (sym, side)
        if key not in _FLIP_PRINTED:
            print(f"[FLIP] {sym} {side} -> using 1-p")
            _FLIP_PRINTED.add(key)

    p = apply_temperature(float(p), T)
    return _clamp01(p)


# ----------------------------
# Pro-gate helpers
# ----------------------------
def expected_r(p: float, rr: float) -> float:
    """
    Expected R for 1R stop, RR target:
      E[R] = p*RR - (1-p)*1
    """
    p = _clamp01(p)
    rr = float(rr)
    return float(p * rr - (1.0 - p) * 1.0)


# ----------------------------
# TP stage config + plan builder
# ----------------------------
def _tp_stage_cfg(cfg: dict, sym: str) -> dict:
    """
    Returns effective TP-stage config for a symbol, with merge priority:
      1) trade.tp_stages defaults
      2) trade.per_symbol[sym].tp_stages overrides
      3) models/optimizer_params.yaml per_symbol[sym].tp_stages (if enabled)
    """
    trade_cfg = (cfg.get("trade", {}) or {})

    base = {
        "enabled": True,
        "fractions": [0.50, 0.25, 0.25],
        "rr_multiples": [1.0, 2.0, 3.0],
        "move_sl_to": {"tp1": "be", "tp2": "tp1"},
        "min_trail_atr": 0.0,
        "use_optimizer_params": True,
    }

    base.update(trade_cfg.get("tp_stages", {}) or {})

    per = (trade_cfg.get("per_symbol", {}) or {}).get(sym, {}) or {}
    if isinstance(per.get("tp_stages"), dict):
        base.update(per.get("tp_stages", {}) or {})

    opt_tp = get_optimizer_tp_stages(cfg, sym)
    if opt_tp:
        base.update(opt_tp)

    # sanitize fractions
    fr = base.get("fractions", [0.5, 0.25, 0.25])
    if not isinstance(fr, (list, tuple)) or len(fr) < 1:
        fr = [1.0]
    fr = [float(x) for x in fr[:3]]
    fr = [0.0 if (not np.isfinite(x)) else max(0.0, x) for x in fr]
    s = float(sum(fr)) if fr else 1.0
    if s <= 0:
        fr = [1.0]
        s = 1.0
    fr = [x / s for x in fr]

    # sanitize rr_multiples (increasing, positive)
    rr = base.get("rr_multiples", [1.0, 2.0, 3.0])
    if not isinstance(rr, (list, tuple)) or len(rr) < 1:
        rr = [1.0]
    rr = [float(x) for x in rr[:3]]
    rr = [1.0 if (not np.isfinite(x) or x <= 0) else x for x in rr]
    rr_sorted = sorted(rr)
    rr_fixed = []
    last = 0.0
    for x in rr_sorted:
        if x <= last:
            x = last + 0.01
        rr_fixed.append(float(x))
        last = x

    base["fractions"] = fr
    base["rr_multiples"] = rr_fixed
    base["enabled"] = bool(base.get("enabled", True))

    ms = base.get("move_sl_to", {"tp1": "be", "tp2": "tp1"})
    base["move_sl_to"] = ms if isinstance(ms, dict) else {"tp1": "be", "tp2": "tp1"}

    try:
        base["min_trail_atr"] = float(base.get("min_trail_atr", 0.0) or 0.0)
    except Exception:
        base["min_trail_atr"] = 0.0

    return base


# ----------------------------
# Indicators
# ----------------------------
def ema(s: pd.Series, span: int) -> pd.Series:
    return s.ewm(span=span, adjust=False).mean()


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss.replace(0, np.nan))
    out = 100 - (100 / (1 + rs))
    return out.fillna(50.0)


def atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    tr = pd.concat(
        [(high - low), (high - close.shift(1)).abs(), (low - close.shift(1)).abs()],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period).mean()


def macd_hist(close: pd.Series, fast=12, slow=26, signal=9) -> pd.Series:
    macd = ema(close, fast) - ema(close, slow)
    sig = ema(macd, signal)
    return macd - sig


def stochastic(df: pd.DataFrame, k=14, d=3):
    low_min = df["low"].rolling(k).min()
    high_max = df["high"].rolling(k).max()
    k_line = 100 * (df["close"] - low_min) / (high_max - low_min).replace(0, np.nan)
    d_line = k_line.rolling(d).mean()
    return k_line.fillna(50.0), d_line.fillna(50.0)


def williams_r(df: pd.DataFrame, period=14) -> pd.Series:
    low_min = df["low"].rolling(period).min()
    high_max = df["high"].rolling(period).max()
    wr = -100 * (high_max - df["close"]) / (high_max - low_min).replace(0, np.nan)
    return wr.fillna(-50.0)


def vwap(df: pd.DataFrame) -> pd.Series:
    d = df.copy()
    d["time"] = pd.to_datetime(d["time"], utc=True, errors="coerce")
    tp = (d["high"] + d["low"] + d["close"]) / 3.0
    vol = d["volume"].astype(float).fillna(0.0)

    day = d["time"].dt.floor("D")
    cum_v = vol.groupby(day).cumsum().replace(0, np.nan)
    cum_tpv = (tp * vol).groupby(day).cumsum()
    out = (cum_tpv / cum_v)
    return out.fillna(d["close"])


# ----------------------------
# Volume profile proxy HVN/LVN
# ----------------------------
def hvn_lvn_price(df: pd.DataFrame, lookback: int = 200, bins: int = 24):
    lookback = int(max(50, min(int(lookback), len(df))))
    bins = int(max(6, min(int(bins), 200)))

    sub = df.iloc[-lookback:].copy()
    px = sub["close"].astype(float).values
    vol = sub["volume"].astype(float).fillna(0.0).values

    pmin, pmax = float(np.min(px)), float(np.max(px))
    if pmax <= pmin:
        return float(px[-1]), float(px[-1])

    edges = np.linspace(pmin, pmax, bins + 1)
    idx = np.clip(np.digitize(px, edges) - 1, 0, bins - 1)

    hist = np.zeros(bins, dtype=float)
    for i, b in enumerate(idx):
        hist[b] += vol[i]

    hvn_bin = int(np.argmax(hist))
    lvn_bin = int(np.argmin(hist))

    hvn = float((edges[hvn_bin] + edges[hvn_bin + 1]) / 2.0)
    lvn = float((edges[lvn_bin] + edges[lvn_bin + 1]) / 2.0)
    return hvn, lvn


# ----------------------------
# Helpers
# ----------------------------
INDEX_SET = {"SP500", "NAS100", "DAX30", "UK100"}


def in_session(ts_utc: pd.Timestamp):
    h = ts_utc.hour
    if 7 <= h <= 16:
        return "london"
    if 13 <= h <= 22:
        return "newyork"
    return "off"


def rejection_candle(df: pd.DataFrame, side: str) -> bool:
    c = df.iloc[-1]
    o, h, l, cl = float(c["open"]), float(c["high"]), float(c["low"]), float(c["close"])
    body = abs(cl - o) or 1e-9
    upper_wick = h - max(o, cl)
    lower_wick = min(o, cl) - l

    if side == "long":
        return (lower_wick / body) >= 1.2 and cl > o
    else:
        return (upper_wick / body) >= 1.2 and cl < o


def _count_open_positions_from_paper_ledger(path: str = os.path.join("logs", "paper_ledger.csv")) -> int:
    try:
        if not os.path.exists(path):
            return 0
        df = pd.read_csv(path)
        if df.empty or "status" not in df.columns:
            return 0
        status = df["status"].astype(str).str.lower()
        return int((status == "open").sum())
    except Exception:
        return 0


# ----------------------------
# Risk / Plan
# ----------------------------
def position_sizing(entry: float, stop: float, cfg: dict):
    risk_cfg = (cfg.get("risk", {}) or {})

    equity = float(risk_cfg.get("equity", 100000))
    risk_per_trade = float(risk_cfg.get("risk_per_trade", 0.0025))
    max_notional_frac = float(risk_cfg.get("max_notional_frac", 0.20))

    runtime_cfg = (cfg.get("runtime", {}) or {})
    open_positions = runtime_cfg.get("open_positions", risk_cfg.get("open_positions", 0))
    try:
        open_positions = int(open_positions)
    except Exception:
        open_positions = 0

    decay_map = risk_cfg.get("risk_decay_by_open_positions", None)

    if isinstance(decay_map, dict) and decay_map:
        try:
            decay = float(decay_map.get(str(open_positions), decay_map.get(open_positions, 0.4)))
        except Exception:
            decay = 0.4
    else:
        if open_positions <= 1:
            decay = 1.0
        elif open_positions == 2:
            decay = 0.7
        elif open_positions == 3:
            decay = 0.5
        else:
            decay = 0.4

    decay = max(0.05, min(1.0, float(decay)))

    risk_dollars = equity * risk_per_trade * decay
    stop_dist = abs(float(entry) - float(stop))
    notional_cap = equity * max_notional_frac

    return {
        "risk_dollars": float(round(risk_dollars, 2)),
        "stop_distance": float(stop_dist),
        "notional_cap": float(round(notional_cap, 2)),
        "open_positions": int(open_positions),
        "risk_decay": float(round(decay, 4)),
    }


def build_plan(sym: str, side: str, price: float, atr_last: float, cfg: dict):
    """
    Plan RR priority:
      1) trade.force_rr (global hard override)
      2) trade.per_symbol[sym].rr
      3) trade.rr (global default)
    """
    trade_cfg = (cfg.get("trade", {}) or {})
    per = (trade_cfg.get("per_symbol", {}) or {}).get(sym, {}) or {}

    force_rr = trade_cfg.get("force_rr", None)
    if force_rr is not None:
        rr = float(force_rr)
    else:
        rr = float(per.get("rr", trade_cfg.get("rr", 1.2)))

    stop_atr = float(per.get("stop_atr_mult", trade_cfg.get("stop_atr_mult", 1.25)))
    min_stop_atr = float(per.get("min_stop_atr_mult", trade_cfg.get("min_stop_atr_mult", 0.8)))

    price = float(price)
    atr_last = float(atr_last) if atr_last is not None else 0.0
    if atr_last <= 0 or np.isnan(atr_last):
        atr_last = max(1e-6, price * 0.001)

    stop_dist = max(stop_atr * atr_last, min_stop_atr * atr_last)

    if side == "long":
        stop0 = price - stop_dist
        target = price + rr * stop_dist
    else:
        stop0 = price + stop_dist
        target = price - rr * stop_dist

    # TP stage levels use RR multiples * stop_dist
    tp_cfg = _tp_stage_cfg(cfg, sym)
    fracs = tp_cfg["fractions"]
    rr_mults = tp_cfg["rr_multiples"]

    if side == "long":
        tp1 = price + rr_mults[0] * stop_dist
        tp2 = price + rr_mults[1] * stop_dist
        tp3 = price + rr_mults[2] * stop_dist
    else:
        tp1 = price - rr_mults[0] * stop_dist
        tp2 = price - rr_mults[1] * stop_dist
        tp3 = price - rr_mults[2] * stop_dist

    return {
        "entry": float(price),
        "stop0": float(stop0),
        "stop": float(stop0),
        "target": float(target),
        "rr": float(rr),
        "tp1_level": float(tp1),
        "tp2_level": float(tp2),
        "tp3_level": float(tp3),
        "tp_fracs": [float(fracs[0]), float(fracs[1]), float(fracs[2])],
        "tp_rr_multiples": [float(rr_mults[0]), float(rr_mults[1]), float(rr_mults[2])],
    }


# ----------------------------
# Confluence score
# ----------------------------
def confluence_score(sym: str, df: pd.DataFrame, cfg: dict):
    close = df["close"].astype(float)
    ts = pd.to_datetime(df.iloc[-1]["time"], utc=True)

    e20 = ema(close, 20)
    e50 = ema(close, 50)
    e200 = ema(close, 200)

    r = rsi(close, 14)
    mh = macd_hist(close)
    k_line, d_line = stochastic(df)
    wr = williams_r(df)
    a = atr(df, 14)
    vw = vwap(df)

    vp = cfg.get("volume_profile", {}) or {}
    vp_bins_cfg = vp.get("bins", 24)
    vp_bins = vp_bins_cfg.get(sym, 24) if isinstance(vp_bins_cfg, dict) else vp_bins_cfg

    try:
        vp_lookback = int(vp.get("lookback", 400))
    except Exception:
        vp_lookback = 400
    try:
        vp_bins = int(vp_bins)
    except Exception:
        vp_bins = 24

    hvn, lvn = hvn_lvn_price(df, lookback=vp_lookback, bins=vp_bins)

    px = float(close.iloc[-1])
    atr_last = float(a.iloc[-1]) if not np.isnan(a.iloc[-1]) else 0.0
    vwap_last = float(vw.iloc[-1])
    rsi_last = float(r.iloc[-1])

    trend_day = False
    if atr_last > 0 and np.isfinite(atr_last):
        trend_day = abs(px - vwap_last) >= (3.0 * atr_last)

    def near_level(level: float, mult: float = 0.70):
        if atr_last <= 0:
            return abs(px - level) <= (px * 0.001)

        is_index = sym in INDEX_SET
        band = atr_last * (3.5 if is_index else mult)
        if is_index:
            band = max(band, 40.0)
        return abs(px - level) <= band

    near_vwap = near_level(vwap_last, mult=0.70)
    near_nodes = near_level(hvn, mult=0.70) or near_level(lvn, mult=0.70)

    ema20_last = float(e20.iloc[-1])
    ema50_last = float(e50.iloc[-1])
    near_ema = near_level(ema20_last, mult=0.70) or near_level(ema50_last, mult=0.70)

    if sym in INDEX_SET:
        print(
            f"{sym} dist_to_vwap={abs(px - vwap_last):.2f} "
            f"dist_to_ema20={abs(px - ema20_last):.2f} "
            f"dist_to_ema50={abs(px - ema50_last):.2f} ATR={atr_last:.2f}"
        )

    L = 0
    S = 0
    rl = []
    rs = []

    if e20.iloc[-1] > e50.iloc[-1] > e200.iloc[-1]:
        L += 30
        rl.append("EMA bull stack")
    if e20.iloc[-1] < e50.iloc[-1] < e200.iloc[-1]:
        S += 30
        rs.append("EMA bear stack")

    if near_ema:
        if e20.iloc[-1] > e50.iloc[-1]:
            L += 10
            rl.append("Near EMA pullback")
        if e20.iloc[-1] < e50.iloc[-1]:
            S += 10
            rs.append("Near EMA pullback")

    if mh.iloc[-1] > 0:
        L += 10
        rl.append("MACD hist > 0")
    if mh.iloc[-1] < 0:
        S += 10
        rs.append("MACD hist < 0")

    if r.iloc[-1] < 35 or (k_line.iloc[-1] < 25) or (wr.iloc[-1] < -80):
        L += 12
        rl.append("OS (RSI/Stoch/W%R)")
    if r.iloc[-1] > 65 or (k_line.iloc[-1] > 75) or (wr.iloc[-1] > -20):
        S += 12
        rs.append("OB (RSI/Stoch/W%R)")

    if near_vwap:
        if px >= vwap_last:
            L += 15
            rl.append("Near session VWAP")
        else:
            S += 15
            rs.append("Near session VWAP")

    if near_nodes:
        L += 10
        S += 10
        rl.append("Near HVN/LVN")
        rs.append("Near HVN/LVN")

    if rejection_candle(df, "long"):
        L += 15
        rl.append("Bull rejection candle")
    if rejection_candle(df, "short"):
        S += 15
        rs.append("Bear rejection candle")

    sess = in_session(ts)
    if sess in ("london", "newyork"):
        L += 6
        S += 6
        rl.append(f"Session={sess}")
        rs.append(f"Session={sess}")

    if L >= 55:
        L += 10
        rl.append("Synergy boost")
    if S >= 55:
        S += 10
        rs.append("Synergy boost")

    return {
        "ts": ts,
        "price": px,
        "atr": atr_last,
        "trend_day": bool(trend_day),
        "vwap": vwap_last,
        "hvn": hvn,
        "lvn": lvn,
        "near_vwap": bool(near_vwap),
        "near_nodes": bool(near_nodes),
        "near_ema": bool(near_ema),
        "rsi": float(rsi_last),
        "long_score": int(L),
        "short_score": int(S),
        "long_reasons": rl,
        "short_reasons": rs,
        "macd_hist": float(mh.iloc[-1]),
    }


# ----------------------------
# Main signal selection
# ----------------------------
def main():
    ensure_dirs()
    cfg = load_cfg()

    stale_min = int((cfg.get("timeframe", {}) or {}).get("stale_minutes", 240))

    # runtime open positions (paper mode)
    open_now = _count_open_positions_from_paper_ledger()
    cfg.setdefault("runtime", {})
    cfg["runtime"]["open_positions"] = int(open_now)

    print("THRESHOLDS:", "side-aware (see config.yaml model.per_symbol.<sym>.<side>)")
    print(f"Open positions now: {open_now}")

    intents = []

    symbols = list((cfg.get("symbols", {}) or {}).keys()) or ["XAUUSD", "XAGUSD", "UK100", "SP500", "NAS100", "DAX30"]

    mcfg = (cfg.get("model", {}) or {})
    pg = (mcfg.get("pro_gate", {}) or {})
    pro_gate_enabled = bool(pg.get("enabled", True))
    ev_threshold = float(pg.get("ev_threshold", -0.10))

    for sym in symbols:
        fp = os.path.join("data", f"{sym}_M15.csv")
        if not os.path.exists(fp):
            continue

        df = pd.read_csv(fp)
        needed = {"time", "open", "high", "low", "close"}
        if not needed.issubset(set(df.columns)):
            continue

        df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
        df = df.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)

        if "volume" not in df.columns:
            df["volume"] = 1.0
        else:
            df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0.0)

        if len(df) < 220:
            continue

        now = pd.Timestamp.now(tz="UTC")
        last_ts = pd.to_datetime(df.iloc[-1]["time"], utc=True)
        age_min = (now - last_ts).total_seconds() / 60.0
        if age_min > stale_min:
            print(f"{sym} skipped: last bar is stale (age {age_min:.1f} min > {stale_min} min)")
            continue

        print(f"{sym} last_bar={last_ts} age_min={age_min:.1f}")

        info = confluence_score(sym, df, cfg)
        print(
            f"{sym} near_vwap={info['near_vwap']} near_nodes={info['near_nodes']} "
            f"near_ema={info.get('near_ema', False)} rsi={info['rsi']:.1f}"
        )
        print(f"{sym} atr={info['atr']:.5f} price={info['price']:.5f}")
        print(f"{sym} long_score: {info['long_score']} short_score: {info['short_score']}")

        # Choose dominant side
        if info["long_score"] > info["short_score"]:
            chosen_side = "long"
            score = int(info["long_score"])
            reasons = info["long_reasons"]
        elif info["short_score"] > info["long_score"]:
            chosen_side = "short"
            score = int(info["short_score"])
            reasons = info["short_reasons"]
        else:
            print(f"{sym} skipped: tie score (long={info['long_score']} short={info['short_score']})")
            continue

        scfg = get_effective_side_cfg(cfg, sym, chosen_side)
        if not bool(scfg.get("enabled", True)):
            print(f"{sym} {chosen_side.upper()} skipped: disabled in config")
            continue

        score_th = int(scfg.get("score_threshold", 45))
        prob_th = float(scfg.get("prob_threshold", 0.65))
        override_score = int(scfg.get("override_score", 55))
        min_override_prob = float(scfg.get("min_override_prob", 0.55))
        pwin_th = float(scfg.get("pwin_threshold", 0.55))
        pwin_gate_enabled = bool(scfg.get("pwin_gate_enabled", False))
        min_filter_samples = int(scfg.get("min_filter_samples_for_gate", 150))

        # Indices: location required unless trend_day
        if sym in INDEX_SET:
            if not (info["near_vwap"] or info["near_nodes"] or info.get("near_ema", False) or info.get("trend_day", False)):
                print(f"{sym} skipped: index not near VWAP/nodes/EMA and not trend_day")
                continue

        # Load feature row
        feat_path = os.path.join("features_out", f"{sym}_M15_features.csv")
        if not os.path.exists(feat_path):
            print(f"{sym} skipped: no features file")
            continue

        try:
            dff = pd.read_csv(feat_path)
            if "time" in dff.columns:
                dff["time"] = pd.to_datetime(dff["time"], utc=True, errors="coerce")
                dff = dff.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)
            if len(dff) == 0:
                print(f"{sym} skipped: empty features file")
                continue
            feat_row = dff.iloc[-1].apply(lambda x: pd.to_numeric(x, errors="coerce"))
        except Exception as e:
            print(f"{sym} skipped: features read error {e}")
            continue

        # Probabilities
        p_long = model_probability(sym, "long", feat_row, cfg) or 0.50
        p_short = model_probability(sym, "short", feat_row, cfg) or 0.50
        p_model = p_long if chosen_side == "long" else p_short

        # Plan (trade rr used for target) + TP stages
        plan = build_plan(sym, chosen_side, info["price"], info["atr"], cfg)
        rr_plan = float(plan.get("rr", 1.2))

        # Filter probability (used as optional gate)
        p_win, n_filter = filter_probability(sym, chosen_side, feat_row)

        # Gate-only: p_eff is just the model probability
        p_eff = float(p_model)

        pwin_txt = "N/A" if p_win is None else f"{p_win:.2f}"
        print(
            f"{sym} prob_long={p_long:.2f} prob_short={p_short:.2f} | chosen={chosen_side} "
            f"p_model={p_model:.2f} p_win={pwin_txt} n={n_filter} p_eff={p_eff:.2f}"
        )

        # ----------------------------
        # Option A (RR consistency):
        # EV gate uses the SAME RR as the trade plan / target RR.
        # ----------------------------
        rr_ev = rr_plan

        # Pro gate (EV gate)
        if pro_gate_enabled:
            ev = expected_r(p_eff, rr_ev)
            if ev < ev_threshold:
                print(f"{sym} skipped: pro_gate EV {ev:.3f} < {ev_threshold:.3f} (p={p_eff:.2f}, rr={rr_ev:.2f})")
                continue

        # ----------------------------
        # Filter gate (single check, not duplicated)
        # Runs ONLY if enabled AND enough samples.
        # ----------------------------
        if pwin_gate_enabled and (p_win is not None) and (n_filter >= min_filter_samples):
            if float(p_win) < pwin_th:
                print(f"{sym} skipped: FILTER_GATE p_win={p_win:.2f} < {pwin_th:.2f} (n={n_filter}>=min={min_filter_samples})")
                continue

        # Soft prob gate with override
        if p_eff < prob_th:
            if score >= override_score and p_eff >= min_override_prob:
                print(f"{sym} override: p_eff {p_eff:.2f} < {prob_th:.2f} but score {score} >= {override_score} and p_eff >= {min_override_prob}")
            elif score >= override_score:
                print(f"{sym} override: p_eff {p_eff:.2f} < {prob_th:.2f} but score {score} >= {override_score}")
            else:
                print(f"{sym} {chosen_side.upper()} skipped: p_eff {p_eff:.2f} < {prob_th:.2f}")
                continue

        # Final score/prob gates
        passes = (
            (score >= score_th and p_eff >= prob_th) or
            (score >= override_score and p_eff >= min_override_prob)
        )
        if not passes:
            print(f"{sym} skipped: gates failed (score={score} p_eff={p_eff:.2f})")
            continue

        print(f"{sym} PASS -> intent candidate side={chosen_side} score={score} p_eff={p_eff:.2f}")

        intents.append({
            "time": str(info["ts"]),
            "symbol": sym,
            "side": chosen_side,
            "score": int(score),
            "p_eff": float(round(p_eff, 4)),
            "model_prob": float(round(p_model, 4)),
            "p_win": None if p_win is None else float(round(float(p_win), 4)),
            "filter_samples": int(n_filter),
            "entry": float(round(plan["entry"], 6)),
            "stop0": float(round(plan["stop0"], 6)),
            "stop": float(round(plan["stop"], 6)),
            "target": float(round(plan["target"], 6)),
            "tp1_level": float(round(plan["tp1_level"], 6)),
            "tp2_level": float(round(plan["tp2_level"], 6)),
            "tp3_level": float(round(plan["tp3_level"], 6)),
            "tp_fracs": [float(round(x, 4)) for x in plan["tp_fracs"]],
            "tp_rr_multiples": [float(round(x, 4)) for x in plan["tp_rr_multiples"]],
            "tp1_frac": float(round(plan["tp_fracs"][0], 4)),
            "tp2_frac": float(round(plan["tp_fracs"][1], 4)),
            "tp3_frac": float(round(plan["tp_fracs"][2], 4)),
            "tp1_rr": float(round(plan["tp_rr_multiples"][0], 4)),
            "tp2_rr": float(round(plan["tp_rr_multiples"][1], 4)),
            "tp3_rr": float(round(plan["tp_rr_multiples"][2], 4)),
            "rr_plan": float(rr_plan),
            "rr_ev": float(rr_ev),
            "atr": float(round(info["atr"], 6)),
            "reasons": reasons[:10],
        })

    # Always write intents.json
    if not intents:
        with open(os.path.join("logs", "intents.json"), "w", encoding="utf-8") as f:
            json.dump([], f, indent=2)
        print("No trade intents met thresholds.")
        return

    # ----- Multi-trade intent selection -----
    max_total = int((cfg.get("risk", {}) or {}).get("max_positions_total", 3))
    max_per_symbol = int((cfg.get("risk", {}) or {}).get("max_positions_per_symbol", 1))

    intents_sorted = sorted(intents, key=lambda x: (x["score"], x["p_eff"]), reverse=True)

    picked = []
    per_sym_count = {}

    for t in intents_sorted:
        s = t["symbol"]
        if per_sym_count.get(s, 0) >= max_per_symbol:
            continue
        picked.append(t)
        per_sym_count[s] = per_sym_count.get(s, 0) + 1
        if len(picked) >= max_total:
            break

    # Apply risk decay + sizing AFTER selection
    for i, t in enumerate(picked):
        cfg["runtime"]["open_positions"] = int(open_now + i)
        sizing = position_sizing(t["entry"], t["stop"], cfg)
        t["risk_dollars"] = sizing["risk_dollars"]
        t["notional_cap"] = sizing["notional_cap"]
        t["stop_distance"] = float(round(sizing["stop_distance"], 6))
        t["open_positions"] = sizing.get("open_positions", int(open_now + i))
        t["risk_decay"] = sizing.get("risk_decay", None)

    with open(os.path.join("logs", "intents.json"), "w", encoding="utf-8") as f:
        json.dump(picked, f, indent=2)

    print("\nTRADE INTENTS (paper mode):")
    for t in picked:
        rd = t.get("risk_decay", None)
        rd_txt = f" decay={rd}" if rd is not None else ""
        print("-" * 80)
        print(
            f"{t['time']} | {t['symbol']} | {t['side'].upper()} | "
            f"score={t['score']} p_eff={t['p_eff']} model={t['model_prob']} "
            f"p_win={t.get('p_win')} n={t.get('filter_samples')} "
            f"rr_plan={t.get('rr_plan')} rr_ev={t.get('rr_ev')}{rd_txt}"
        )
        print(f"entry={t['entry']} stop0={t['stop0']} stop={t['stop']} target={t['target']} ATR={t['atr']}")
        print(f"TPs: {t['tp1_level']} / {t['tp2_level']} / {t['tp3_level']} fracs={t['tp_fracs']}")
        print(f"risk=${t['risk_dollars']} notional_cap=${t['notional_cap']} stop_dist={t['stop_distance']}")
        print("reasons:", ", ".join(t["reasons"]))


if __name__ == "__main__":
    main()
