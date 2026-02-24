import os
import sys
import joblib
import numpy as np
import pandas as pd

def run(sym: str, side: str, n_tail: int = 300):
    model_path = os.path.join("models", f"{sym}_{side}_filter.joblib")
    feat_path = os.path.join("features_out", f"{sym}_M15_features.csv")

    if not os.path.exists(model_path):
        print(f"[ERR] Missing model: {model_path}")
        return
    if not os.path.exists(feat_path):
        print(f"[ERR] Missing features: {feat_path}")
        return

    pack = joblib.load(model_path)
    feats = pack.get("features")
    scaler = pack.get("scaler")
    clf = pack.get("clf")

    if feats is None or scaler is None or clf is None:
        print("[ERR] Bad pack: missing features/scaler/clf")
        return

    df = pd.read_csv(feat_path)
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], utc=True, errors="coerce")
        df = df.dropna(subset=["time"]).sort_values("time").reset_index(drop=True)

    tail = df.tail(int(n_tail)).copy()
    X = tail.reindex(columns=feats)
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0.0).values
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    Xs = scaler.transform(X)

    classes = getattr(clf, "classes_", None)

    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(Xs)
        if classes is not None:
            classes_list = list(classes)
            idx1 = classes_list.index(1) if 1 in classes_list else -1
        else:
            idx1 = -1
        p = proba[:, idx1]
    else:
        s = clf.decision_function(Xs)
        p = 1.0 / (1.0 + np.exp(-s))

    p = np.clip(p.astype(float), 0.01, 0.99)

    print(f"=== {sym} {side} FILTER ===")
    print("classes_:", classes)
    print("features_count:", len(feats))
    print("tail_rows:", len(tail))
    print("p_win last:", float(p[-1]))
    print("p_win min/med/max:", float(np.min(p)), float(np.median(p)), float(np.max(p)))
    print("p_win pct(5,25,75,95):", [float(x) for x in np.percentile(p, [5, 25, 75, 95])])

if __name__ == "__main__":
    sym = sys.argv[1] if len(sys.argv) > 1 else "XAUUSD"
    side = sys.argv[2] if len(sys.argv) > 2 else "long"
    run(sym, side)