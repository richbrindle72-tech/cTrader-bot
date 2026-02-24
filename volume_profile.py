import numpy as np
import pandas as pd

def volume_profile_nodes(
    df: pd.DataFrame,
    bin_size: float,
    hvn_count: int = 3,
    lvn_count: int = 3,
    smooth_bins: int = 3,
):
    """
    Compute a simple Volume Profile (volume-at-price) from OHLCV bars.

    We approximate volume-at-price by assigning each bar's volume to its
    typical price (H+L+C)/3, then binning into price buckets.

    Returns:
      vp_df: DataFrame with columns [price_bin, vol, vol_smooth]
      hvn_levels: list of price_bin centers (top volume nodes)
      lvn_levels: list of price_bin centers (low volume nodes, excluding near-zero)
    """
    if df.empty:
        return pd.DataFrame(columns=["price_bin", "vol", "vol_smooth"]), [], []

    tp = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["volume"].astype(float).fillna(0.0)

    # Bin typical price
    bins = np.floor(tp / bin_size) * bin_size
    vp = pd.DataFrame({"price_bin": bins, "vol": vol}).groupby("price_bin", as_index=False)["vol"].sum()
    vp = vp.sort_values("price_bin").reset_index(drop=True)

    # Smooth profile to avoid single-bar spikes
    if smooth_bins and smooth_bins > 1:
        vp["vol_smooth"] = vp["vol"].rolling(smooth_bins, center=True, min_periods=1).mean()
        score_col = "vol_smooth"
    else:
        vp["vol_smooth"] = vp["vol"]
        score_col = "vol_smooth"

    # HVN = top nodes by smoothed volume
    hvn = vp.nlargest(hvn_count, score_col)["price_bin"].tolist()

    # LVN = lowest nodes but not near-zero "empty" bins
    threshold = np.percentile(vp["vol_smooth"].values, 10) if len(vp) >= 10 else vp["vol_smooth"].min()
    candidates = vp[vp["vol_smooth"] > threshold]
    lvn = candidates.nsmallest(lvn_count, "vol_smooth")["price_bin"].tolist()

    return vp[["price_bin", "vol", "vol_smooth"]], hvn, lvn