import numpy as np
import pandas as pd
from scipy import stats as sps


def print_bb_correlation(
    df: pd.DataFrame,
    H: int = 5,
    bb_window: int = 20,
    bb_k: float = 1.645,
) -> dict:
    """
    Computes and prints the correlation between the ML corridor and horizon-scaled Bollinger Bands.
    """
    need = ["close", "ceil90", "floor90"]
    d = df.dropna(subset=need).copy()
    close = d["close"].to_numpy(float)

    # 1. Horizon-scaled Bollinger Bands anchored at spot
    bb_std = d["close"].rolling(bb_window, min_periods=max(2, bb_window // 2)).std(ddof=1).to_numpy(float)
    bb_upper = close + bb_k * bb_std * np.sqrt(H / 1.0)
    bb_lower = close - bb_k * bb_std * np.sqrt(H / 1.0)

    # 2. Normalized widths (% of spot)
    w_ml = (d["ceil90"].to_numpy(float) - d["floor90"].to_numpy(float)) / close * 100.0
    w_bb = (bb_upper - bb_lower) / close * 100.0

    # 3. Filter finite pairs
    m_w = np.isfinite(w_ml) & np.isfinite(w_bb)
    m_lvl = np.isfinite(d["ceil90"]) & np.isfinite(bb_upper) & np.isfinite(d["floor90"]) & np.isfinite(bb_lower)

    # 4. Correlation metrics
    sp_w = sps.spearmanr(w_ml[m_w], w_bb[m_w])
    spearman_width = float(getattr(sp_w, "statistic", sp_w[0]))
    pearson_width = float(np.corrcoef(w_ml[m_w], w_bb[m_w])[0, 1])

    sp_up = sps.spearmanr(d.loc[m_lvl, "ceil90"], bb_upper[m_lvl])
    sp_lo = sps.spearmanr(d.loc[m_lvl, "floor90"], bb_lower[m_lvl])
    spearman_upper = float(getattr(sp_up, "statistic", sp_up[0]))
    spearman_lower = float(getattr(sp_lo, "statistic", sp_lo[0]))

    # 5. Formatted terminal audit
    print("\n" + "=" * 62)
    print(f" BOLLINGER BAND DECOUPLING AUDIT (H={H}D, BB Window={bb_window}D, k={bb_k}σ)")
    print("=" * 62)
    print(f"  Width Correlation (Spearman Rank) : {spearman_width:+.4f} (p = {sp_w.pvalue:.2e})")
    print(f"  Width Correlation (Pearson Linear): {pearson_width:+.4f}")
    print(f"  Upper Ceiling Level Rank Corr     : {spearman_upper:+.4f}")
    print(f"  Lower Floor Level Rank Corr       : {spearman_lower:+.4f}")
    print("-" * 62)

    if spearman_width > 0.85:
        print("  [!] BB_MIRROR = TRUE (ρ > 0.85):")
        print("      The corridor width is heavily collinear with trailing volatility.")
        print("      The ML ensemble is behaving like a standard Bollinger Band clone.")
    else:
        print(f"  [ok] DECOUPLED (ρ = {spearman_width:.2f} <= 0.85):")
        print("       The ML corridor adjusts width dynamically conditional on coiling,")
        print("       market breadth, and volume flow rather than trailing variance alone.")
    print("=" * 62 + "\n")

    return {
        "spearman_width": spearman_width,
        "pearson_width": pearson_width,
        "spearman_upper": spearman_upper,
        "spearman_lower": spearman_lower,
        "bb_mirror_flag": spearman_width > 0.85,
    }


# Quick test from terminal on any generated parquet file:
if __name__ == "__main__":
    import sys
    parquet_path = sys.argv[1] if len(sys.argv) > 1 else "bandforge_out/datasets/oos_predictions_h5.parquet"
    df = pd.read_parquet(parquet_path)
    print_bb_correlation(df, H=5)