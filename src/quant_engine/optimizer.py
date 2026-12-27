"""Hierarchical Risk Parity (HRP), Ledoit-Wolf shrinkage covariance, and no-trade band.

Strictly point-in-time: operates only on the historical slice passed by the caller.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform
from sklearn.covariance import LedoitWolf


def ledoit_wolf_cov(returns_df: pd.DataFrame) -> pd.DataFrame:
    """Compute annualized covariance matrix using Ledoit-Wolf shrinkage."""
    cols = list(returns_df.columns)
    clean = returns_df.dropna()
    if len(cols) == 1:
        var = float(clean.iloc[:, 0].var(ddof=1)) * 252.0 if len(clean) >= 2 else 0.04
        return pd.DataFrame([[max(var, 1e-6)]], index=cols, columns=cols)
    if len(clean) < 15:
        vars_ = np.maximum(clean.var(ddof=1).fillna(0.0004).to_numpy(dtype=float) * 252.0, 1e-6)
        return pd.DataFrame(np.diag(vars_), index=cols, columns=cols)

    lw = LedoitWolf().fit(clean.to_numpy(dtype=float))
    cov_ann = lw.covariance_ * 252.0
    # Ensure strictly positive diagonal
    diag = np.maximum(np.diag(cov_ann), 1e-6)
    np.fill_diagonal(cov_ann, diag)
    return pd.DataFrame(cov_ann, index=cols, columns=cols)


def _cluster_variance(cov: np.ndarray, items: list[int]) -> float:
    sub_cov = cov[np.ix_(items, items)]
    inv_diag = 1.0 / np.maximum(np.diag(sub_cov), 1e-10)
    w = inv_diag / inv_diag.sum()
    return float(w @ sub_cov @ w)


def hrp_weights(returns_df: pd.DataFrame) -> dict[str, float]:
    """Compute Hierarchical Risk Parity (Lopez de Prado) weights summing strictly to 1.0."""
    cols = list(returns_df.columns)
    if not cols:
        return {}
    if len(cols) == 1:
        return {cols[0]: 1.0}

    cov_df = ledoit_wolf_cov(returns_df)
    cov = cov_df.to_numpy(dtype=float)
    std = np.sqrt(np.maximum(np.diag(cov), 1e-10))
    corr = cov / np.outer(std, std)
    corr = np.clip(corr, -1.0, 1.0)
    np.fill_diagonal(corr, 1.0)

    if len(cols) == 2:
        v0 = max(cov[0, 0], 1e-10)
        v1 = max(cov[1, 1], 1e-10)
        inv0, inv1 = 1.0 / v0, 1.0 / v1
        s = inv0 + inv1
        return {cols[0]: float(inv0 / s), cols[1]: float(inv1 / s)}

    dist = np.sqrt(np.maximum(0.5 * (1.0 - corr), 0.0))
    np.fill_diagonal(dist, 0.0)
    condensed = squareform(dist, checks=False)
    link = linkage(condensed, method="single")
    sort_ix = list(leaves_list(link))

    weights = pd.Series(1.0, index=sort_ix, dtype=float)
    clusters: list[list[int]] = [sort_ix]

    while clusters:
        next_clusters: list[list[int]] = []
        for cluster in clusters:
            if len(cluster) <= 1:
                continue
            split = len(cluster) // 2
            left = cluster[:split]
            right = cluster[split:]
            var_l = _cluster_variance(cov, left)
            var_r = _cluster_variance(cov, right)
            alpha = 1.0 - var_l / (var_l + var_r) if (var_l + var_r) > 0 else 0.5
            weights[left] *= alpha
            weights[right] *= 1.0 - alpha
            if len(left) > 1:
                next_clusters.append(left)
            if len(right) > 1:
                next_clusters.append(right)
        clusters = next_clusters

    out = {cols[idx]: float(max(weights[idx], 0.0)) for idx in range(len(cols))}
    total = sum(out.values())
    if total > 0:
        out = {k: v / total for k, v in out.items()}
    return out


def apply_no_trade_band(
    target_weights: dict[str, float],
    current_weights: dict[str, float],
    band: float = 0.02,
    defensive_asset: str = "SHY",
) -> dict[str, float]:
    """Suppress small rebalance trades (< `band`) for held risk assets; absorb residual in defensive_asset."""
    if band <= 0.0:
        return dict(target_weights)

    adjusted = dict(target_weights)
    for t, tgt in target_weights.items():
        if t == defensive_asset:
            continue
        cur = current_weights.get(t, 0.0)
        if tgt > 0.0 and cur > 0.0 and abs(tgt - cur) < band:
            adjusted[t] = cur

    other_sum = sum(v for k, v in adjusted.items() if k != defensive_asset)
    if other_sum > 1.0:
        scale = 1.0 / other_sum
        adjusted = {k: (v * scale if k != defensive_asset else 0.0) for k, v in adjusted.items()}
    else:
        adjusted[defensive_asset] = max(0.0, 1.0 - other_sum)

    total = sum(adjusted.values())
    if total > 0:
        adjusted = {k: v / total for k, v in adjusted.items()}
    return adjusted
