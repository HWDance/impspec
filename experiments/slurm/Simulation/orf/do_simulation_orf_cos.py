# imports
import torch
import numpy as np
import sys
from pathlib import Path

# change import path
path = Path.cwd().parents[3]
if str(path) not in sys.path:
    sys.path.append(str(path))

from src.dgps import *

# EconML / sklearn
from econml.orf import DMLOrthoForest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LassoCV


def _to_numpy(x):
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def _ensure_2d(x):
    x = _to_numpy(x)
    if x.ndim == 1:
        x = x[:, None]
    return x


def _curve_from_slope_and_const(grid, slope, const):
    grid = _to_numpy(grid).reshape(-1, 1)
    return const + slope * grid


def _affine_interval_from_slope_interval(grid, slope_lo, slope_hi, const):
    """
    For each d in grid, transform [slope_lo, slope_hi] through c + d * theta.
    Handles negative d by swapping endpoints pointwise.
    """
    grid = _to_numpy(grid).reshape(-1, 1)
    a = const + grid * slope_lo
    b = const + grid * slope_hi
    lo = np.minimum(a, b)
    hi = np.maximum(a, b)
    return lo, hi


def _build_orf_features(B, use_cos_feature=False, cos_only=True):
    """
    Build heterogeneity features for ORF from B.

    Parameters
    ----------
    B : array-like, shape [n] or [n, d]
    use_cos_feature : bool
        If True, include cosine-transformed feature(s).
    cos_only : bool
        If True and use_cos_feature=True, use cos(B) only.
        If False and use_cos_feature=True, use [B, cos(B)] concatenated.
    """
    B_np = _ensure_2d(B)

    if not use_cos_feature:
        return B_np

    B_cos = np.cos(B_np)

    if cos_only:
        return B_cos
    else:
        return np.concatenate([B_np, B_cos], axis=1)


def main_orf_backdoor(
    seed,
    n=100,
    n_int=100,
    int_samples=10**5,
    noise=1.0,
    int_scale=4,
    quantiles=None,
    n_trees=500,
    min_leaf_size=10,
    max_depth=10,
    subsample_ratio=0.7,
    use_cos_feature=True,
    cos_only=True,
):
    """
    ORF baseline for the back-door synthetic benchmark.

    We fit ORF to estimate the continuous-treatment slope theta(B)
    using:
        T = D
        Y = Y
        X = feature(B)
        W = C

    where feature(B) is either:
        - B
        - cos(B)
        - [B, cos(B)]

    Then reconstruct the fixed-b curve as:
        m_hat(d | b=0) = c_hat + d * theta_hat(feature(0))

    where c_hat minimizes MSE to the true curve EYdoX:
        c_hat = mean(EYdoX - theta_hat * vals)

    Returns raw quantities needed for RMSE + calibration evaluation.
    """

    if quantiles is None:
        # avoid exactly 0 and 1, since interval APIs expect alpha in (0,1)
        quantiles = torch.linspace(0.01, 0.99, 99)[:, None]

    rng = np.random.RandomState(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # ------------------------------------------------------------
    # Draw data from your existing back-door benchmark
    # ------------------------------------------------------------
    method = "CATE_backdoor_doD_bfixed"
    A, B, C, D, E, Y, vals, EYdoX = Simulation(
        n,
        n_int,
        mc_samples_EYdoX=int_samples,
        seed=seed,
        draw_EYdoX=True,
        noise=noise,
        method=method,
        int_min=-int_scale * noise,
        int_max=int_scale * noise,
    )

    # ------------------------------------------------------------
    # ORF variable mapping
    # ------------------------------------------------------------
    Y_np = _to_numpy(Y).reshape(-1)
    T_np = _to_numpy(D).reshape(-1)          # continuous treatment
    X_np = _build_orf_features(B, use_cos_feature=use_cos_feature, cos_only=cos_only)
    W_np = _ensure_2d(C)                     # controls: C

    # evaluation point: b = 0
    b0 = np.zeros((1, _ensure_2d(B).shape[1]), dtype=float)
    X0 = _build_orf_features(b0, use_cos_feature=use_cos_feature, cos_only=cos_only)

    # intervention grid and true curve
    do_grid = _ensure_2d(vals)
    true_curve = _ensure_2d(EYdoX)

    # ------------------------------------------------------------
    # Fit ORF
    # ------------------------------------------------------------
    model_T = RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=10,
        random_state=seed,
        n_jobs=-1,
    )
    model_Y = RandomForestRegressor(
        n_estimators=200,
        min_samples_leaf=10,
        random_state=seed + 1,
        n_jobs=-1,
    )

    orf = DMLOrthoForest(
        n_trees=n_trees,
        min_leaf_size=min_leaf_size,
        max_depth=max_depth,
        subsample_ratio=subsample_ratio,
        model_T=model_T,
        model_Y=model_Y,
        model_T_final=LassoCV(cv=3),
        model_Y_final=LassoCV(cv=3),
        discrete_treatment=False,
        random_state=seed,
        n_jobs=-1,
    )

    # inference='auto' enables ORF interval machinery
    orf.fit(Y_np, T_np, X=X_np, W=W_np, inference="auto")

    # ------------------------------------------------------------
    # Estimate slope theta(feature(0))
    # ------------------------------------------------------------
    theta_hat = float(np.squeeze(orf.const_marginal_effect(X0)))

    # Reconstruct curve with MSE-optimal intercept against true curve
    d_grid = do_grid.reshape(-1, 1)
    c_hat = float(np.mean(true_curve - theta_hat * d_grid))
    mu_curve = _curve_from_slope_and_const(d_grid, theta_hat, c_hat)

    # RMSE of reconstructed mean curve
    rmse = float(np.sqrt(np.mean((true_curve - mu_curve) ** 2)))

    # ------------------------------------------------------------
    # Build uncertainty bands for many coverage levels
    # ------------------------------------------------------------
    quantiles_np = _to_numpy(quantiles).reshape(-1)
    n_level = len(quantiles_np)
    n_grid = len(d_grid)

    curve_lower = np.zeros((n_grid, n_level), dtype=float)
    curve_upper = np.zeros((n_grid, n_level), dtype=float)
    post_levels = np.zeros((n_grid, n_level), dtype=float)

    slope_intervals = []

    for j, q in enumerate(quantiles_np):
        # EconML interval methods use alpha = miscoverage = 1 - coverage
        alpha = float(1.0 - q)

        # protect against exactly 0 or 1
        alpha = min(max(alpha, 1e-6), 1 - 1e-6)

        theta_lo, theta_hi = orf.const_marginal_effect_interval(X0, alpha=alpha)
        theta_lo = float(np.squeeze(theta_lo))
        theta_hi = float(np.squeeze(theta_hi))
        slope_intervals.append([theta_lo, theta_hi])

        lo_curve, hi_curve = _affine_interval_from_slope_interval(
            d_grid, theta_lo, theta_hi, c_hat
        )

        curve_lower[:, j] = lo_curve[:, 0]
        curve_upper[:, j] = hi_curve[:, 0]

        inside = (
            (true_curve[:, 0] >= curve_lower[:, j]) &
            (true_curve[:, 0] <= curve_upper[:, j])
        ).astype(float)

        post_levels[:, j] = inside

    # ------------------------------------------------------------
    # Package outputs in a shape similar to your method
    # ------------------------------------------------------------
    feature_name = (
        "cos(B)" if (use_cos_feature and cos_only)
        else "[B, cos(B)]" if use_cos_feature
        else "B"
    )

    result = {
        "name": "orf_backdoor_slope_reconstruction",
        "feature_name": feature_name,
        "use_cos_feature": use_cos_feature,
        "cos_only": cos_only,
        "rmse": torch.tensor(rmse),
        "cal_levels": quantiles,
        "post_levels": torch.tensor(post_levels, dtype=torch.float32),
        "post_moments": [
            torch.tensor(mu_curve, dtype=torch.float32),
            None,  # ORF gives intervals directly, not a posterior variance on the curve
        ],
        "theta_b0": torch.tensor([[theta_hat]], dtype=torch.float32),
        "theta_intervals": torch.tensor(slope_intervals, dtype=torch.float32),  # (n_level, 2)
        "curve_intervals": [
            torch.tensor(curve_lower, dtype=torch.float32),
            torch.tensor(curve_upper, dtype=torch.float32),
        ],
        "curve_const_mse_opt": torch.tensor([[c_hat]], dtype=torch.float32),
        "obs_data": [
            torch.tensor(T_np[:, None], dtype=torch.float32),
            torch.tensor(Y_np[:, None], dtype=torch.float32),
        ],
        "int_data": [
            torch.tensor(d_grid, dtype=torch.float32),
            torch.tensor(true_curve, dtype=torch.float32),
        ],
    }

    return result