import time

import numpy as np


def compute_sparse_coherence(
    extraction_raw, mu_hat, col_info, min_shell=2, max_shell=12, power_floor_quantile=0.01
):
    """Per-image coherence scoring on sparse extraction.

    Matched-filter coherence: how well each image's raw extraction aligns
    with the predicted CTF-weighted mean signal in a scoring band.

        rho_i = |sum_S y_i(m) * conj(h_i(m) * mu_hat(m))| /
                sqrt(sum_S |y_i(m)|^2 * sum_S |h_i(m) * mu_hat(m)|^2)

    Parameters
    ----------
    extraction_raw : dict
        Raw extraction (before mean subtraction). Keys: offsets, col_indices,
        mu_data, h_data.
    mu_hat : np.ndarray
        (M,) complex per-frequency mean estimate.
    col_info : ColumnInfo
        Frequency column metadata (has shell_indices).
    min_shell : int
        Minimum shell index for scoring band (default 2).
    max_shell : int
        Maximum shell index for scoring band (default 12).
    power_floor_quantile : float
        Quantile of predicted signal power below which images are
        marked uninformative (default 0.01).

    Returns
    -------
    rho : np.ndarray
        (N,) matched-filter coherence in [0, 1].
    uninformative : np.ndarray
        (N,) bool, True for images with negligible predicted signal power.
    diagnostics : dict
        n_scoring_freqs, rho_median, etc.
    """
    offsets = extraction_raw["offsets"]
    col_indices = extraction_raw["col_indices"]
    mu_data = extraction_raw["mu_data"]
    h_data = extraction_raw["h_data"]
    N = len(offsets) - 1

    # Scoring band mask on M columns
    S = (col_info.shell_indices >= min_shell) & (col_info.shell_indices <= max_shell)
    n_scoring = int(S.sum())

    if n_scoring == 0:
        return (np.zeros(N), np.ones(N, dtype=bool), {"n_scoring_freqs": 0})

    # Precompute mu_hat in scoring band (complex128 for precision)
    mu_hat_128 = mu_hat.astype(np.complex128)

    # Per-image coherence
    y_power = np.zeros(N, dtype=np.float64)
    m_power = np.zeros(N, dtype=np.float64)
    cross_abs = np.zeros(N, dtype=np.float64)

    for i in range(N):
        s, e = int(offsets[i]), int(offsets[i + 1])
        if s == e:
            continue

        cols = col_indices[s:e]

        # Filter to scoring band
        band_mask = S[cols]
        if not band_mask.any():
            continue

        cols_band = cols[band_mask]
        y_i = mu_data[s:e][band_mask].astype(np.complex128)
        h_i = h_data[s:e][band_mask].astype(np.float64)

        # Predicted mean for this image: m_i(m) = h_i(m) * mu_hat(m)
        m_i = h_i * mu_hat_128[cols_band]

        y_power[i] = np.sum(np.abs(y_i) ** 2)
        m_power[i] = np.sum(np.abs(m_i) ** 2)
        cross_abs[i] = np.abs(np.sum(y_i * np.conj(m_i)))

    # Matched-filter coherence
    denom = np.sqrt(y_power * m_power)
    rho = np.where(denom > 1e-30, cross_abs / denom, 0.0)
    rho = np.clip(rho, 0.0, 1.0)

    # Uninformative: images with very low predicted signal power
    power_floor = (
        np.quantile(m_power[m_power > 0], power_floor_quantile) if (m_power > 0).sum() > 10 else 0.0
    )
    uninformative = m_power < power_floor

    # Set uninformative to neutral
    rho[uninformative] = 0.5

    diagnostics = {
        "n_scoring_freqs": n_scoring,
        "rho_median": float(np.median(rho[~uninformative])) if (~uninformative).any() else 0.0,
        "n_uninformative": int(uninformative.sum()),
        "y_power": y_power,
        "m_power": m_power,
    }

    return rho, uninformative, diagnostics


def adaptive_gate(rho, uninformative, mad_k=8.0, floor=0.0):
    """Convert coherence scores to binary gating weights.

    Threshold = median(rho) - k * MAD(rho), floored at `floor`.
    Robust to up to 50% contamination (median/MAD breakdown point).

    Parameters
    ----------
    rho : np.ndarray
        (N,) coherence scores in [0, 1].
    uninformative : np.ndarray
        (N,) bool, True for images with negligible predicted signal.
    mad_k : float
        Number of MADs below median for threshold (default 8.0).
    floor : float
        Minimum allowed threshold (default 0.0). Set to 0.0 to let the
        adaptive threshold work on real data where per-image SNR is low.

    Returns
    -------
    gate : np.ndarray
        (N,) binary weights (0 or 1).
    effective_rho_min : float
        The computed threshold value.
    """
    informative = ~uninformative
    if informative.sum() < 10:
        return np.ones(len(rho), dtype=np.float64), 0.0

    rho_info = rho[informative]
    med = np.median(rho_info)
    mad = np.median(np.abs(rho_info - med))
    rho_min = max(med - mad_k * max(mad, 1e-10), floor)

    gate = (rho >= rho_min).astype(np.float64)

    # Uninformative particles get benefit of the doubt
    gate[uninformative] = 1.0

    return gate, float(rho_min)


def compute_sparse_norms(extraction, col_info, min_shell=1, max_shell=15):
    """Per-image residual norms on a guard band from sparse extraction.

    Parameters
    ----------
    extraction : dict
        Mean-subtracted extraction. Keys: offsets, col_indices, mu_data, h_data.
    col_info : ColumnInfo
        Frequency column metadata (has shell_indices).
    min_shell : int
        Minimum shell for guard band (default 1).
    max_shell : int
        Maximum shell for guard band (default 15).

    Returns
    -------
    norms_sq : np.ndarray
        (N,) float64 squared residual norms.
    """
    offsets = extraction["offsets"]
    col_indices = extraction["col_indices"]
    mu_data = extraction["mu_data"]
    N = len(offsets) - 1

    G = (col_info.shell_indices >= min_shell) & (col_info.shell_indices <= max_shell)

    norms_sq = np.zeros(N, dtype=np.float64)

    for i in range(N):
        s, e = int(offsets[i]), int(offsets[i + 1])
        if s == e:
            continue

        cols = col_indices[s:e]
        guard_mask = G[cols]
        if not guard_mask.any():
            continue

        mu_i = mu_data[s:e][guard_mask].astype(np.complex128)
        norms_sq[i] = np.sum(np.abs(mu_i) ** 2)

    return norms_sq


def influence_cap(norms_sq, inlier_mask=None, quantile=0.999):
    """Bound each particle's contribution via norm clipping (Winsorization).

    c_i = min(1, sqrt(tau / norms_sq_i))
    Effective weight on outer product: c_i^2

    Parameters
    ----------
    norms_sq : np.ndarray
        (N,) squared residual norms.
    inlier_mask : np.ndarray, optional
        (N,) bool identifying likely inlier images for quantile estimation.
    quantile : float
        Quantile of inlier norms for the cap (default 99.9th percentile).

    Returns
    -------
    cap_weights : np.ndarray
        (N,) clipping weights in [0, 1].
    tau : float
        The computed norm threshold.
    """
    if inlier_mask is not None and inlier_mask.sum() >= 10:
        tau = np.quantile(norms_sq[inlier_mask], quantile)
    else:
        tau = np.quantile(norms_sq, quantile)

    tau = max(float(tau), 1e-30)
    c = np.minimum(1.0, np.sqrt(tau / np.maximum(norms_sq, 1e-30)))
    cap_weights = c**2

    return cap_weights, tau


def apply_weights_to_extraction(extraction, weights, inplace=False):
    """Scale sparse extraction by per-image sqrt(w) to bake in weights.

    After scaling, standard blockwise_contraction computes the weighted
    accumulation: B_weighted = (sqrt(w)*mu)^T @ conj(sqrt(w)*mu) = sum w_i mu_i mu_i*.

    Parameters
    ----------
    extraction : dict
        Sparse extraction (mean-subtracted). Keys: offsets, col_indices,
        mu_data, h_data.
    weights : np.ndarray
        (N,) per-image weights in [0, 1].
    inplace : bool
        If True, modify mu_data in place (must be writeable, e.g. from
        subtract_frequency_mean which already copied it). h_data is always
        copied since it may be shared with the raw extraction. Saves one
        ~13 GB allocation for large extractions.

    Returns
    -------
    extraction_weighted : dict
        New extraction with scaled mu_data and h_data. Shares offsets and
        col_indices with the original.
    """
    offsets = extraction["offsets"]
    col_indices = extraction["col_indices"]
    N = len(offsets) - 1

    if inplace and extraction["mu_data"].flags.writeable:
        mu_weighted = extraction["mu_data"]
    else:
        mu_weighted = extraction["mu_data"].copy()
    h_weighted = extraction["h_data"].copy()

    sqrt_w = np.sqrt(weights).astype(np.float64)

    for i in range(N):
        s, e = int(offsets[i]), int(offsets[i + 1])
        if s == e:
            continue
        sw = sqrt_w[i]
        mu_weighted[s:e] = (mu_weighted[s:e].astype(np.complex128) * sw).astype(mu_weighted.dtype)
        h_weighted[s:e] = (h_weighted[s:e].astype(np.float64) * sw).astype(h_weighted.dtype)

    return {
        "offsets": offsets,
        "col_indices": col_indices,
        "mu_data": mu_weighted,
        "h_data": h_weighted,
        "stats": extraction.get("stats"),
    }


def compute_weighted_frequency_mean(extraction_raw, weights):
    """Weighted per-frequency mean from raw sparse extraction.

    mu_hat[m] = sum_i w_i * mu_raw_i[m] / sum_i w_i * h_i[m]

    Parameters
    ----------
    extraction_raw : dict
        Raw extraction (before mean subtraction).
    weights : np.ndarray
        (N,) per-image weights.

    Returns
    -------
    mu_hat : np.ndarray
        (M,) complex128 weighted per-frequency mean.
    """
    offsets = extraction_raw["offsets"]
    col_indices = extraction_raw["col_indices"]
    mu_data = extraction_raw["mu_data"]
    h_data = extraction_raw["h_data"]
    N = len(offsets) - 1

    M = int(col_indices.max()) + 1 if len(col_indices) > 0 else 0
    mean_num = np.zeros(M, dtype=np.complex128)
    mean_den = np.zeros(M, dtype=np.float64)

    for i in range(N):
        s, e = int(offsets[i]), int(offsets[i + 1])
        if s == e:
            continue
        w_i = float(weights[i])
        if w_i == 0.0:
            continue
        cols = col_indices[s:e]
        mean_num[cols] += w_i * mu_data[s:e].astype(np.complex128)
        mean_den[cols] += w_i * h_data[s:e].astype(np.float64)

    return mean_num / np.maximum(mean_den, 1e-10)


def subtract_frequency_mean(extraction_raw, mu_hat):
    """Subtract per-frequency mean from raw extraction to form residuals.

    mu_corrected[i,m] = mu_raw[i,m] - h[i,m] * mu_hat[m]

    Parameters
    ----------
    extraction_raw : dict
        Raw extraction (before mean subtraction).
    mu_hat : np.ndarray
        (M,) complex per-frequency mean.

    Returns
    -------
    extraction : dict
        New extraction with mean-subtracted mu_data.
    """
    offsets = extraction_raw["offsets"]
    col_indices = extraction_raw["col_indices"]
    h_data = extraction_raw["h_data"]

    mu_corrected = extraction_raw["mu_data"].copy()
    N = len(offsets) - 1

    for i in range(N):
        s, e = int(offsets[i]), int(offsets[i + 1])
        if s == e:
            continue
        cols = col_indices[s:e]
        mu_corrected[s:e] -= (h_data[s:e] * mu_hat[cols]).astype(mu_corrected.dtype)

    return {
        "offsets": offsets,
        "col_indices": col_indices,
        "mu_data": mu_corrected,
        "h_data": h_data,
        "stats": extraction_raw.get("stats"),
    }


def robust_sparse_pipeline(
    extraction_raw,
    col_info,
    mad_k=8.0,
    gate_floor=0.0,
    cap_quantile=0.999,
    cap_max_shell=15,
    coherence_min_shell=2,
    coherence_max_shell=12,
    two_pass_mean=True,
    verbose=True,
):
    """Full two-pass robustness pipeline on sparse extraction.

    Pipeline:
      1. Estimate initial mean from all images
      2. Compute coherence scores (matched-filter in scoring band)
      3. Apply adaptive gate (reject low-coherence images)
      4. Re-estimate mean from gated images only (two-pass)
      5. Subtract corrected mean -> residuals
      6. Compute influence cap from residual norms
      7. Apply combined weights (gate * cap) to extraction

    Parameters
    ----------
    extraction_raw : dict
        Raw extraction (before mean subtraction). Keys: offsets, col_indices,
        mu_data, h_data.
    col_info : ColumnInfo
        Frequency column metadata.
    mad_k : float
        MAD multiplier for coherence gate (default 8.0).
    gate_floor : float
        Minimum coherence threshold (default 0.5).
    cap_quantile : float
        Quantile for influence cap (default 0.999).
    cap_max_shell : int
        Max shell for influence cap guard band (default 15).
    coherence_min_shell : int
        Min shell for coherence scoring (default 2).
    coherence_max_shell : int
        Max shell for coherence scoring (default 12).
    two_pass_mean : bool
        Re-estimate mean after gating (default True).
    verbose : bool
        Print progress (default True).

    Returns
    -------
    extraction_weighted : dict
        Weighted, mean-subtracted extraction ready for blockwise_contraction.
    mu_hat_final : np.ndarray
        (M,) complex per-frequency mean (after two-pass correction).
    diagnostics : dict
        rho, gate, cap_weights, n_rejected, n_capped, effective_rho_min, etc.
    """
    from .extraction import compute_frequency_mean as _compute_frequency_mean

    t0 = time.time()

    # Step 1: Initial mean estimate (all images)
    if verbose:
        print("  [robust] Step 1: Initial mean estimate...", flush=True)
    mu_hat_initial = _compute_frequency_mean(extraction_raw)

    # Step 2: Coherence scoring
    if verbose:
        print("  [robust] Step 2: Coherence scoring...", flush=True)
    rho, uninformative, coh_diag = compute_sparse_coherence(
        extraction_raw,
        mu_hat_initial,
        col_info,
        min_shell=coherence_min_shell,
        max_shell=coherence_max_shell,
    )

    # Step 3: Adaptive gate
    gate, effective_rho_min = adaptive_gate(rho, uninformative, mad_k=mad_k, floor=gate_floor)
    n_rejected = int((gate == 0).sum())

    if verbose:
        informative = ~uninformative
        rho_info = rho[informative]
        med = float(np.median(rho_info)) if len(rho_info) > 0 else 0.0
        mad = float(np.median(np.abs(rho_info - med))) if len(rho_info) > 0 else 0.0
        print(
            f"    rho: median={med:.4f}, MAD={mad:.4f}, threshold={effective_rho_min:.4f}", flush=True
        )
        print(
            f"    Rejected: {n_rejected}/{len(rho)} ({100 * n_rejected / max(len(rho), 1):.2f}%)",
            flush=True,
        )

    # Step 4: Two-pass mean re-estimation
    if two_pass_mean and gate.sum() > 0:
        if verbose:
            print("  [robust] Step 4: Two-pass mean re-estimation...", flush=True)
        mu_hat_final = compute_weighted_frequency_mean(extraction_raw, gate)
    else:
        mu_hat_final = mu_hat_initial

    # Step 5: Subtract corrected mean -> residuals
    if verbose:
        print("  [robust] Step 5: Mean subtraction...", flush=True)
    extraction_resid = subtract_frequency_mean(extraction_raw, mu_hat_final)

    # Step 6: Influence cap from residual norms
    if verbose:
        print("  [robust] Step 6: Influence cap...", flush=True)
    norms_sq = compute_sparse_norms(extraction_resid, col_info, min_shell=1, max_shell=cap_max_shell)
    inlier_mask = gate > 0
    cap_weights, tau = influence_cap(norms_sq, inlier_mask=inlier_mask, quantile=cap_quantile)

    n_capped = int(np.sum((cap_weights < 1.0) & (gate > 0)))
    if verbose:
        print(f"    Capped: {n_capped}/{int(inlier_mask.sum())} inliers", flush=True)

    # Step 7: Combined weights
    weights = gate * cap_weights

    if verbose:
        print("  [robust] Step 7: Applying weights to extraction...", flush=True)
    extraction_weighted = apply_weights_to_extraction(extraction_resid, weights, inplace=True)

    t_robust = time.time() - t0
    if verbose:
        n_effective = float(np.sum(weights))
        print(f"    Effective N: {n_effective:.0f}/{len(weights)}", flush=True)
        print(f"    Robustness pipeline: {t_robust:.1f}s", flush=True)

    diagnostics = {
        "rho": rho,
        "uninformative": uninformative,
        "gate": gate,
        "cap_weights": cap_weights,
        "weights": weights,
        "norms_sq": norms_sq,
        "cap_tau": tau,
        "n_rejected": n_rejected,
        "n_capped": n_capped,
        "effective_rho_min": effective_rho_min,
        "mu_hat_initial": mu_hat_initial,
        "mu_hat_final": mu_hat_final,
        "coherence_diag": coh_diag,
        "two_pass_mean": two_pass_mean,
        "time_s": t_robust,
    }

    return extraction_weighted, mu_hat_final, diagnostics
