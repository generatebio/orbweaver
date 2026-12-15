from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class ColumnInfo:
    """
    Information about selected covariance columns.

    Attributes
    ----------
    indices : np.ndarray
        (n_columns,) flat indices into the (N, N, N) Fourier volume.
        These are DC-centered indices (origin at N//2).

    coords_3d : np.ndarray
        (n_columns, 3) integer coordinates (kz, ky, kx) in DC-centered grid.
        Range: [-N//2, N//2).

    frequencies : np.ndarray
        (n_columns, 3) spatial frequencies in 1/Å.

    frequency_magnitudes : np.ndarray
        (n_columns,) |ξ| for each column.

    snr : np.ndarray
        (n_columns,) estimated SNR at each selected column.

    shell_indices : np.ndarray
        (n_columns,) which resolution shell each column belongs to.

    volume_size : int
        Size of the 3D Fourier volume.

    pixel_size : float
        Pixel size in Angstroms.

    allocation_strategy : str
        Name of the allocation strategy used (e.g.
        'envelope_weighted', 'complete_support', 'topk_support').

    allocation_diagnostics : dict
        Optional diagnostic fields from the allocator. Includes
        per-shell capacity / allocation / fill fraction, weighted
        cumulative mass curve, antipodal completeness, and any
        warnings emitted by the allocator. Empty if not available.
    """

    indices: np.ndarray
    coords_3d: np.ndarray
    frequencies: np.ndarray
    frequency_magnitudes: np.ndarray
    snr: np.ndarray
    shell_indices: np.ndarray
    volume_size: int
    pixel_size: float
    allocation_strategy: Optional[str] = None
    allocation_diagnostics: Optional[dict] = None

    @property
    def n_columns(self) -> int:
        """Number of selected columns."""
        return len(self.indices)

    def get_shell_counts(self) -> np.ndarray:
        """Count how many columns are in each resolution shell."""
        n_shells = self.volume_size // 2
        counts = np.bincount(self.shell_indices, minlength=n_shells)
        return counts


def _make_frequency_grid(
    volume_size: int, pixel_size: float
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Create 3D frequency coordinate grids (DC-centered).

    Returns kz, ky, kx meshgrids in 1/Angstrom units.
    """
    N = volume_size
    freq_1d = np.fft.fftshift(np.fft.fftfreq(N, pixel_size))
    kz, ky, kx = np.meshgrid(freq_1d, freq_1d, freq_1d, indexing="ij")
    return kz, ky, kx


def _flat_to_3d(flat_indices: np.ndarray, volume_size: int) -> np.ndarray:
    """
    Convert flat indices to 3D coordinates (DC-centered).

    Parameters
    ----------
    flat_indices : np.ndarray
        Flat indices into (N, N, N) array
    volume_size : int
        Size N

    Returns
    -------
    coords : np.ndarray
        (n, 3) array of (kz, ky, kx) coordinates, where each
        coordinate is in range [0, N) but should be interpreted
        as DC-centered (origin at N//2).
    """
    N = volume_size
    kz = flat_indices // (N * N)
    remainder = flat_indices % (N * N)
    ky = remainder // N
    kx = remainder % N
    return np.stack([kz, ky, kx], axis=-1)


def _assign_shell_indices(freq_magnitudes: np.ndarray, pixel_size: float, n_shells: int) -> np.ndarray:
    """
    Assign each frequency to a resolution shell.

    Shell 0 = lowest frequencies (DC and neighbors)
    Shell n_shells-1 = highest frequencies (Nyquist)
    """
    freq_max = 0.5 / pixel_size
    shell_width = freq_max / n_shells
    shell_idx = np.floor(freq_magnitudes / shell_width).astype(int)
    shell_idx = np.clip(shell_idx, 0, n_shells - 1)
    return shell_idx


def _fibonacci_sphere(n_points: int) -> np.ndarray:
    """
    Generate n points on the unit sphere via Fibonacci lattice.

    The golden-angle spiral produces a low-discrepancy point set with
    near-uniform angular coverage. Each successive point falls in the
    largest existing gap, avoiding the clustering that plague random
    sampling and latitude-longitude grids.

    Parameters
    ----------
    n_points : int
        Number of points to generate.

    Returns
    -------
    points : np.ndarray
        (n_points, 3) unit vectors on S².
    """
    golden_ratio = (1 + np.sqrt(5)) / 2
    indices = np.arange(n_points)

    # Uniform spacing in cos(θ) gives uniform area coverage
    z = 1 - 2 * (indices + 0.5) / n_points
    r_xy = np.sqrt(1 - z * z)

    # Golden angle spacing in φ avoids rational alignments
    phi = 2 * np.pi * indices / golden_ratio

    x = r_xy * np.cos(phi)
    y = r_xy * np.sin(phi)

    return np.stack([x, y, z], axis=-1)


def select_columns_envelope_weighted(
    volume_size: int,
    pixel_size: float,
    sigma: float,
    total_budget: int,
    max_frequency: Optional[float] = None,
    min_shell: int = 1,
    min_per_shell: int = 3,
) -> ColumnInfo:
    """
    Select columns with envelope-squared weighted allocation across shells.

    Distributes total_budget frequency points across Fourier shells with
    per-shell allocation proportional to envelope^2(r) = exp(-4*pi^2*sigma^2*r^2).
    This concentrates points where the probe weights are largest, which is the
    robust winner across sigma values (see CLAUDE.md).

    Uses Fibonacci sphere snapping for quasi-uniform angular coverage within
    each shell.

    Parameters
    ----------
    volume_size : int
        Size of the 3D Fourier volume (N).
    pixel_size : float
        Pixel size in Angstroms.
    sigma : float
        Probe width in Angstroms.
    total_budget : int
        Total number of frequency points to select.
    max_frequency : float, optional
        Maximum frequency in 1/Angstrom. Default: 2 * cutoff_freq.
    min_shell : int
        Minimum shell index. Default 1 (skip DC).
    min_per_shell : int
        Minimum points per active shell. Default 3.

    Returns
    -------
    ColumnInfo
        Information about selected columns.
    """
    N = volume_size
    n_shells = N // 2
    nyquist = 0.5 / pixel_size
    shell_width = nyquist / n_shells

    if max_frequency is None:
        cutoff_freq = 1.0 / (2 * np.pi * sigma)
        max_frequency = 2.0 * cutoff_freq
    max_shell = min(int(np.ceil(max_frequency / shell_width)) - 1, n_shells - 1)

    active_shells = list(range(min_shell, max_shell + 1))
    n_active = len(active_shells)

    if n_active == 0:
        return ColumnInfo(
            indices=np.array([], dtype=int),
            coords_3d=np.zeros((0, 3), dtype=int),
            frequencies=np.zeros((0, 3)),
            frequency_magnitudes=np.array([]),
            snr=np.array([]),
            shell_indices=np.array([], dtype=int),
            volume_size=N,
            pixel_size=pixel_size,
        )

    # Shell mid-frequencies
    shell_mids = np.array([(s + 0.5) * shell_width for s in active_shells])

    # Envelope-squared weights: exp(-4*pi^2*sigma^2*r^2)
    envelope = np.exp(-2 * np.pi**2 * sigma**2 * shell_mids**2)
    weights = envelope**2

    # Distribute budget proportional to weights, with floor
    weights = np.maximum(weights, 0.0)
    total_w = weights.sum()
    if total_w < 1e-30:
        weights = np.ones(n_active)
        total_w = n_active

    # Pre-count voxels per shell so we can cap allocations
    kz, ky, kx = _make_frequency_grid(N, pixel_size)
    freq_r = np.sqrt(kx**2 + ky**2 + kz**2)
    shell_edges = np.linspace(0, nyquist, n_shells + 1)

    voxels_per_shell = np.zeros(n_active, dtype=int)
    for i, s in enumerate(active_shells):
        lo, hi = shell_edges[s], shell_edges[s + 1]
        voxels_per_shell[i] = int(np.sum((freq_r >= lo) & (freq_r < hi)))

    # Iterative allocation: distribute budget, cap at voxel count,
    # redistribute surplus until stable
    alloc = np.zeros(n_active, dtype=int)
    remaining_budget = min(total_budget, int(voxels_per_shell.sum()))
    unsaturated = np.ones(n_active, dtype=bool)

    for _iteration in range(n_active + 1):
        if remaining_budget <= 0 or not unsaturated.any():
            break

        w_active = weights * unsaturated
        total_w_active = w_active.sum()
        if total_w_active < 1e-30:
            break

        raw = w_active / total_w_active * remaining_budget
        new_alloc = np.maximum(np.round(raw).astype(int), 0)
        # Ensure min_per_shell for unsaturated shells with nonzero weight
        for i in range(n_active):
            if unsaturated[i] and new_alloc[i] < min_per_shell:
                new_alloc[i] = min_per_shell

        # Cap at available voxels
        capped = np.minimum(new_alloc, voxels_per_shell)

        # Check which shells are saturated (got capped)
        newly_saturated = capped < new_alloc
        if not newly_saturated.any():
            # No saturation — we're done
            alloc[unsaturated] += capped[unsaturated]
            break

        # Lock saturated shells, redistribute their excess
        for i in range(n_active):
            if unsaturated[i]:
                if newly_saturated[i]:
                    alloc[i] = voxels_per_shell[i]
                    unsaturated[i] = False
                else:
                    alloc[i] = capped[i]

        remaining_budget = total_budget - alloc.sum()
        # Reset unsaturated allocations for next round
        for i in range(n_active):
            if unsaturated[i]:
                remaining_budget += alloc[i]
                alloc[i] = 0

    # Final trim if rounding pushed us over budget
    excess = alloc.sum() - total_budget
    if excess > 0:
        order = np.argsort(-alloc)
        for i in order:
            reduce = min(alloc[i] - min(alloc[i], voxels_per_shell[i], min_per_shell), excess)
            alloc[i] -= reduce
            excess -= reduce
            if excess <= 0:
                break

    points_per_shell = {s: int(alloc[i]) for i, s in enumerate(active_shells)}

    # Select columns using Fibonacci sphere snapping
    selected_set = set()
    shell_assignment = {}

    for i, shell_idx in enumerate(active_shells):
        n_want = points_per_shell.get(shell_idx, 0)
        if n_want <= 0:
            continue

        lo = shell_edges[shell_idx]
        hi = shell_edges[shell_idx + 1]
        shell_mask = (freq_r >= lo) & (freq_r < hi)
        shell_flat = np.where(shell_mask.ravel())[0]
        n_voxels = len(shell_flat)

        if n_voxels == 0:
            continue

        if n_voxels <= n_want:
            for idx in shell_flat:
                selected_set.add(idx)
                shell_assignment[idx] = shell_idx
        else:
            shell_radius_grid = (shell_idx + 0.5) * (N / (2 * n_shells))
            shell_coords_3d = _flat_to_3d(shell_flat, N)
            shell_coords_centered = shell_coords_3d.astype(float) - N // 2

            # Oversample more aggressively to handle snap collisions
            n_generate = min(4 * n_want, n_voxels)
            fib_points = _fibonacci_sphere(n_generate)
            fib_grid = fib_points[:, [2, 1, 0]] * shell_radius_grid

            n_added = 0
            for fp in fib_grid:
                if n_added >= n_want:
                    break
                dists = np.sum((shell_coords_centered - fp) ** 2, axis=1)
                nearest = shell_flat[np.argmin(dists)]
                if nearest not in selected_set:
                    selected_set.add(nearest)
                    shell_assignment[nearest] = shell_idx
                    n_added += 1

    # Convert to sorted arrays
    indices = np.array(sorted(selected_set))
    coords_3d = _flat_to_3d(indices, N)

    freq_1d = np.fft.fftshift(np.fft.fftfreq(N, pixel_size))
    freq_coords = np.stack(
        [
            freq_1d[coords_3d[:, 0]],
            freq_1d[coords_3d[:, 1]],
            freq_1d[coords_3d[:, 2]],
        ],
        axis=-1,
    )
    freq_magnitudes = np.linalg.norm(freq_coords, axis=-1)
    shell_indices = _assign_shell_indices(freq_magnitudes, pixel_size, n_shells)

    return ColumnInfo(
        indices=indices,
        coords_3d=coords_3d,
        frequencies=freq_coords,
        frequency_magnitudes=freq_magnitudes,
        snr=np.ones(len(indices)),
        shell_indices=shell_indices,
        volume_size=N,
        pixel_size=pixel_size,
    )
