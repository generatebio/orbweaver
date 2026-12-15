"""Estimate probe covariances on one GPU using map-derived or saved geometry."""

import gc
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from ..io import open_prepared
from ..io.probes import place_map_probes, write_geometry
from ..probes.geometry import ProbeGrid


def estimate_covariance(
    workdir,
    probes=None,
    output=None,
    *,
    frequency_budget=100000,
    batch_size=50,
    block_size=2500,
    chunk_size=10000,
    scratch=None,
    diagnostics=True,
    model=None,
    placement=None,
):
    """Publish raw measurements, then optionally generate the CPU diagnostics."""
    from ..io import write_covariance_report, write_probe_covariances

    if not isinstance(diagnostics, bool):
        raise ValueError("diagnostics must be a boolean")
    for v in (frequency_budget, batch_size, block_size, chunk_size):
        if type(v) is not int or v < 1:
            raise ValueError("Frequency budget, batch, block and chunk sizes must be positive integers")
    if output is None:
        raise ValueError("Specify an output directory")
    if probes is not None and (placement is not None or model is not None):
        raise ValueError("Use either saved probes or automatic placement, not both")
    if placement is not None and (not isinstance(placement, dict) or
            placement.keys() - {"sigma", "grid_spacing", "lowpass", "include_solvent",
                                "shell_inner", "shell_outer", "distance", "chains"}):
        raise ValueError("Invalid placement options")
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    start = perf_counter()
    work = open_prepared(workdir)
    if probes is None:
        grid, center = place_map_probes(work.volume, model=model, sampling=work.pixel_size,
                                        **(placement or {}))
    else:
        grid = ProbeGrid.read(probes, work.box, work.pixel_size)
        center = np.full(3, work.box * work.pixel_size / 2)
    if len(np.unique(work.halves)) != 2:
        raise ValueError("Both original half sets must be present")
    if not np.all(work.ctf["voltage"] == work.ctf["voltage"][0]):
        raise ValueError("The reference covariance kernel requires a common accelerating voltage")
    import jax

    from .analytic_noise import AnalyticNoiseBlockProvider
    from .blockwise import blockwise_contraction_with_halfsets
    from .columns import select_columns_envelope_weighted
    from .ctf_table import CTFArray
    from .cuda.analytic_noise_gpu import register_sparse_noise_target
    from .cuda.build import cuda_device
    from .cuda.gpu_pack import register_gpu_pack_targets
    from .extraction import sparse_extract
    from .residuals import prepare_mean_for_residuals
    from .robustness import robust_sparse_pipeline

    device = cuda_device()
    if not jax.config.x64_enabled:
        raise RuntimeError("Set JAX_ENABLE_X64=1 before running covariance (reference precision)")
    register_gpu_pack_targets()
    register_sparse_noise_target()
    ready = perf_counter()
    ctf = CTFArray(**work.ctf)
    columns = select_columns_envelope_weighted(
        work.box,
        work.pixel_size,
        grid.sigma,
        frequency_budget,
        max_frequency=min(2.5 / (2 * np.pi * grid.sigma), 0.4 / work.pixel_size),
    )
    if not columns.n_columns:
        raise ValueError("No Fourier targets selected")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=scratch or output.parent, prefix=".ow-extract-") as tmp:
        raw = sparse_extract(
            col_info=columns,
            rotations=work.rotations,
            ctf_params=ctf,
            mrcs_path=work.stack,
            mean_ft=prepare_mean_for_residuals(np.zeros((work.box,) * 3, np.float32)),
            box_size=work.box,
            pixel_size=work.pixel_size,
            n_total=work.n_poses,
            batch_size=batch_size,
            output_dir=tmp,
            mrcs_indices=work.image_indices,
            estimate_corner_noise=True,
        )
        noise = raw["stats"]["corner_noise_variance"]
        sparse_bytes = sum(p.stat().st_size for p in Path(tmp).iterdir() if p.is_file())
        if noise is None or not np.isfinite(noise) or noise < 0:
            raise ValueError("No finite corner noise estimate; cannot apply analytical correction")
        extraction, mean, diag = robust_sparse_pipeline(raw, columns, two_pass_mean=True, verbose=True)
        del raw
        jax.clear_caches()
        gc.collect()
        extracted = perf_counter()
        provider = AnalyticNoiseBlockProvider(
            target_indices=columns.indices,
            N=work.box,
            rotations=work.rotations,
            ctf_params=ctf,
            pixel_size=work.pixel_size,
            noise_variance=noise,
            half_set_assignments=work.halves,
            batch_size=batch_size,
            particle_weights=diag["weights"],
            kernel="sparse_cuda",
        )
        full, half0, half1 = blockwise_contraction_with_halfsets(
            extraction,
            columns,
            grid,
            half_set_assignments=work.halves,
            M_block_size=min(block_size, columns.n_columns),
            N_chunk=min(chunk_size, work.n_poses),
            noise_block_provider=provider,
            h_min=1.0,
        )
    with TemporaryDirectory(dir=output.parent, prefix=".ow-covariance-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        write_geometry(stage, grid, center)
        if not all(np.isfinite(c).all() for c in (full, half0, half1)):
            raise RuntimeError("Nonfinite covariance output")
        write_probe_covariances(
            stage, full, half0, half1,
            positions=grid.positions,
            sigma=grid.sigma,
            n_molecular=grid.n_molecular,
            box_size=work.box,
            pixel_size=work.pixel_size,
            target_indices=columns.indices,
            mu_hat=mean,
        )
        report = dict(
            device=device.device_kind,
            jax=jax.__version__,
            original_images=work.n_images,
            poses=work.n_poses,
            half_set_rows=np.bincount(work.halves.astype(int)).tolist(),
            probes=grid.n_probes,
            probe_source="prepared_map" if probes is None else "saved_geometry",
            placement_options=placement,
            placement_model=str(model) if model is not None else None,
            targets=columns.n_columns,
            batch_size=batch_size,
            block_size=block_size,
            chunk_size=chunk_size,
            frequency_budget=frequency_budget,
            corner_noise_variance=float(noise),
            sparse_extraction_bytes=sparse_bytes,
            jax_peak_device_bytes=(device.memory_stats() or {}).get("peak_bytes_in_use"),
            setup_s=ready - start,
            extraction_and_weighting_s=extracted - ready,
            contraction_and_output_s=perf_counter() - extracted,
        )
        (stage / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        stage.rename(output)
    if diagnostics:
        del full, half0, half1
        write_covariance_report(output, output / "qc")
    return report
