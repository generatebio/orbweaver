"""Check particle, reconstruction and model frames without fitting them."""

import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import mrcfile
import numpy as np
from scipy import fft, ndimage

from ..io import PreparedParticles, open_prepared, prepare_particles
from ..io.prepare import _crop_volume
from .backprojection import original_rows, reconstruct, sample_halves
from .metrics import center_xyz, com_difference, fsc, model_grid, shell_grid
from .summary import format_summary

DEFAULT_PARTICLES = 8192


def _score(curve, band):
    usable = band & np.isfinite(curve)
    return float(np.median(curve[usable])) if usable.sum() >= 4 else None


def _call(score, reliable):
    if not reliable or score is None:
        return "inconclusive"
    if score >= 0.45:
        return "pass"
    if score < 0.20:
        return "fail"
    return "inconclusive"


def _values(arr):
    return [float(x) if np.isfinite(x) else None for x in arr]


def _report(work, model, particles, seed, folder, source=None):
    rows = original_rows(work)
    halves = [rows[i] for i in sample_halves(work.halves[rows], particles, seed)]
    fov = work.box * work.pixel_size
    if work.box % 2:
        raise ValueError("The preflight requires an even prepared box")
    # Retain frequencies to about 8 A when available; cap CPU work independent
    # of the extraction box. Keep the original physical field of view.
    size = min(work.box // 2 * 2, 96, 2 * (int(np.ceil(fov / 8)) + 2))
    if size < 12:
        raise ValueError("Box too small for a shell-based frame comparison")
    px = fov / size
    consensus, maps, weights = reconstruct(work, halves, size)
    with mrcfile.mmap(work.volume, mode="r") as src:
        if not np.isfinite(src.data).all():
            raise ValueError("Nonfinite reference map")
        # Fourier resize preserves the map origin and physical box.
        target = _crop_volume(src.data, size)
    shells = shell_grid(size)
    half = fsc(*maps, shells)
    particle = fsc(consensus, target, shells)
    freq = np.arange(size // 2) / fov
    band = (freq >= 1 / 40) & (freq <= 1 / 12) & (np.arange(size // 2) < size // 2 - 2)
    hit = fft.ifftshift((weights[0] > 0) & (weights[1] > 0))
    selected = (shells < len(band)) & band[np.minimum(shells, len(band) - 1)]
    coverage = float(hit[selected].mean()) if np.any(selected) else 0.0
    informative = band & (half >= 0.2)
    ps = _score(particle, informative)
    limits = []
    if min(map(len, halves)) < 8:
        limits.append("Too few sampled images in at least one half.")
    if coverage < 0.6:
        limits.append(f"The two halves cover only {coverage:.0%} of the tested Fourier grid.")
    if informative.sum() < 4:
        limits.append("Fewer than four shells have reproducible half-map signal.")
    pstatus = _call(ps, not limits)
    if pstatus == "inconclusive" and not limits:
        limits.append(
            "There is reproducible signal, but its agreement with the reference is borderline."
        )
    hint = None
    if pstatus == "fail" and ps is not None:
        if ps < -0.45:
            hint = {"check": "contrast polarity", "reason": "strong negative signed FSC"}
        else:
            # Estimate an integer translation with one half; test it on the
            # other. It is a diagnostic, never applied to the verdict or maps.
            cross = fft.fftn(target) * fft.fftn(maps[0]).conj() * selected
            peak = np.array(np.unravel_index(fft.ifftn(cross).real.argmax(), target.shape))
            shift = (peak + size // 2) % size - size // 2
            shifted = ndimage.shift(maps[1], shift, order=0, mode="constant")
            after = _score(fsc(shifted, target, shells), informative)
            before = _score(fsc(maps[1], target, shells), informative)
            if after is not None and before is not None and after >= 0.45 and after > before + 0.2:
                hint = {
                    "check": "origin offset",
                    "translate_backprojection_xyz_A": (shift[::-1] * px).tolist(),
                    "held_out_fsc_before": before,
                    "held_out_fsc_after": after,
                }
    proxy, mask, outside, natoms = model_grid(model, size, px)
    # A constant density offset inside a model-shaped mask is not evidence
    # for a fit. Remove its local mean before applying the envelope.
    local_mean = np.average(target, weights=mask) if mask.any() else 0
    local = fsc(proxy, (target - local_mean) * mask, shells)
    full = fsc(proxy, target, shells)
    ms = _score(local, band)
    mstatus = "fail" if outside else _call(ms, np.ptp(target) > 0)
    pc, tc = center_xyz(consensus, px), center_xyz(target, px)
    mc, lc = center_xyz(proxy, px), center_xyz(target, px, mask)
    curves = {
        "frequency_inv_A": freq.tolist(),
        "half_map": _values(half),
        "particle_to_map": _values(particle),
        "model_to_map_full": _values(full),
        "model_to_map_local": _values(local),
    }
    status = (
        "fail"
        if "fail" in (pstatus, mstatus)
        else "pass"
        if (pstatus, mstatus) == ("pass", "pass")
        else "inconclusive"
    )
    report = {
        "schema_version": 1,
        "status": status,
        "model": str(Path(model).resolve()),
        "reference_map": source["volume"] if source else str(work.volume.resolve()),
        "seed": seed,
        "grid_size": size,
        "voxel_A": px,
        "scoring_band_A": [40, 12],
        "sample": {
            "requested_limit": int(particles),
            "used_by_half": [len(h) for h in halves],
            "available_by_half": source["available_by_half"]
            if source
            else np.bincount(work.halves[rows].astype(int), minlength=2).tolist(),
        },
        "image_indices_by_half": [work.image_indices[r].tolist() for r in halves],
        "particles": {
            "status": pstatus,
            "median_supported_fsc": ps,
            "supported_shells": int(informative.sum()),
            "tested_shells": int(band.sum()),
            "evidence_limits": limits,
            "common_coverage": coverage,
            "com_xyz_A": pc,
            "reference_com_xyz_A": tc,
            "com_distance_A": com_difference(pc, tc),
            "diagnostic_only": hint,
        },
        "model_check": {
            "status": mstatus,
            "median_local_fsc": ms,
            "median_full_fsc": _score(full, band),
            "atoms_outside": outside,
            "heavy_atoms": natoms,
            "com_xyz_A": mc,
            "local_reference_com_xyz_A": lc,
            "com_distance_A": com_difference(mc, lc),
        },
        "curves": curves,
    }
    if source:
        report["source"] = source["provenance"]
        report["source_rows_by_half"] = [source["rows"][work.image_indices[r]].tolist() for r in halves]
    else:
        report["prepared_workdir"] = str(work.root.resolve())
    for name, data in (("backprojection", consensus), ("reference", target), ("model_proxy", proxy)):
        with mrcfile.new(folder / f"{name}.mrc") as m:
            m.set_data(data.astype(np.float32))
            m.voxel_size = px
    return report


def validate(workdir, model, output, *, particles=DEFAULT_PARTICLES, seed=0):
    """Return a JSON-compatible preflight report and write maps to a fresh directory."""
    work = workdir if isinstance(workdir, PreparedParticles) else open_prepared(workdir)
    return _publish(work, model, output, particles, seed)


def _publish(work, model, output, particles, seed, source=None):
    dest = Path(output)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".validate-") as tmp:
        stage = Path(tmp) / "result"
        stage.mkdir()
        result = _report(work, model, particles, seed, stage, source)
        (stage / "summary.txt").write_text(format_summary(result) + "\n")
        (stage / "report.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        curves = result["curves"]
        np.savetxt(
            stage / "fsc.csv",
            np.asarray(list(curves.values()), dtype=float).T,
            header=",".join(curves),
            delimiter=",",
            comments="",
        )
        stage.rename(dest)
    return result


def validate_source(
    table, volume, model, output, *, particles=DEFAULT_PARTICLES, seed=0, flip=False, frame=None
):
    """Prepare only the sampled source rows; never expand symmetry mates."""
    selected = np.sort(np.concatenate(sample_halves(table.halves, particles, seed)))
    fields = {
        k: getattr(table, k)[selected]
        for k in ("path_ids", "indices", "uids", "rotations", "shifts_A", "signs", "halves")
    }
    subset = replace(table, **fields, ctf={k: v[selected] for k, v in table.ctf.items()})
    with mrcfile.open(volume, header_only=True) as m:
        box = min(96, table.box, int(m.header.nx)) // 2 * 2
    with TemporaryDirectory(prefix="orbweaver-preflight-") as tmp:
        work = prepare_particles(
            subset, volume, Path(tmp) / "subset", box_size=box, flip=flip, frame=frame
        )
        provenance = {k: v for k, v in table.provenance.items() if k != "source_stack_names"}
        provenance.update(
            flip=flip,
            original_particles=len(table.indices),
            sampled_image_signs=np.unique(subset.signs).tolist(),
            frame=None if frame is None else [np.asarray(v).tolist() for v in frame],
        )
        return _publish(
            work,
            model,
            output,
            particles,
            seed,
            {
                "volume": str(Path(volume).resolve()),
                "rows": selected,
                "provenance": provenance,
                "available_by_half": np.bincount(table.halves.astype(int), minlength=2).tolist(),
            },
        )
