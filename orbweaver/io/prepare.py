"""Materialize a centered particle stack in the Orbweaver reference frame."""

import json
from dataclasses import replace
from pathlib import Path
import shutil
import tempfile

import mrcfile
import numpy as np

from .particles import ParticleTable
from .symmetry import expand_poses, point_group
from .workdir import grid, open_prepared


def _positive_int(x, name):
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or x < 1:
        raise ValueError(f"{name} must be a positive integer")


def _crop_volume(volume, box):
    n = len(volume)
    if box == n:
        return volume.astype(np.float32)
    c = slice(n//2 - box//2, n//2 + box//2)
    ft = np.fft.fftshift(np.fft.fftn(volume))[c, c, c]
    return (np.fft.ifftn(np.fft.ifftshift(ft)).real * (box/n)**3).astype(np.float32)


def _center_crop(images, shifts, box, xp):
    n = images.shape[-1]
    freq = xp.fft.fftshift(xp.fft.fftfreq(n))
    fy, fx = xp.meshgrid(freq, freq, indexing="ij")
    shifts = xp.asarray(shifts, dtype=xp.float32)
    phase = xp.exp(-2j * xp.pi * (fx * shifts[:, 0, None, None] + fy * shifts[:, 1, None, None]))
    ft = xp.fft.fftshift(xp.fft.fft2(xp.asarray(images)), axes=(-2, -1)) * phase
    c = slice(n//2 - box//2, n//2 + box//2)
    cropped = xp.fft.ifft2(xp.fft.ifftshift(ft[:, c, c], axes=(-2, -1))).real
    return np.asarray(cropped * (box/n)**2, dtype=np.float32)


def _transform(table, flip, voxel, frame):
    r = table.rotations
    shifts = (table.shifts_A / table.pixel_size).astype(np.float32)
    if flip:
        f = np.diag(np.array([1, 1, -1], dtype=np.float32))
        r = f @ r @ f
        shifts -= (voxel / table.pixel_size) * r[:, :2, 2]
    if frame is not None:
        q, t = (np.asarray(v, dtype=float) for v in frame)
        if (q.shape != (3, 3) or t.shape != (3,) or not np.isfinite(t).all()
                or not np.allclose(q.T @ q, np.eye(3), atol=1e-7, rtol=0)
                or not np.isclose(np.linalg.det(q), 1, atol=1e-7, rtol=0)):
            raise ValueError("Invalid rigid frame: expected proper rotation and XYZ translation in angstrom")
        r = r @ q.T
        shifts = shifts + (r @ t)[:, :2] / table.pixel_size
    return r.astype(np.float32), shifts.astype(np.float32)


def _write_images(path, table, shifts, box, px, batch, xp):
    n = len(table.indices)
    rows = np.argsort(table.path_ids, kind="stable")
    groups = np.split(rows, np.flatnonzero(np.diff(table.path_ids[rows])) + 1)
    with mrcfile.new_mmap(path, shape=(n, box, box), mrc_mode=2) as out:
        out.voxel_size = px
        for group in groups:
            src = table.paths[table.path_ids[group[0]]]
            which = group
            try:
                with mrcfile.mmap(src, mode="r") as stack:
                    nz, ny, nx = grid(stack.header)
                    if ((ny, nx) != (table.box, table.box)
                            or int(stack.header.mode) not in (0, 1, 2, 6, 12)):
                        raise ValueError("Unsupported stack shape or MRC mode")
                    sampling = np.array([float(stack.voxel_size[k]) for k in "xy"])
                    if not (np.all(sampling == 0) or np.allclose(sampling, table.pixel_size, rtol=1e-5)):
                        raise ValueError("Stack pixel size conflicts with particle metadata")
                    if np.any(table.indices[group] >= nz):
                        which = group[table.indices[group] >= nz]
                        raise ValueError("Slice out of range")
                    data = stack.data.reshape(nz, ny, nx)
                    for start in range(0, len(group), batch):
                        which = group[start:start+batch]
                        pixels = data[table.indices[which]].astype(np.float32)
                        pixels *= table.signs[which, None, None]
                        if not np.isfinite(pixels).all():
                            raise ValueError("Nonfinite image pixels")
                        out.data[which] = _center_crop(pixels, shifts[which], box, xp)
            except (OSError, ValueError, IndexError) as exc:
                row = which[0]
                raise ValueError(f"Stack {src}, source row {row}, slice {table.indices[row]}: {exc}") from exc


def prepare_particles(table: ParticleTable, volume, output, *, box_size, flip=False,
                      frame=None, symmetry=None, cyclic_order=None, batch_size=128, backend="numpy"):
    """Create a new workdir. Supply the *already transformed* map for flip/frame.

    frame=(Q, t) maps centered old XYZ coordinates to Q @ x + t (angstrom).
    symmetry specifies a box-centered rotation group in the final map frame;
    default C1. cyclic_order is the legacy shorthand for Cn.
    Use backend='jax' explicitly to replay historical JAX FFT imports.
    """
    table.validate()
    for val, key in ((box_size, "box_size"), (batch_size, "batch_size")):
        _positive_int(val, key)
    if cyclic_order is not None:
        _positive_int(cyclic_order, "cyclic_order")
        if symmetry is not None:
            raise ValueError("Specify either symmetry or cyclic_order, not both")
        symmetry = f"C{cyclic_order}"
    name, ops = point_group("C1" if symmetry is None else symmetry)
    multiplicity = len(ops)
    if box_size % 2 or box_size > table.box:
        raise ValueError("Target box must be even and no larger than the source")
    if backend == "jax":
        import jax.numpy as xp
    elif backend == "numpy":
        xp = np
    else:
        raise ValueError("backend must be numpy or jax")
    dest = Path(output)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    n = len(table.indices)
    estimate = 4 * (n * box_size**2 + box_size**3)
    if shutil.disk_usage(dest.parent).free < estimate:
        raise OSError(f"Insufficient scratch space: at least {estimate} bytes for images and map")
    px = table.pixel_size * table.box / box_size
    with mrcfile.mmap(volume) as m:
        z, y, x = grid(m.header, volume=True)
        voxel = float(m.voxel_size.x)
        if (not x == y == z or x < box_size
                or not np.allclose([float(m.voxel_size[k]) for k in "xyz"], voxel)
                or not np.isclose(x*voxel, table.box*table.pixel_size, rtol=1e-5)):
            raise ValueError("Map and source particles must have the same physical field of view")
        if not np.isfinite(m.data).all():
            raise ValueError("Nonfinite map")
        cropped_map = _crop_volume(m.data, box_size)
    rot, shifts = _transform(table, flip, voxel, frame)
    with tempfile.TemporaryDirectory(prefix=".orbweaver-import-", dir=dest.parent) as tmp:
        stage = Path(tmp) / "prepared"
        stage.mkdir()
        _write_images(stage / "particles.mrcs", table, shifts, box_size, px, batch_size, xp)
        with mrcfile.new(stage / "volume.mrc") as m:
            m.set_data(cropped_map)
            m.voxel_size = px
        meta = dict(rotations=rot, half_set_assignments=table.halves.astype(np.uint32),
                    **{k: v.astype(np.float32) for k, v in table.ctf.items()})
        if multiplicity > 1:
            idx = np.repeat(np.arange(n), multiplicity)
            meta = {k: v[idx] for k, v in meta.items() if k != "rotations"}
            meta.update(rotations=expand_poses(rot, ops), image_indices=idx,
                        particle_group_ids=idx, symmetry_mate=np.tile(np.arange(multiplicity), n))
        np.savez(stage / "metadata.npz", **meta, box_size=np.array([box_size], np.int32),
                 pixel_size=np.array([px], np.float32), n_particles=np.array([n*multiplicity], np.int64))
        np.savez(stage / "source_rows.npz", uid=table.uids, path_id=table.path_ids,
                 slice_index=table.indices, signs=table.signs, shifts_A=table.shifts_A)
        log = dict(table.provenance, version=1, paths=list(map(str, table.paths)), volume=str(Path(volume).resolve()),
                   box_size=box_size, original_box=table.box, original_pixel_size=table.pixel_size,
                   n_images=n, n_poses=n*multiplicity, flip=flip, symmetry=name,
                   symmetry_operators=ops.tolist(), cyclic_order=multiplicity if name.startswith("C") else None,
                   backend=backend, frame=None if frame is None else [np.asarray(v).tolist() for v in frame])
        (stage / "import_log.json").write_text(json.dumps(log, indent=2) + "\n")
        prepared = open_prepared(stage)
        stage.rename(dest)
    return replace(prepared, root=dest)
