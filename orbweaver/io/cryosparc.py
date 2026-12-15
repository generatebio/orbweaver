"""Read CryoSPARC refinement metadata without loading particle images."""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .particles import ParticleTable, vector


def _join(primary, companion, fields):
    uid = np.asarray(companion["uid"])
    if uid.ndim != 1 or uid.dtype.kind not in "iu":
        raise ValueError("Invalid companion UID column")
    ids = np.argsort(uid)
    sorted_uid = uid[ids]
    rows = np.searchsorted(sorted_uid, primary)
    if (np.any(np.diff(sorted_uid) == 0) or np.any(rows >= len(uid))
            or not np.array_equal(sorted_uid[rows], primary)):
        raise ValueError("Duplicate or missing companion UID")
    return {k: np.asarray(companion[k])[ids[rows]] for k in fields if k != "uid"}


def read_cryosparc(particles, *, project_root, passthrough=None, basic_ctf_only=False):
    """Return one row per original image. Explicit companion fields are joined by UID.

    basic_ctf_only=True acknowledges unsupported nonzero higher-order optics.
    It is recorded in provenance and does not apply an optics correction.
    """
    from cryosparc.dataset import Dataset

    ds = Dataset.load(str(particles))
    cols = {k: np.asarray(ds[k]) for k in ds.fields()}
    uid = cols["uid"]
    if passthrough is not None:
        other = Dataset.load(str(passthrough))
        cols.update(_join(uid, other, set(other.fields()) - set(cols)))
    required = ("blob/path", "blob/idx", "blob/shape", "blob/psize_A", "blob/sign",
                "alignments3D/pose", "alignments3D/shift", "alignments3D/psize_A",
                "alignments3D/split", "ctf/df1_A", "ctf/df2_A", "ctf/df_angle_rad",
                "ctf/accel_kv", "ctf/cs_mm", "ctf/amp_contrast")
    missing = set(required) - cols.keys()
    if missing:
        raise ValueError(f"Missing CryoSPARC fields: {sorted(missing)}")
    n = len(uid)
    shape = cols["blob/shape"]
    px = vector(cols["blob/psize_A"], n, "blob pixel size")
    align_px = vector(cols["alignments3D/psize_A"], n, "alignment pixel size")
    if (not n or shape.shape != (n, 2) or shape.dtype.kind not in "iu"
            or np.any(shape != shape[0, 0]) or np.any(px != px[0])
            or np.any(align_px <= 0)):
        raise ValueError("Expected a common square sampling grid and positive alignment sampling")
    unsupported = [k for k in ("ctf/tilt_A", "ctf/trefoil_A", "ctf/tetra_A", "ctf/anisomag")
                   if k in cols and np.any(cols[k] != 0)]
    if unsupported and not basic_ctf_only:
        raise ValueError(f"Nonzero higher-order optics: {unsupported}; requires basic_ctf_only=True")

    unique, ids = np.unique(cols["blob/path"].astype(str), return_inverse=True)
    root = Path(project_root).resolve()
    paths = tuple((root / s).resolve() for s in unique)
    if len(set(paths)) != len(paths):
        raise ValueError("Multiple stack names resolve to the same path")
    ctf = {dest: cols["ctf/" + src].astype(np.float32) for dest, src in (
        ("defocus_u", "df1_A"), ("defocus_v", "df2_A"), ("voltage", "accel_kv"),
        ("cs", "cs_mm"), ("amplitude_contrast", "amp_contrast"))}
    ctf["astigmatism_angle"] = np.rad2deg(cols["ctf/df_angle_rad"]).astype(np.float32)
    ctf["phase_shift"] = np.rad2deg(cols.get("ctf/phase_shift_rad", np.zeros(n))).astype(np.float32)
    rot = Rotation.from_rotvec(cols["alignments3D/pose"]).as_matrix().transpose(0, 2, 1)
    table = ParticleTable(paths, ids, cols["blob/idx"], uid, rot.astype(np.float32),
                          cols["alignments3D/shift"].astype(float) * align_px[:, None],
                          cols["blob/sign"], cols["alignments3D/split"], ctf,
                          int(shape[0, 0]), float(px[0]),
                          {"format": "cryosparc", "source": str(Path(particles).resolve()),
                           "passthrough": str(Path(passthrough).resolve()) if passthrough else None,
                           "project_root": str(root), "source_stack_names": unique.tolist(),
                           "basic_ctf_only": basic_ctf_only, "omitted_optics": unsupported})
    table.validate()
    return table
