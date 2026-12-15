"""Read and validate prepared Orbweaver workdirs without reading stack pixels."""

from dataclasses import dataclass
from pathlib import Path

import mrcfile
import numpy as np

from .particles import CTF_FIELDS, validate_metadata, vector


@dataclass(frozen=True)
class PreparedParticles:
    root: Path
    n_images: int
    box: int
    pixel_size: float
    rotations: np.ndarray
    halves: np.ndarray
    ctf: dict[str, np.ndarray]
    image_indices: np.ndarray
    particle_group_ids: np.ndarray
    symmetry_mate: np.ndarray | None

    @property
    def n_poses(self):
        return len(self.rotations)

    @property
    def stack(self):
        return self.root / "particles.mrcs"

    @property
    def volume(self):
        return self.root / "volume.mrc"


def grid(header, *, volume=False):
    if tuple(int(header[k]) for k in ("mapc", "mapr", "maps")) != (1, 2, 3):
        raise ValueError("Unsupported MRC axis order")
    if volume and (any(int(header[k]) for k in ("nxstart", "nystart", "nzstart"))
                   or any(float(header.origin[k]) for k in ("x", "y", "z"))):
        raise ValueError("Nonzero MRC map origin/start requires explicit reframing")
    return tuple(int(header[k]) for k in ("nz", "ny", "nx"))


def _layout(path, box, px, volume=False):
    with mrcfile.open(path, header_only=True) as m:
        z, y, x = grid(m.header, volume=volume)
        axes = "xyz" if volume else "xy"
        if (int(m.header.mode) != 2 or (x, y) != (box, box) or z <= 0
                or (volume and z != box)
                or not np.allclose([float(m.voxel_size[k]) for k in axes], px, rtol=1e-5)):
            raise ValueError(f"Prepared MRC sampling or shape mismatch: {path}")
        if path.stat().st_size < 1024 + int(m.header.nsymbt) + x*y*z*4:
            raise ValueError(f"Truncated prepared MRC: {path}")
    return z


def open_prepared(path):
    """Open legacy or new prepared metadata; never infer missing half assignments."""
    root = Path(path)
    with np.load(root / "metadata.npz", allow_pickle=False) as data:
        def scalar(key, integer=False):
            a = vector(data[key], 1, key, integer=integer)
            if a[0] <= 0:
                raise ValueError(f"{key} must be positive")
            return a[0].item()

        n, box, px = scalar("n_particles", True), scalar("box_size", True), scalar("pixel_size")
        rotations, halves = data["rotations"], data["half_set_assignments"]
        ctf = {key: data[key] for key in CTF_FIELDS}
        validate_metadata(rotations, halves, ctf, n)
        z = _layout(root / "particles.mrcs", box, px)
        _layout(root / "volume.mrc", box, px, volume=True)
        if ("particle_group_ids" in data) != ("image_indices" in data):
            raise ValueError("Incomplete image/group mapping")
        if "image_indices" not in data and n != z:
            raise ValueError("Pose count differs from image count without an image mapping")
        image = data["image_indices"] if "image_indices" in data else np.arange(n)
        group = data["particle_group_ids"] if "particle_group_ids" in data else image
        mate = data["symmetry_mate"] if "symmetry_mate" in data else None
    for key, a in (("image index", image), ("particle group", group)):
        vector(a, n, key, integer=True)
    if image.min() < 0 or image.max() >= z or group.min() < 0:
        raise ValueError("Invalid image/group mapping")
    if not np.array_equal(group, image):
        for key, val in ((group, image), (image, group)):
            order = np.argsort(key, kind="stable")
            if np.any((np.diff(key[order]) == 0) & (np.diff(val[order]) != 0)):
                raise ValueError("Inconsistent physical image/group identity")
    if mate is not None:
        vector(mate, n, "symmetry mate", integer=True)
        if np.any(mate < 0):
            raise ValueError("Negative symmetry mate")
    order = np.argsort(group, kind="stable") if mate is None else np.lexsort((mate, group))
    same = np.diff(group[order]) == 0
    if np.any(same & (np.diff(halves[order]) != 0)):
        raise ValueError("Copies of the same particle cross half sets")
    if mate is not None and np.any(same & (np.diff(mate[order]) == 0)):
        raise ValueError("Duplicate symmetry mate within group")
    return PreparedParticles(root, z, box, px, rotations, halves, ctf, image, group, mate)
