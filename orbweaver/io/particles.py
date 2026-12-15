"""Shared particle metadata, before centering or symmetry expansion."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np


CTF_FIELDS = ("defocus_u", "defocus_v", "astigmatism_angle", "phase_shift",
              "voltage", "cs", "amplitude_contrast")


def vector(values, n, name, *, integer=False):
    a = np.asarray(values)
    kinds = "iu" if integer else "fiu"
    if a.shape != (n,) or a.dtype.kind not in kinds or not np.isfinite(a).all():
        raise ValueError(f"Invalid {name}: expected {n} finite numeric entries")
    return a


def validate_poses(rotations, n):
    if rotations.shape != (n, 3, 3) or rotations.dtype.kind != "f":
        raise ValueError("Expected floating-point volume-to-image rotations (N,3,3)")
    for start in range(0, n, 8192):
        r = rotations[start:start + 8192]
        if not (np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=2e-5, rtol=0)
                and np.allclose(np.linalg.det(r), 1, atol=2e-5, rtol=0)):
            raise ValueError("Rotations must be finite proper orthogonal matrices")


def validate_metadata(rotations, halves, ctf, n):
    validate_poses(rotations, n)
    if not np.isin(vector(halves, n, "half sets", integer=True), [0, 1]).all():
        raise ValueError("Half sets must be 0 or 1")
    for key in CTF_FIELDS:
        if key not in ctf:
            raise ValueError(f"Missing CTF field: {key}")
        vector(ctf[key], n, key)
    if (np.any(ctf["voltage"] <= 0) or np.any(ctf["cs"] < 0)
            or np.any(np.abs(ctf["amplitude_contrast"]) > 1)):
        raise ValueError("Invalid CTF parameters")


@dataclass(frozen=True)
class ParticleTable:
    paths: tuple[Path, ...]
    path_ids: np.ndarray
    indices: np.ndarray
    uids: np.ndarray
    rotations: np.ndarray
    shifts_A: np.ndarray
    signs: np.ndarray
    halves: np.ndarray
    ctf: dict[str, np.ndarray]
    box: int
    pixel_size: float
    provenance: dict

    def validate(self):
        n = len(self.rotations)
        if not n or self.box <= 0 or not np.isfinite(self.pixel_size) or self.pixel_size <= 0:
            raise ValueError("Empty table or invalid source sampling")
        validate_metadata(self.rotations, self.halves, self.ctf, n)
        for name in ("indices", "path_ids", "uids"):
            vector(getattr(self, name), n, name, integer=True)
        if (np.any(self.indices < 0) or np.any(self.path_ids < 0)
                or np.any(self.path_ids >= len(self.paths))):
            raise ValueError("Invalid stack path ID or slice")
        if len(np.unique(self.uids)) != n:
            raise ValueError("Duplicate particle UID")
        order = np.lexsort((self.indices, self.path_ids))
        if np.any((np.diff(self.indices[order]) == 0) & (np.diff(self.path_ids[order]) == 0)):
            raise ValueError("Duplicate source image; expanded rows require explicit grouping")
        if self.shifts_A.shape != (n, 2) or not np.isfinite(self.shifts_A).all():
            raise ValueError("Expected finite centering translations (N,2)")
        if not np.isin(vector(self.signs, n, "image sign"), [-1, 1]).all():
            raise ValueError("Image sign must be -1 or +1")
