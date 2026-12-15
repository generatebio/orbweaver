"""Box-centered, proper rotation groups in RELION map-axis conventions."""

import re

import numpy as np
from scipy.spatial.transform import Rotation


def point_group(symmetry):
    """Return the canonical name and right-acting operators, identity first."""
    name = symmetry.strip().upper() if isinstance(symmetry, str) else ""
    match = re.fullmatch(r"([CD])([1-9][0-9]*)", name)
    if match:
        n = int(match[2])
        cyclic = Rotation.from_euler("z", np.arange(n)[:, None]*360/n, degrees=True).as_matrix()
        if match[1] == "C":
            return name, cyclic
        return name, np.concatenate((cyclic, cyclic @ np.diag([1., -1., -1.])))

    if name == "I":
        name = "I2"  # Bare I in RELION denotes the Crowther setting.
    if name not in ("T", "O", "I1", "I2", "I3", "I4"):
        raise ValueError(f"Unsupported point group {symmetry!r}; use Cn, Dn, T, O, or I1-I4")
    ops = Rotation.create_group(name[0]).as_matrix()
    frame = np.eye(3)
    if name == "T":
        # Align the cubic body diagonal to Z, and put a twofold axis in +YZ.
        frame = np.array([[-1, 1, 0], [-1, -1, 2], [1, 1, 1]]) / np.sqrt([[2], [6], [3]])
    elif name in ("I2", "I3", "I4"):
        # SciPy's frontmost fivefold vertex is in YZ (I1). Rotate it into
        # XZ for I2, then tilt a fivefold axis onto Z for the 52 settings.
        frame = Rotation.from_euler("z", 90, degrees=True).as_matrix()
        if name != "I2":
            angle = np.arctan(2 / (1 + np.sqrt(5)))
            frame = Rotation.from_euler("y", -angle if name == "I3" else angle).as_matrix() @ frame
    ops = frame @ ops @ frame.T
    identity = np.argmin(np.linalg.norm(ops - np.eye(3), axis=(1, 2)))
    rest = np.delete(ops, identity, axis=0)
    # Assign stable mate IDs independent of the library's enumeration.
    order = np.lexsort(rest.reshape(len(rest), 9).round(12).T[::-1])
    return name, np.concatenate((np.eye(3)[None], rest[order]))


def expand_poses(rotations, operators):
    """Expand R -> R @ S, bounding temporary memory even for 60 mates."""
    count = len(operators)
    out = np.empty((len(rotations), count, 3, 3), dtype=np.float32)
    step = max(1, 8192 // count)
    for start in range(0, len(rotations), step):
        rows = slice(start, start + step)
        out[rows] = rotations[rows, None] @ operators
    return out.reshape(-1, 3, 3)
