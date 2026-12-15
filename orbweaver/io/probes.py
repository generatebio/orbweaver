"""Place probes in an MRC map frame and serialize reusable geometry and markers."""

from pathlib import Path
from tempfile import TemporaryDirectory

import gemmi
import mrcfile
import numpy as np
from scipy.spatial import cKDTree

from ..probes.geometry import ProbeGrid, probes_from_map
from .chimerax import write_probe_markers
from .workdir import grid as mrc_grid


def near_model(absolute_xyz, model, chains=None, distance=3.):
    """Return a mask in original probe order for distances to selected fitted atoms."""
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("Model distance must be positive and finite")
    if chains is not None and (not isinstance(chains, (list, tuple)) or not chains
                               or not all(isinstance(c, str) for c in chains)):
        raise ValueError("chains must be a nonempty list of chain identifiers")
    structure = gemmi.read_structure(str(model))
    if len(structure) != 1:
        raise ValueError("Supply a single fitted model in the map frame")
    if chains and (missing := set(chains) - {c.name for c in structure[0]}):
        raise ValueError(f"Unknown model chains: {sorted(missing)}")
    atoms = [list(a.pos) for c in structure[0] if not chains or c.name in chains
             for r in c for a in r if a.altloc in ("\0", "A")]
    if not atoms:
        raise ValueError("No atoms in selected model or chains")
    return cKDTree(atoms).query(absolute_xyz)[0] <= distance


def place_map_probes(volume, *, model=None, chains=None, distance=3., sampling=None, **options):
    """Return a probe grid and absolute XYZ box center. Do not recenter the model."""
    if not np.isfinite(distance) or distance <= 0:
        raise ValueError("Model distance must be positive and finite")
    if chains is not None and (not isinstance(chains, (list, tuple)) or not chains
                               or not all(isinstance(c, str) for c in chains)):
        raise ValueError("chains must be a nonempty list of chain identifiers")
    if model is None and (chains is not None or distance != 3.):
        raise ValueError("A model is required for chain or distance filtering")
    with mrcfile.open(volume) as m:
        shape = mrc_grid(m.header)
        if any(int(m.header[k]) for k in ("nxstart", "nystart", "nzstart")):
            raise ValueError("Nonzero MRC grid start requires explicit reframing")
        px = float(m.voxel_size.x) if sampling is None else sampling
        if not np.allclose([float(m.voxel_size[k]) for k in "xyz"], px, rtol=1e-5):
            raise ValueError("Expected matching isotropic voxel sizes")
        center = np.array([float(m.header.origin[k]) for k in "xyz"]) + shape[0]*px/2
        if not np.isfinite(center).all():
            raise ValueError("Invalid MRC origin")
        probes = probes_from_map(m.data, px, **options)
    if model is not None:
        keep = near_model(probes.positions + center, model, chains, distance)
        molecular = int(keep[:probes.n_molecular].sum())
        if not molecular:
            raise ValueError("No molecular probes near selected atoms; check map/model frame")
        probes = ProbeGrid(probes.positions[keep], probes.sigma, probes.volume_size, px, molecular)
    return probes, center


def write_geometry(directory, probes, center):
    """Write geometry and matching map-frame ChimeraX markers to a staging directory."""
    np.savez(directory / "probes.npz", positions=probes.positions, sigma=probes.sigma,
             box_size=probes.volume_size, pixel_size=probes.pixel_size,
             n_molecular=probes.n_molecular)
    write_probe_markers(directory / "probes.cmm", probes.positions, origin_xyz_A=center,
                        sigma_A=probes.sigma, n_molecular=probes.n_molecular)


def place_probes(volume, output, **options):
    """Publish CPU-only placement outputs in a new directory."""
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    probes, center = place_map_probes(volume, **options)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".ow-place-") as tmp:
        dest = Path(tmp) / "probes"
        dest.mkdir()
        write_geometry(dest, probes, center)
        dest.rename(output)
    return probes
