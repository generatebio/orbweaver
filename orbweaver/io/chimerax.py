"""ChimeraX marker overlays for inspecting inference inputs."""

from operator import index
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


def write_probe_markers(path, positions_A, *, origin_xyz_A, sigma_A, n_molecular):
    """Write one CMM marker per probe, in input order, without modifying the probes.

    positions_A are XYZ offsets from origin_xyz_A in the displayed map frame.
    For box-centered offsets and a zero-origin prepared map, use half the
    physical box length on each axis. For absolute coordinates use (0, 0, 0).
    The first n_molecular markers are molecular; the rest are solvent.
    Marker radii show one Gaussian standard deviation, not a cutoff.
    """
    xyz = np.asarray(positions_A, dtype=float)
    origin = np.asarray(origin_xyz_A, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("positions_A must be a nonempty array of finite XYZ triples")
    if origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("origin_xyz_A must be a finite XYZ triple")
    sigma = float(sigma_A)
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma_A must be positive and finite")
    if not 0 <= index(n_molecular) <= len(xyz):
        raise ValueError("n_molecular must be between zero and the number of probes")

    markers = ET.Element("marker_set", name="Orbweaver probes (radius = 1 sigma)")
    for i, (x, y, z) in enumerate(xyz + origin):
        molecular = i < n_molecular
        r, g, b = ("0.95", "0.47", "0.10") if molecular else ("0.12", "0.70", "0.85")
        ET.SubElement(
            markers,
            "marker",
            id=str(i + 1),
            x=str(x),
            y=str(y),
            z=str(z),
            radius=str(sigma),
            r=r,
            g=g,
            b=b,
            note=f"{'Molecular' if molecular else 'Solvent'} probe {i}",
        )
    ET.indent(markers)
    output = Path(path)
    with output.open("xb") as stream:
        ET.ElementTree(markers).write(stream, encoding="utf-8", xml_declaration=True)
    return output
