"""Generate a small asymmetric Gaussian phantom; contains no experimental data."""

import argparse
from pathlib import Path

import mrcfile
import numpy as np
import pandas as pd
import starfile
from scipy.spatial.transform import Rotation


def generate(dest):
    dest.mkdir(parents=True, exist_ok=False)
    rng = np.random.default_rng(11)
    box, pixel, count = 64, 2.0, 384
    centers = np.array(
        [[18.0, 25.0, 33.0], [28.0, 43.0, 38.0], [40.0, 32.0, 22.0], [33.0, 19.0, 40.0]]
    )
    weights = np.array([10, 15, 20, 25])
    atoms = np.concatenate([v + rng.normal(size=(w, 3)) for v, w in zip(centers, weights)])
    (dest / "fitted.pdb").write_text(
        "".join(
            f"ATOM  {i:5d}  CA  ALA A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C\n"
            for i, (x, y, z) in enumerate(atoms * pixel, 1)
        )
        + "END\n"
    )
    z, y, x = np.ogrid[:box, :box, :box]
    vol = sum(np.exp(-((x - a) ** 2 + (y - b) ** 2 + (z - c) ** 2) / 8) for a, b, c in atoms)
    with mrcfile.new(dest / "volume.mrc") as m:
        m.set_data(vol.astype("f4"))
        m.voxel_size = pixel
    rotations = Rotation.random(count, random_state=rng)
    y, x = np.ogrid[:box, :box]
    with mrcfile.new_mmap(dest / "particles.mrcs", shape=(count, box, box), mrc_mode=2) as m:
        m.voxel_size = pixel
        for i, r in enumerate(rotations.as_matrix()):
            motion = centers.copy()
            motion[0, 0] += rng.normal(scale=1.5)
            xy = ((motion - box / 2) @ r.T + box / 2)[:, :2]
            m.data[i] = rng.normal(scale=0.15, size=(box, box)) - sum(
                w * np.exp(-((x - a) ** 2 + (y - b) ** 2) / 10) for w, (a, b) in zip(weights, xy)
            )
    psi, tilt, rot = -rotations.as_euler("ZYZ", degrees=True).T
    optics = pd.DataFrame(
        [
            {
                "rlnOpticsGroup": 1,
                "rlnImageSize": box,
                "rlnImagePixelSize": pixel,
                "rlnVoltage": 300.0,
                "rlnSphericalAberration": 0.0,
                "rlnAmplitudeContrast": 1.0,
            }
        ]
    )
    particles = pd.DataFrame(
        {
            "rlnImageName": [f"{i + 1}@particles.mrcs" for i in range(count)],
            "rlnAngleRot": rot,
            "rlnAngleTilt": tilt,
            "rlnAnglePsi": psi,
            "rlnOpticsGroup": 1,
            "rlnRandomSubset": 1 + np.arange(count) % 2,
            "rlnOriginXAngst": 0.0,
            "rlnOriginYAngst": 0.0,
            "rlnDefocusU": 0.0,
            "rlnDefocusV": 0.0,
            "rlnDefocusAngle": 0.0,
        }
    )
    starfile.write({"optics": optics, "particles": particles}, dest / "particles.star")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    generate(parser.parse_args().directory)
