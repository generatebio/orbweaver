"""Known asymmetric phantom: independent analytic projections, no backprojector in data generation."""

import json

import mrcfile
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from orbweaver.cli import main
from orbweaver.validation import validate


def _pdb(path, coords):
    path.write_text(
        "".join(
            f"ATOM  {i:5d}  CA  ALA A{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C\n"
            for i, (x, y, z) in enumerate(coords, 1)
        )
        + "END\n"
    )


@pytest.fixture
def scene(tmp_path):
    rng = np.random.default_rng(11)
    n, px, count = 64, 2.0, 96
    centers = np.array([[18.0, 25.0, 33.0], [28, 43, 38], [40, 32, 22], [33, 19, 40]])
    atoms = np.concatenate([v + rng.normal(0, 1, size=(10 + i * 5, 3)) for i, v in enumerate(centers)])
    _pdb(tmp_path / "fitted.pdb", atoms * px)
    z, y, x = np.indices((n,) * 3)
    vol = sum(np.exp(-((x - a) ** 2 + (y - b) ** 2 + (z - c) ** 2) / 8) for a, b, c in atoms)
    rotations = Rotation.random(count, random_state=rng).as_matrix()
    iy, ix = np.indices((n, n))
    images = []
    for r in rotations:
        xy = ((centers - n // 2) @ r.T + n // 2)[:, :2]
        # Constant CTF -1; parameters below realize this without using the implementation.
        images.append(
            -sum(
                (10 + 5 * j) * np.exp(-((ix - a) ** 2 + (iy - b) ** 2) / 10)
                for j, (a, b) in enumerate(xy)
            )
        )
    for name, data in (("particles.mrcs", images), ("volume.mrc", vol)):
        with mrcfile.new(tmp_path / name) as m:
            m.set_data(np.asarray(data, "f4"))
            m.voxel_size = px
    meta = {
        "rotations": rotations.astype("f4"),
        "half_set_assignments": np.arange(count) % 2,
        "pixel_size": [px],
        "box_size": [n],
        "n_particles": [count],
    }
    for key, value in (
        ("voltage", 300),
        ("cs", 0),
        ("amplitude_contrast", 1),
        ("defocus_u", 0),
        ("defocus_v", 0),
        ("astigmatism_angle", 0),
        ("phase_shift", 0),
    ):
        meta[key] = np.full(count, value, dtype="f4")
    np.savez(tmp_path / "metadata.npz", **meta)
    return tmp_path, atoms * px


def test_pass_and_model_misplacement(scene, capsys):
    root, atoms = scene
    assert (
        main(
            [
                "validate",
                "--workdir",
                str(root),
                "--model",
                str(root / "fitted.pdb"),
                "--output",
                str(root / "out"),
            ]
        )
        == 0
    )
    r = json.loads((root / "out/report.json").read_text())
    assert r["status"] == "pass"
    summary = (root / "out/summary.txt").read_text()
    assert summary in capsys.readouterr().out
    assert "No gross frame mismatch detected" in summary
    assert "Backprojection-to-reference FSC" in summary
    assert "96 of 96 original images" in summary
    assert r["sample"]["requested_limit"] == 8192
    assert r["particles"]["com_distance_A"] < 5
    assert r["model_check"]["com_distance_A"] < 5
    _pdb(root / "shifted.pdb", atoms + [24, 18, -12])
    r = validate(root, root / "shifted.pdb", root / "wrong")
    assert (r["particles"]["status"], r["model_check"]["status"]) == ("pass", "fail")


@pytest.mark.parametrize("problem", ["invert", "translate", "no_signal"])
def test_particle_problems(scene, problem):
    root, _ = scene
    if problem == "translate":
        # Shift the target without modifying the observations.
        with mrcfile.open(root / "volume.mrc", mode="r+") as m:
            m.data[:] = np.roll(m.data, (5, -6, 7), axis=(0, 1, 2))
    else:
        with mrcfile.open(root / "particles.mrcs", mode="r+") as m:
            m.data[:] *= -1 if problem == "invert" else 0
    r = validate(root, root / "fitted.pdb", root / "out")["particles"]
    if problem == "no_signal":
        assert r["status"] == "inconclusive"
        assert "All available images were used" in (root / "out/summary.txt").read_text()
    else:
        assert r["status"] == "fail"
        assert r["diagnostic_only"]["check"] == (
            "contrast polarity" if problem == "invert" else "origin offset"
        )


def test_raw_source_matches_subset_and_keeps_source_indices(scene):
    from orbweaver.io.particles import CTF_FIELDS, ParticleTable
    from orbweaver.validation import validate_source

    root, _ = scene
    with np.load(root / "metadata.npz") as meta:
        n = len(meta["rotations"])
        table = ParticleTable(
            (root / "particles.mrcs",),
            np.zeros(n, int),
            np.arange(n),
            np.arange(n),
            meta["rotations"],
            np.zeros((n, 2)),
            np.ones(n),
            meta["half_set_assignments"],
            {k: meta[k] for k in CTF_FIELDS},
            64,
            2.0,
            {"format": "test"},
        )
    a = validate(root, root / "fitted.pdb", root / "prepared", particles=56, seed=5)
    b = validate_source(
        table, root / "volume.mrc", root / "fitted.pdb", root / "native", particles=56, seed=5
    )
    assert b["status"] == a["status"] == "pass"
    assert (
        a["sample"]
        == b["sample"]
        == {
            "requested_limit": 56,
            "used_by_half": [28, 28],
            "available_by_half": [48, 48],
        }
    )
    assert b["source_rows_by_half"] == a["image_indices_by_half"]
    np.testing.assert_allclose(
        a["curves"]["particle_to_map"][1:12], b["curves"]["particle_to_map"][1:12], atol=1e-5
    )


def test_consistently_rotated_poses_break_only_particle_check(scene):
    root, _ = scene
    with np.load(root / "metadata.npz") as src:
        meta = dict(src)
    meta["rotations"] = (
        meta["rotations"] @ Rotation.from_euler("z", 90, degrees=True).as_matrix()
    ).astype("f4")
    np.savez(root / "metadata.npz", **meta)
    r = validate(root, root / "fitted.pdb", root / "wrong-pose")
    assert (r["particles"]["status"], r["model_check"]["status"]) == ("fail", "pass")


def test_missing_half_never_passes(scene):
    root, _ = scene
    with np.load(root / "metadata.npz") as src:
        meta = dict(src)
    meta["half_set_assignments"][:] = 0
    np.savez(root / "metadata.npz", **meta)
    result = validate(root, root / "fitted.pdb", root / "single-half")
    assert result["status"] == "inconclusive"
    assert result["particles"]["supported_shells"] == 0
    summary = (root / "single-half/summary.txt").read_text()
    assert "Check the original half-set assignments" in summary
    assert "Try --particles" not in summary


def test_small_subset_suggests_larger_sample(scene):
    root, _ = scene
    result = validate(root, root / "fitted.pdb", root / "small", particles=12)
    assert result["particles"]["status"] == "inconclusive"
    summary = (root / "small/summary.txt").read_text()
    assert "12 of 96 original images" in summary
    assert "Try --particles 48" in summary


@pytest.mark.parametrize("fmt", ["star", "cs"])
def test_native_cli(scene, fmt):
    root, _ = scene
    with np.load(root / "metadata.npz") as z:
        meta = dict(z)
    n = len(meta["rotations"])
    rot = Rotation.from_matrix(meta["rotations"])
    args = [
        "validate",
        "--project-root",
        str(root),
        "--model",
        str(root / "fitted.pdb"),
        "--volume",
        str(root / "volume.mrc"),
        "--particles",
        "64",
        "--output",
        str(root / "result"),
    ]
    if fmt == "star":
        import pandas as pd
        import starfile

        angles = -rot.as_euler("ZYZ", degrees=True)
        p = pd.DataFrame(
            {
                "rlnImageName": [f"{i + 1}@particles.mrcs" for i in range(n)],
                "rlnOpticsGroup": 1,
                "rlnAnglePsi": angles[:, 0],
                "rlnAngleTilt": angles[:, 1],
                "rlnAngleRot": angles[:, 2],
                "rlnOriginXAngst": 0,
                "rlnOriginYAngst": 0,
                "rlnDefocusU": 0,
                "rlnDefocusV": 0,
                "rlnDefocusAngle": 0,
                "rlnRandomSubset": meta["half_set_assignments"] + 1,
            }
        )
        optics = pd.DataFrame(
            [
                {
                    "rlnOpticsGroup": 1,
                    "rlnImageSize": 64,
                    "rlnImagePixelSize": 2,
                    "rlnVoltage": 300,
                    "rlnSphericalAberration": 0,
                    "rlnAmplitudeContrast": 1,
                }
            ]
        )
        path = root / "views.star"
        starfile.write({"optics": optics, "particles": p}, path)
        args.extend(["--star", str(path), "--image-sign", "1"])
    else:
        from cryosparc.dataset import Dataset

        cols = {
            "uid": np.arange(n, dtype="u8"),
            "blob/path": ["particles.mrcs"] * n,
            "blob/idx": np.arange(n, dtype="u4"),
            "blob/shape": np.full((n, 2), 64, "u4"),
            "blob/psize_A": np.full(n, 2, "f4"),
            "blob/sign": np.ones(n, "f4"),
            "alignments3D/psize_A": np.full(n, 2, "f4"),
            "alignments3D/shift": np.zeros((n, 2), "f4"),
            "alignments3D/pose": rot.inv().as_rotvec().astype("f4"),
            "alignments3D/split": meta["half_set_assignments"].astype("u4"),
        }
        for key, val in (
            ("df1_A", 0),
            ("df2_A", 0),
            ("df_angle_rad", 0),
            ("accel_kv", 300),
            ("cs_mm", 0),
            ("amp_contrast", 1),
        ):
            cols["ctf/" + key] = np.full(n, val, "f4")
        path = root / "views.cs"
        Dataset(cols).save(path)
        args.extend(["--cs", str(path)])
    assert main(args) == 0
    r = json.loads((root / "result/report.json").read_text())
    assert sum(map(len, r["source_rows_by_half"])) == 64
