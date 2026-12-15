"""Public, generated RELION input with interleaved optics groups and MRC slices."""

import mrcfile
import numpy as np
import pandas as pd
import pytest
import starfile

from orbweaver.io import prepare_particles, read_relion


@pytest.fixture
def blocks():
    optics = pd.DataFrame(
        {
            "rlnOpticsGroup": [5, 2],
            "rlnImageSize": [8, 8],
            "rlnImagePixelSize": [2.0, 2.0],
            "rlnVoltage": [300, 200],
            "rlnSphericalAberration": [2.7, 2.0],
            "rlnAmplitudeContrast": [0.1, 0.07],
            "rlnImageDimensionality": [2, 2],
        }
    )
    particles = pd.DataFrame(
        {
            "rlnImageName": ["2@data/stack a.mrcs", "1@data/b.mrcs", "1@data/stack a.mrcs"],
            "rlnOpticsGroup": [2, 5, 2],
            "rlnAngleRot": [0, 0, 0],
            "rlnAngleTilt": [0, 90, 180],
            "rlnAnglePsi": [90.0, 0.0, 0.0],
            "rlnOriginXAngst": [2, -4, 0],
            "rlnOriginYAngst": [-2, 2, 0],
            "rlnRandomSubset": [2, 1, 1],
            "rlnDefocusU": [11000, 12000, 13000],
            "rlnDefocusV": [15000, 16000, 17000],
            "rlnDefocusAngle": [1, 12, 130],
        }
    )
    return {"optics": optics, "particles": particles}


def test_prepare_relion(blocks, tmp_path):
    (tmp_path / "data").mkdir()
    for name, arr in (("stack a.mrcs", np.zeros((2, 8, 8), "f2")), ("b.mrcs", np.zeros((8, 8), "f4"))):
        arr[..., 2, 3] = -2
        with mrcfile.new(tmp_path / "data" / name) as m:
            m.set_data(arr)
            m.voxel_size = 2
    with mrcfile.new(tmp_path / "map.mrc") as m:
        m.set_data(np.ones((8, 8, 8), "f4"))
        m.voxel_size = 2
    starfile.write(blocks, tmp_path / "refine.star")
    table = read_relion(tmp_path / "refine.star", project_root=tmp_path, image_sign=-1)
    np.testing.assert_array_equal(table.ctf["voltage"], [200, 300, 200])
    np.testing.assert_array_equal(table.ctf["phase_shift"], 0)
    np.testing.assert_allclose(table.rotations[0] @ [1, 0, 0], [0, -1, 0], atol=1e-7)
    np.testing.assert_array_equal(table.indices, [1, 0, 0])
    out = prepare_particles(table, tmp_path / "map.mrc", tmp_path / "prepared", box_size=8)
    expect = np.zeros((3, 8, 8), dtype="f4")
    expect[[0, 1, 2], [1, 3, 2], [4, 1, 3]] = 2
    with mrcfile.mmap(out.stack) as m:
        np.testing.assert_allclose(m.data, expect, atol=1e-6)
    np.testing.assert_array_equal(out.halves, [1, 0, 0])


@pytest.mark.parametrize(
    "block,key,value,reason",
    [
        ("optics", "rlnOpticsGroup", [2, 2], "optics group"),
        ("particles", "rlnOpticsGroup", [2, 3, 5], "optics group"),
        ("optics", "rlnImagePixelSize", [2.0, 1.0], "sampling grid"),
        ("optics", "rlnImageDimensionality", [2, 3], "2D particle"),
        ("particles", "rlnRandomSubset", [0, 1, 1], "RandomSubset"),
        ("particles", "rlnImageName", ["0@a", "1@a", "2@a"], "start at one"),
        ("particles", "rlnImageName", ["a", "1@a", "2@a"], "one-based"),
        ("particles", "rlnImageName", ["1@a", "1@a", "2@a"], "Duplicate source image"),
        ("optics", "rlnCtfDataAreCtfPremultiplied", [0, 1], "preprocessed"),
        ("particles", "rlnOriginX", [0, 0, 0], "pixel origins"),
    ],
)
def test_reject_unsupported(blocks, tmp_path, block, key, value, reason):
    blocks[block][key] = value
    starfile.write(blocks, tmp_path / "bad.star")
    with pytest.raises(ValueError, match=reason):
        read_relion(tmp_path / "bad.star", project_root=tmp_path, image_sign=1, basic_ctf_only=True)


def test_optics_omission_requires_acknowledgment(blocks, tmp_path):
    blocks["optics"]["rlnEvenZernike"] = ["[0,0]", "[0.01,0]"]
    starfile.write(blocks, tmp_path / "input.star")
    kwargs = {"project_root": tmp_path, "image_sign": 1}
    with pytest.raises(ValueError, match="basic_ctf_only"):
        read_relion(tmp_path / "input.star", **kwargs)
    table = read_relion(tmp_path / "input.star", basic_ctf_only=True, **kwargs)
    assert table.provenance["omitted_optics"] == ["rlnEvenZernike"]


def test_missing_split_is_not_invented(blocks, tmp_path):
    del blocks["particles"]["rlnRandomSubset"]
    starfile.write(blocks, tmp_path / "input.star")
    with pytest.raises(ValueError, match="rlnRandomSubset"):
        read_relion(tmp_path / "input.star", project_root=tmp_path, image_sign=1)


def test_conflicting_phase_shift_is_not_silently_overridden(blocks, tmp_path):
    blocks["optics"]["rlnPhaseShift"] = [1.0, 2.0]
    path = tmp_path / "input.star"
    starfile.write(blocks, path)
    table = read_relion(path, project_root=tmp_path, image_sign=1)
    np.testing.assert_array_equal(table.ctf["phase_shift"], [2.0, 1.0, 2.0])
    blocks["particles"]["rlnPhaseShift"] = [0.0, 0.0, 0.0]
    starfile.write(blocks, path, overwrite=True)
    with pytest.raises(ValueError, match="Conflicting.*rlnPhaseShift"):
        read_relion(path, project_root=tmp_path, image_sign=1)
