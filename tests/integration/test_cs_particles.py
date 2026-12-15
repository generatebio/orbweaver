"""Generated two-stack fixture, deliberately not in stack order."""

from dataclasses import replace
import json

from cryosparc.dataset import Dataset
import mrcfile
import numpy as np
import pytest

from orbweaver.io.cryosparc import read_cryosparc
from orbweaver.io.prepare import prepare_particles
from orbweaver.io.workdir import open_prepared


@pytest.fixture()
def inputs(tmp_path):
    n = 3
    ds = Dataset({
        "uid": np.array([4, 2, 9], dtype="u8"),
        "alignments3D/pose": np.zeros((n, 3), "f4"),
        "alignments3D/shift": np.array([[1, 0], [0, 1], [0, 0]], "f4"),
        "alignments3D/psize_A": np.full(n, 2, "f4"),
        "alignments3D/split": np.array([0, 1, 1], "u4"),
    })
    cols = dict(uid=ds["uid"])
    cols.update({"blob/path": ["a.mrcs", "b.mrcs", "a.mrcs"],
                 "blob/idx": np.array([1, 0, 0], "u4"),
                 "blob/shape": np.full((n, 2), 8, "u4"),
                 "blob/sign": np.array([-1, 1, 1], "f4"),
                 "blob/psize_A": np.ones(n, "f4")})
    for name, value in (("df1_A", 15000), ("df2_A", 14000), ("df_angle_rad", 0.3),
                        ("accel_kv", 300), ("cs_mm", 2.7), ("amp_contrast", 0.1)):
        cols["ctf/" + name] = np.full(n, value, "f4")
    ds.save(tmp_path / "particles.cs")
    Dataset(cols).take([2, 0, 1]).save(tmp_path / "locations.cs")
    for name, shape in (("a.mrcs", (2, 8, 8)), ("b.mrcs", (8, 8)), ("map.mrc", (8, 8, 8))):
        a = np.zeros(shape, "f4")
        if name == "a.mrcs":
            a[0] = 4
            a[1, 3, 3] = -5
        elif name == "b.mrcs":
            a[3, 3] = 7
        else:
            a.fill(1)
        with mrcfile.new(tmp_path / name) as m:
            m.set_data(a)
            m.voxel_size = 1
    table = read_cryosparc(tmp_path / "particles.cs", project_root=tmp_path,
                           passthrough=tmp_path / "locations.cs")
    return table, tmp_path / "map.mrc"


def test_workflow_prepares_split_cryosparc_metadata(inputs, tmp_path):
    from orbweaver.workflow.run import run

    config = tmp_path / "run.yaml"
    config.write_text(json.dumps(dict(
        output="out", inputs=dict(cryosparc="particles.cs", passthrough="locations.cs",
                                  project_root=".", volume="map.mrc", model="fitted.pdb"),
        prepare=dict(box_size=8, symmetry="C3"))))
    assert run(config, through="prepare") == {"prepare": "computed"}
    work = open_prepared(tmp_path/"out/prepare")
    assert work.n_images == 3 and work.n_poses == 9
    assert run(config, through="prepare") == {"prepare": "reused"}


def test_pixels_units_frame_and_pooling(inputs, tmp_path):
    table, volume = inputs
    np.testing.assert_array_equal(table.shifts_A, [[2, 0], [0, 2], [0, 0]])
    np.testing.assert_allclose(table.ctf["astigmatism_angle"], np.degrees(0.3))
    expected = np.zeros((3, 8, 8), "f4")
    expected[0, 3, 5], expected[1, 5, 3], expected[2] = 5, 7, 4
    for batch in (1, 4):
        w = prepare_particles(table, volume, tmp_path / str(batch), box_size=8,
                              batch_size=batch, cyclic_order=3)
        with mrcfile.mmap(w.stack) as m:
            np.testing.assert_allclose(m.data, expected, atol=2e-6)
        assert (w.n_images, w.n_poses) == (3, 9)
        np.testing.assert_array_equal(w.halves, np.repeat(table.halves, 3))
        np.testing.assert_array_equal(w.image_indices, np.repeat(np.arange(3), 3))
        np.testing.assert_array_equal(w.symmetry_mate, np.tile(np.arange(3), 3))
        np.testing.assert_allclose(w.rotations[1, :, 0], [-0.5, 3**0.5/2, 0])
        with pytest.raises(FileExistsError):
            prepare_particles(table, volume, w.root, box_size=8)


def test_crop_and_rigid_translation(inputs, tmp_path):
    table, volume = inputs
    w = prepare_particles(table, volume, tmp_path / "crop", box_size=4,
                          frame=(np.eye(3), [2, 0, 0]))
    assert w.pixel_size == 2
    with mrcfile.mmap(w.stack) as m:
        np.testing.assert_allclose(m.data[2], 4)
        assert np.unravel_index(m.data[0].argmax(), (4, 4))[1] in (3, 0)
    with mrcfile.mmap(w.volume) as m:
        np.testing.assert_allclose(m.data, 1)


@pytest.mark.parametrize("case", ["bad_index", "missing_stack", "invalid_half", "duplicate_image"])
def test_no_partial_workdir(inputs, tmp_path, case):
    table, volume = inputs
    if case == "bad_index":
        table = replace(table, indices=np.array([2, 0, 0]))
    elif case == "missing_stack":
        (tmp_path / "b.mrcs").unlink()
    elif case == "invalid_half":
        table = replace(table, halves=np.array([0, 1, 2]))
    else:
        table = replace(table, indices=np.zeros(3, dtype=int))
    with pytest.raises(ValueError):
        prepare_particles(table, volume, tmp_path / "failed", box_size=4)
    assert not (tmp_path / "failed").exists()
    assert not list(tmp_path.glob(".orbweaver-import-*"))


def test_invalid_grouping(inputs, tmp_path):
    w = prepare_particles(*inputs, tmp_path / "prepared", box_size=4, cyclic_order=3)
    path = w.root / "metadata.npz"
    with np.load(path) as z:
        arrays = dict(z)
    arrays["half_set_assignments"][1] = 1
    np.savez(path, **arrays)
    with pytest.raises(ValueError, match="cross half sets"):
        open_prepared(w.root)


@pytest.mark.parametrize("group,order", [("D3", 6), ("T", 12), ("O", 24), ("I4", 60)])
def test_point_group_preparation(inputs, tmp_path, group, order):
    table, volume = inputs
    w = prepare_particles(table, volume, tmp_path / group, box_size=4, symmetry=group)
    assert (w.n_images, w.n_poses) == (3, 3*order)
    np.testing.assert_array_equal(w.image_indices, np.repeat(np.arange(3), order))
    np.testing.assert_array_equal(w.particle_group_ids, w.image_indices)
    np.testing.assert_array_equal(w.halves, table.halves[w.image_indices])
    log = json.loads((w.root / "import_log.json").read_text())
    assert log["symmetry"] == group and log["cyclic_order"] is None
    ops = np.asarray(log["symmetry_operators"])
    expected = table.rotations[w.image_indices] @ ops[w.symmetry_mate]
    np.testing.assert_array_equal(w.rotations, expected.astype("f4"))


def test_conflicting_group_options(inputs, tmp_path):
    with pytest.raises(ValueError, match="either symmetry or cyclic_order"):
        prepare_particles(*inputs, tmp_path / "bad", box_size=4, symmetry="D2", cyclic_order=2)


def test_ctf_compatibility_is_explicit(inputs, tmp_path):
    ds = Dataset.load(tmp_path / "locations.cs")
    ds.add_fields([("ctf/tilt_A", "f4", (2,))])
    ds["ctf/tilt_A"][:] = 0.5
    ds.save(tmp_path / "optics.cs")
    kwargs = dict(project_root=tmp_path, passthrough=tmp_path / "optics.cs")
    with pytest.raises(ValueError, match="Nonzero higher-order optics"):
        read_cryosparc(tmp_path / "particles.cs", **kwargs)
    t = read_cryosparc(tmp_path / "particles.cs", basic_ctf_only=True, **kwargs)
    assert t.provenance["omitted_optics"] == ["ctf/tilt_A"]


def test_missing_companion_uid(inputs, tmp_path):
    Dataset.load(tmp_path / "locations.cs").take([0, 2]).save(tmp_path / "partial.cs")
    with pytest.raises(ValueError, match="companion UID"):
        read_cryosparc(tmp_path / "particles.cs", project_root=tmp_path,
                       passthrough=tmp_path / "partial.cs")


def test_wrong_map_origin_and_truncated_prepared_stack(inputs, tmp_path):
    table, volume = inputs
    w = prepare_particles(table, volume, tmp_path / "prepared", box_size=8)
    with w.stack.open("r+b") as f:
        f.truncate(w.stack.stat().st_size - 4)
    with pytest.raises(ValueError, match="Truncated"):
        open_prepared(w.root)
    with mrcfile.open(volume, mode="r+") as m:
        m.header.origin.x = 2
    with pytest.raises(ValueError, match="origin"):
        prepare_particles(table, volume, tmp_path / "wrong-frame", box_size=8)
