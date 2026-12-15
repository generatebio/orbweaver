import numpy as np
import pytest

from orbweaver.covariance.stage import ProbeGrid


@pytest.mark.parametrize(
    "field,value",
    [
        ("sigma", 0),
        ("pixel_size", 2),
        ("box_size", 64),
        ("positions", [[0, np.nan, 0]]),
        ("n_molecular", 2),
    ],
)
def test_bad_probe_geometry(tmp_path, field, value):
    data = dict(positions=[[1.0, 2.0, 3.0]], sigma=7, n_molecular=1, pixel_size=1, box_size=32)
    np.savez(tmp_path / "probes.npz", **(data | {field: value}))
    with pytest.raises(ValueError):
        ProbeGrid.read(tmp_path / "probes.npz", 32, 1)


def test_reference_archive_reads_only_geometry(tmp_path):
    coords = np.array([[2.0, 1.0, 3.0], [-1.0, 2.0, 3.0]])
    path = tmp_path / "archive.npz"
    np.savez(
        path,
        positions=coords,
        sigma=7,
        box_size=32,
        pixel_size=2,
        n_molecular=1,
        C_probe=np.array([None], dtype=object),
    )
    grid = ProbeGrid.read(path, 32, 2)
    np.testing.assert_array_equal(grid.positions, coords)
    assert grid.n_probes == 2 and grid.sigma == 7
