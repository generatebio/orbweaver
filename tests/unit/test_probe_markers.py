import xml.etree.ElementTree as ET

import numpy as np
import pytest

from orbweaver.io import write_probe_markers


def test_overlay_preserves_frame_order_width_and_class(tmp_path):
    path = tmp_path / "probes.cmm"
    offsets = np.array([[1, -2, 3], [-4, 5, -6]])
    opts = dict(origin_xyz_A=(10, 20, 30), sigma_A=7, n_molecular=1)
    assert write_probe_markers(path, offsets, **opts) == path
    a, b = ET.parse(path).getroot().findall("marker")
    for marker, expected in [(a, (11, 18, 33)), (b, (6, 25, 24))]:
        assert tuple(float(marker.get(k)) for k in "xyz") == expected
        assert float(marker.get("radius")) == 7
    assert (a.get("id"), b.get("id")) == ("1", "2")
    assert (a.get("note"), b.get("note")) == ("Molecular probe 0", "Solvent probe 1")
    assert a.get("r") != b.get("r")
    with pytest.raises(FileExistsError):
        write_probe_markers(path, offsets, **opts)


@pytest.mark.parametrize(
    "invalid",
    [
        {"origin_xyz_A": (0, 0)},
        {"sigma_A": -1},
        {"n_molecular": 4},
        {"positions_A": [[0, 0, np.nan]]},
    ],
)
def test_invalid_geometry_writes_nothing(tmp_path, invalid):
    args = dict(positions_A=[[0, 0, 0]], origin_xyz_A=(0, 0, 0), sigma_A=7, n_molecular=1)
    path = tmp_path / "probes.cmm"
    with pytest.raises(ValueError):
        write_probe_markers(path, **(args | invalid))
    assert not path.exists()
