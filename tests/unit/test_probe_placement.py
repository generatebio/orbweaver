import xml.etree.ElementTree as ET

import mrcfile
import numpy as np
import pytest

from orbweaver.cli import main
from orbweaver.io.probes import place_map_probes
from orbweaver.probes.geometry import ProbeGrid, probes_from_map


def density():
    z, y, x = np.ogrid[:32, :32, :32]
    return np.exp(-((x-23)**2 + (y-16)**2 + (z-9)**2)/16).astype("f4")


def test_geometry_shell_and_axes():
    v = density()
    core = probes_from_map(v, 1., grid_spacing=2.)
    both = probes_from_map(v, 1., grid_spacing=2., include_solvent=True)
    assert both.n_probes > both.n_molecular == core.n_probes
    np.testing.assert_array_equal(both.positions[:both.n_molecular], core.positions)
    assert len(np.unique(both.positions, axis=0)) == both.n_probes
    np.testing.assert_allclose(core.positions.mean(axis=0), [7, 0, -7], atol=1)
    assert np.all(core.positions % 2 == 0)


def test_standalone_outputs_use_map_frame(tmp_path):
    volume = tmp_path / "map.mrc"
    with mrcfile.new(volume) as m:
        m.set_data(density())
        m.voxel_size = 1
        m.header.origin.x = 5
    dest = tmp_path / "placement"
    assert main(["place-probes", "--volume", str(volume), "--output", str(dest)]) == 0
    loaded = ProbeGrid.read(dest / "probes.npz", 32, 1.)
    marks = ET.parse(dest / "probes.cmm").getroot().findall("marker")
    xyz = [[float(marker.attrib[k]) for k in "xyz"] for marker in marks]
    np.testing.assert_allclose(xyz, loaded.positions + [21., 16., 16.])
    model = tmp_path / "fitted.pdb"
    x, y, z = xyz[0]
    model.write_text(f"ATOM      1  CA  ALA A   1    {x:8.3f}{y:8.3f}{z:8.3f}"
                     "  1.00 20.00           C\nEND\n")
    grid, _ = place_map_probes(volume, model=model, chains=["A"], distance=.1)
    np.testing.assert_array_equal(grid.positions, loaded.positions[:1])
    with pytest.raises(ValueError, match="Unknown model chains"):
        place_map_probes(volume, model=model, chains=["X"])
    with pytest.raises(SystemExit):
        main(["place-probes", "--volume", str(volume), "--output", str(dest)])


def test_invalid_placement():
    with pytest.raises(ValueError, match="Constant map"):
        probes_from_map(np.ones((12,)*3), 1)
    with pytest.raises(ValueError, match="No probes"):
        probes_from_map(density(), 1, grid_spacing=40)
    with pytest.raises(ValueError, match="Invalid probe settings"):
        probes_from_map(density(), 1, grid_spacing=0)
