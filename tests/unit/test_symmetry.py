import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from orbweaver.io.symmetry import expand_poses, point_group


@pytest.mark.parametrize("name,size", [("C1", 1), ("C13", 13), ("D1", 2), ("D7", 14), ("T", 12),
                                      ("O", 24), ("I1", 60), ("I2", 60), ("I3", 60), ("I4", 60)])
def test_proper_rotation_group(name, size):
    label, ops = point_group(name.lower())
    assert label == name and ops.shape == (size, 3, 3)
    np.testing.assert_array_equal(ops[0], np.eye(3))
    np.testing.assert_allclose(np.linalg.det(ops), 1, atol=1e-12, rtol=0)
    assert np.max(np.abs(ops @ ops.transpose(0, 2, 1) - np.eye(3))) < 1e-12
    for op in ops:
        products = op @ ops
        matches = np.max(np.abs(products[:, None] - ops), axis=(2, 3)) < 1e-12
        assert np.all(matches.sum(axis=0) == 1) and np.all(matches.sum(axis=1) == 1)


def test_cyclic_order_and_right_action():
    angles = np.arange(3)[:, None] * 360/3
    expected = Rotation.from_euler("z", angles, degrees=True).as_matrix()
    _, ops = point_group("C3")
    np.testing.assert_array_equal(ops, expected)
    r = Rotation.from_rotvec([[0.3, 0.4, 0.1]]).as_matrix().astype("f4")
    np.testing.assert_array_equal(expand_poses(r, ops), (r @ expected).astype("f4"))


@pytest.mark.parametrize("bad", ["C0", "D-1", "C2v", "I5", "H3", "Oh", 3, "", None])
def test_reject_invalid_or_improper_groups(bad):
    with pytest.raises(ValueError, match="point group"):
        point_group(bad)
