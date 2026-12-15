import json

import numpy as np
import pytest

from orbweaver.cli import main
from orbweaver.covariance.diagnostics import deflate, mean_amplitudes, measure, nuisance_basis
from orbweaver.io import write_covariance_report, write_probe_covariances


def test_mean_and_projection():
    # A Fourier target one grid point along X; Y and Z offsets must not change the result.
    pos = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 2]], float)
    a = mean_amplitudes(pos, 1., 4, 1., np.array([43]), np.array([1+2j]))
    np.testing.assert_allclose(a, np.exp(-2*np.pi**2/16)*np.array([1, -2, 1]), atol=2e-7)
    q = nuisance_basis(a)
    c = np.diag([2., 5., 7.])
    proj = np.eye(3) - q @ q.T
    np.testing.assert_allclose(deflate(c, q), proj @ c @ proj, atol=1e-14)
    np.testing.assert_allclose(deflate(c, q) @ np.column_stack([a, np.ones(3)]), 0, atol=1e-14)
    for constant in (np.zeros(3), np.ones(3)):
        assert nuisance_basis(constant).shape == (3, 1)


def test_reproducible_rank_is_limited_by_positive_spectrum():
    c = np.diag([5., 4., 3., 2., -1., -2.])
    stats, spectrum, overlap = measure(-c, c, c)
    assert stats["halfset_rank"] == 4
    assert stats["retained_positive_rank"] == 2
    np.testing.assert_allclose(overlap, 1)
    assert spectrum[-1] == -5
    zero = np.zeros((3, 3))
    stats, _, overlap = measure(zero, zero, zero)
    assert stats["halfset_pearson_r"] is None
    assert stats["halfset_rank"] == len(overlap) == 0


def test_report_roundtrip(tmp_path):
    c = np.diag([3., 2., -1.])
    write_probe_covariances(tmp_path, c, c, c*2, positions=np.eye(3), sigma=1.,
                            n_molecular=2, box_size=4, pixel_size=1.,
                            target_indices=np.array([43]), mu_hat=np.array([1+2j]))
    assert main(["covariance-report", str(tmp_path)]) == 0
    dest = tmp_path / "qc"
    page = (dest / "index.html").read_text()
    assert "Do the leading directions agree?" in page
    assert "rank" not in page.lower()
    metrics = json.loads((dest / "metrics.json").read_text())
    assert metrics["raw"]["halfset_pearson_r"] == pytest.approx(1)
    with np.load(dest / "deflated_matrices.npz") as z:
        np.testing.assert_allclose(z["C_half1"], 2*z["C_probe"])
    for path in ("matrices.png", "deflated_detail.png", "diagnostics.png"):
        assert (dest / path).read_bytes().startswith(b"\x89PNG")
        assert path in (dest / "index.html").read_text()
    with pytest.raises(FileExistsError):
        write_covariance_report(tmp_path, dest)
    np.save(tmp_path / "C_half0.npy", np.zeros((4, 4)))
    with pytest.raises(ValueError, match="three finite"):
        write_covariance_report(tmp_path, tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
