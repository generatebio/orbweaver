import numpy as np
import pytest

from orbweaver.ensemble.prior import prior_factor
from orbweaver.ensemble.solver import solve
from orbweaver.io.ensemble import read_ca
from orbweaver.probes.forward import ca_forward


def test_signed_scalar_update_preserves_unobservable_direction():
    # Unit prior, J=(1,0), half difference=2 => measurement variance=2.
    # With observation -1 the positive posterior solves x*x + 3*x - 2 = 0.
    obs = [np.array([[v]]) for v in (-1., 1., -3.)]
    prior, cov, info = solve(np.eye(2), np.array([[1., 0.]]), obs)
    np.testing.assert_allclose(prior, np.eye(2))
    np.testing.assert_allclose(cov, np.diag([(np.sqrt(17)-3)/2, 1.]))
    assert info["halfset_noise_variance"] == pytest.approx(2.)
    with pytest.raises(ValueError, match="uncertainty"):
        solve(np.eye(2), np.array([[1., 0.]]), [obs[0]]*3)


def test_anm_rigid_body_nullspace():
    sites = np.array([[0., 0., 0.], [3., 0., 0.], [0., 4., 0.], [0., 0., 3.]])
    factor = prior_factor(sites)
    assert factor.shape == (12, 6)
    np.testing.assert_allclose(factor.T @ np.tile(np.eye(3), (4, 1)), 0, atol=1e-13)
    with pytest.raises(ValueError, match="No ANM contacts"):
        prior_factor(sites, cutoff=1)


def test_forward_jacobian_in_cartesian_order():
    xyz = np.array([[0., 0., 0.], [3., 2., 1.]])
    probes = np.array([[1., 3., 4.], [4., -3., 2.]])
    amp, jac = ca_forward(xyz, probes, 5.)
    def amplitudes(coords):
        d = coords[None, :, :] - probes[:, None, :]
        return (6*np.exp(-(d*d).sum(axis=2)/50)).sum(axis=1)
    np.testing.assert_allclose(amp, amplitudes(xyz), rtol=2e-6)
    for k in range(xyz.size):
        step = np.zeros_like(xyz)
        step.flat[k] = 1e-4
        finite_difference = (amplitudes(xyz+step) - amplitudes(xyz-step))/2e-4
        np.testing.assert_allclose(jac[:, k], finite_difference, atol=2e-7)


def test_atom_keys_preserve_insertion_codes_and_exclude_calcium(tmp_path):
    model = tmp_path / "model.pdb"
    model.write_text(
        "ATOM      1  CA  ALA H   7       1.000   2.000   3.000  1.00 20.00           C\n"
        "ATOM      2  CA  SER H   7A      4.000   5.000   6.000  1.00 20.00           C\n"
        "HETATM    3 CA    CA H 101       7.000   8.000   9.000  1.00 20.00          CA\nEND\n"
    )
    coords, keys = read_ca(model)
    assert keys == [("H", 7, "", "ALA"), ("H", 7, "A", "SER")]
    np.testing.assert_array_equal(coords, [[1, 2, 3], [4, 5, 6]])


def test_ca_excludes_ligand_carbon_but_keeps_selenomethionine(tmp_path):
    model = tmp_path / "ligand.pdb"
    model.write_text(
        "HETATM    1  CA  MSE A  22       1.000   2.000   3.000  1.00 20.00           C\n"
        "HETATM    2  CA  SRO A 501       4.000   5.000   6.000  1.00 20.00           C\nEND\n"
    )
    coords, keys = read_ca(model)
    assert keys == [("A", 22, "", "MSE")]
    np.testing.assert_array_equal(coords, [[1, 2, 3]])


def test_fit_from_raw_checkpoint_without_particles_or_qc(tmp_path):
    from orbweaver.cli import main
    from orbweaver.io import write_probe_covariances

    xyz = np.array([[0, 0, 0], [3, 0, 0], [0, 4, 0], [0, 0, 3]], dtype=float)
    model = tmp_path / "fitted.pdb"
    model.write_text("".join(
        f"ATOM  {i:5d}  CA  ALA H{i:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00           C\n"
        for i, (x, y, z) in enumerate(xyz + 8, 1)) + "END\n")
    pos = np.vstack([xyz, [[1, 2, 1], [-2, 1, 2]]])
    h0 = np.diag([1., 2., 1., 3., 1., 3.])
    h1 = np.diag([2., 1., 4., 1., 2., 5.])
    write_probe_covariances(tmp_path, (h0+h1)/2, h0, h1, positions=pos, n_molecular=5,
                            sigma=3., box_size=16, pixel_size=1., mu_hat=np.array([50.+0j, 2.+1j]),
                            target_indices=np.array([2184, 2185]))
    dest = tmp_path / "fit"
    args = ["ensemble", str(tmp_path), "--model", str(model), "--output", str(dest)]
    assert main(args) == 0
    np.testing.assert_array_equal(np.load(dest/"mean.npy"), xyz+8)
    posterior = np.load(dest/"targets_covariance_3Nx3N.npy")
    assert np.linalg.eigvalsh(posterior)[0] > -1e-10
    assert not np.allclose(posterior, np.load(dest/"prior_covariance_3Nx3N.npy"))
    with pytest.raises(SystemExit):
        main(args)
    # Perturb only the unarchived triangles. They must not leak into the fit
    # through the deflation projector, nor should fitting rewrite the raw checkpoint.
    h0[1, 4], h1[0, 3] = 0.7, -0.5
    np.save(tmp_path/"C_half0.npy", h0)
    np.save(tmp_path/"C_half1.npy", h1)
    second = tmp_path/"second"
    assert main([*args[:-1], str(second)]) == 0
    np.testing.assert_array_equal(np.load(second/"targets_covariance_3Nx3N.npy"), posterior)
    np.testing.assert_array_equal(np.load(tmp_path/"C_half0.npy"), h0)
    np.testing.assert_array_equal(np.load(tmp_path/"C_half1.npy"), h1)
