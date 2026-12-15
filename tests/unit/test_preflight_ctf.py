import numpy as np

from orbweaver.validation.backprojection import image_ctf


def test_reference_ctf_polarity_astigmatism_and_phase():
    # Tabulated from the production compute_ctf on a centered 64x64 grid at 2 A/px.
    p = {
        k: np.array([v])
        for k, v in {
            "defocus_u": 12000,
            "defocus_v": 15500,
            "astigmatism_angle": 32,
            "voltage": 200,
            "cs": 2.7,
            "amplitude_contrast": 0.1,
            "phase_shift": 15,
        }.items()
    }
    x, y = np.array([0, 6, 1, 8]) / 128, np.array([0, 1, 6, -6]) / 128
    actual = image_ctf(p, 0, x * x + y * y, np.arctan2(y, x))
    np.testing.assert_allclose(actual, [-0.3541143, -0.52812827, -0.29375663, -0.9605399], atol=1e-6)
