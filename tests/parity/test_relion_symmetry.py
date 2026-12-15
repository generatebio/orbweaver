"""Optional operator-set oracle; RELION is not a runtime dependency."""

import os
import re
import subprocess

import numpy as np
import pytest

from orbweaver.io.symmetry import point_group


@pytest.mark.parametrize("name", ["C1", "C3", "D1", "D4", "D7", "T", "O", "I", "I1", "I2", "I3", "I4"])
def test_relion_operators(name):
    exe = os.getenv("ORBWEAVER_RELION_REFINE")
    if not exe:
        pytest.skip("set ORBWEAVER_RELION_REFINE to relion_refine")
    text = subprocess.check_output([exe, "--sym", name, "--print_symmetry_ops"], text=True, timeout=90)
    lines = text.splitlines()
    ref = np.array([[list(map(float, row.split())) for row in lines[i+1:i+4]]
                    for i, line in enumerate(lines) if re.fullmatch(r"\s*R\(\d+\)=\s*", line)])
    _, ours = point_group(name)
    assert ours.shape == ref.shape
    distance = np.abs(ours[:, None] - ref[None]).max(axis=(-1, -2))
    # RELION prints some entries to only five decimal places.
    close = distance < 2e-5
    assert np.all(close.sum(axis=0) == 1) and np.all(close.sum(axis=1) == 1), distance.min(axis=1).max()
