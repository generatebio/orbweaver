"""Model order and on-disk outputs for a Cartesian C-alpha ensemble."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import gemmi
import numpy as np


def read_ca(path):
    model = gemmi.read_structure(str(path))
    if len(model) != 1:
        raise ValueError("Supply a single fitted protein model")
    keys, positions = [], []
    for chain in model[0]:
        for residue in chain:
            # Some ligands (e.g. serotonin in 6Y5A) also have a carbon named CA.
            if not gemmi.find_tabulated_residue(residue.name).is_amino_acid():
                continue
            for atom in residue:
                if atom.name != "CA" or atom.element.name != "C" or atom.altloc not in ("\0", "A"):
                    continue
                keys.append((chain.name, residue.seqid.num, residue.seqid.icode.strip(), residue.name))
                positions.append(list(atom.pos))
    if not keys or not np.isfinite(positions).all() or len(set(keys)) != len(keys):
        raise ValueError("Expected unique, finite C-alpha sites in model order")
    # The reference parser stores float32 coordinates before Cartesian calculations.
    return np.asarray(positions, dtype=np.float32).astype(float), keys


def publish(output, mean, keys, prior, posterior, report):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".ow-ensemble-") as tmp:
        stage = Path(tmp) / "ensemble"
        stage.mkdir()
        np.save(stage / "mean.npy", mean)
        np.save(stage / "prior_covariance_3Nx3N.npy", prior)
        np.save(stage / "targets_covariance_3Nx3N.npy", posterior)
        (stage / "atoms.json").write_text(json.dumps([
            dict(chain=c, residue_id=i, insertion_code=ins, residue_name=r, atom="CA")
            for c, i, ins, r in keys], indent=2) + "\n")
        (stage / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        stage.rename(output)
