<div align="center">
  <h1>Orbweaver</h1>
  <p><strong>Inferring atomic conformational ensembles from cryo-EM particles</strong></p>
  <p>
    <a href="#tutorial">Tutorial</a> &nbsp;·&nbsp;
    <a href="#installation">Install</a> &nbsp;·&nbsp;
    <a href="#documentation">Docs</a> &nbsp;·&nbsp;
    <a href="#license">License</a>
  </p>
  <picture>
    <source media="(prefers-reduced-motion: reduce)" srcset="docs/media/antibody-ensembles.png">
    <img src="docs/media/antibody-ensembles.gif" width="960" alt="Three antibody binding sites viewed from the antigen side. The colored loops fluctuate against a pale framework.">
  </picture>
  <p><sub>Pritumumab · Avelumab precursor · Bersanlimab<br>Binding-site fluctuations sampled from inferred ensembles.</sub></p>
</div>

Starting from the same cryo-EM particle images used to determine a protein’s
average structure, Orbweaver quantifies **how much each region fluctuates and
which regions move together**. The result is a Gaussian ensemble of Cα positions
that you can sample, visualize, and compare across proteins or experimental
conditions.

## Tutorial

This interactive tutorial walks through a complete Orbweaver workflow using
public data for the **5-HT3A serotonin receptor**
([EMPIAR-10381](https://www.ebi.ac.uk/empiar/EMPIAR-10381/)). Comparing the
receptor with and without serotonin, we ask: **does the part of the pore
that widens most also become more flexible?**

Starting from refined particles and fitted atomic models, you’ll verify
coordinate alignment, run Orbweaver on both states, inspect the measured
density covariances, and use the inferred atomic ensembles to quantify
pore-width fluctuations along the channel.

[Download the tutorial](Orbweaver%20Tutorial.html?raw=true) and open it in
a browser to explore the results offline without a GPU—including interactive
covariance matrices that map probe pairs directly onto the receptor. To rerun
the analysis from scratch, use the included scripts on a Linux machine with
an NVIDIA GPU (CUDA 12) and at least 250 GiB of free disk space.

## Installation

Start in the repository root on **Linux** with **Python 3.11 or newer**.
Full inference requires an NVIDIA GPU, the CUDA 12 toolkit with `nvcc`,
and a compatible C++ compiler.

### Set up Python

Check `python3 --version`, then create an isolated environment:

```bash
python3 -m venv .venv && source .venv/bin/activate
```

<details>
<summary>Older Python, missing venv or ensurepip?</summary>

Use [uv](https://docs.astral.sh/uv/getting-started/installation/) instead.
It can download Python and install pip without administrator access. Use a
separate directory to avoid reusing a partially created environment.

```bash
uv venv --python 3.12 --seed .venv-uv && source .venv-uv/bin/activate
```

</details>

### Install Orbweaver

From the repository root, install the full workflow, including both RELION
and cryoSPARC readers:

```bash
pip install .
```

On the GPU node, compile and test the bundled CUDA kernels:

```bash
orbweaver covariance --check-gpu
```

## Quickstart

Verify your installation end to end on a small synthetic dataset (no data
download required):

```bash
cd examples/particle-to-ensemble
python make_demo.py input
orbweaver run config.yaml
```

Open `results/qc/index.html` to inspect the QC report; the fitted ensemble
is written to `results/ensemble/`. Rerunning `orbweaver run` reuses completed
stages.

To run on your own dataset, create a [workflow YAML](docs/workflow.md)
pointing to your refined particle metadata and stacks, reference map, and
fitted PDB/mmCIF model—Orbweaver verifies that all inputs share a coordinate
frame before estimating covariance.

## Documentation

| Task | Guide |
| :--- | :--- |
| Run locally or submit a Slurm job | [Worked example](examples/particle-to-ensemble/README.md) · [Compute requirements](docs/compute-resources.md) |
| Prepare a refinement | [Particle import](docs/particle-io.md) · [Frame validation](docs/frame-validation.md) |
| Fit an ensemble | [Probe covariance](docs/probe-covariance.md) · [Atomic inference](docs/atomic-ensemble.md) |
| Analyze the output | [Interpreting results](docs/results.md) · [NumPy examples](#working-with-an-ensemble) |

## Working with an ensemble

Orbweaver represents an ensemble by its mean Cα coordinates and the covariance
of their Cartesian displacements. For a protein with `N` Cα sites, these arrays
have shapes `(N, 3)` and `(3N, 3N)` in atom-major order
(`x1, y1, z1, x2, y2, z2, ...`).

To compute each residue's root-mean-square fluctuation (RMSF) after a
completed run:

```python
from pathlib import Path

import numpy as np

ensemble = Path("results/ensemble")
mean = np.load(ensemble / "mean.npy")
covariance = np.load(ensemble / "targets_covariance_3Nx3N.npy")

variance = np.diag(covariance).reshape(-1, 3).sum(axis=1)
rmsf = np.sqrt(np.maximum(variance, 0))  # One value per C-alpha, in Angstroms.
```

To sample conformers, draw all coordinates jointly so cross-residue
correlations are preserved:

```python
rng = np.random.default_rng(42)
conformers = rng.multivariate_normal(
    mean.ravel(), covariance, size=10, method="eigh"
).reshape(10, *mean.shape)
```

Each `conformers[i]` gives the Cα coordinates of one draw in the same residue
order as `mean`. These are independent equilibrium draws, not successive
trajectory frames or stereochemically refined all-atom models.

The `results/ensemble/` directory also contains atom identifiers (`atoms.json`),
the mechanical prior, and fit diagnostics; the measured probe-space density
covariance is saved separately in the covariance stage output. Comparing
ensembles across proteins requires matching residues and aligning both the
mean coordinates and the covariance matrix into a common coordinate frame.

## How it works

Orbweaver estimates covariance between local density measurements made with
Gaussian probes, accounting for image noise and measurement uncertainty. A
linearized model of how atomic displacements change density connects these
measurements to atomic fluctuations. An elastic-network prior supplies the
mechanical information that the images do not fully determine, and the atomic
covariance is obtained analytically.

The resulting Gaussian ensemble describes the breadth and coordination of
fluctuations around a reference structure. It does not determine their
timescales or temporal order, and the prior retains influence where experimental
information is limited.

## License

Copyright © 2026 Generate Biomedicines, Inc. ("Generate").

Orbweaver is licensed under [CC BY-NC 4.0](LICENSE).

### Can I use Orbweaver without a separate license from Generate?

- **Academic, nonprofit, hospital, or government research and teaching:** Yes.
- **Internal R&D, testing, or benchmarking at a company:** Yes. Generate gives
  you permission for this internal use on the same terms as CC BY-NC 4.0.
- **Building Orbweaver into a product, or offering it as a hosted, cloud, or
  paid service:** No. Please contact us for a commercial license.

Questions? Contact licensing@generatebiomedicines.com.
