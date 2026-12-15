# Working with Orbweaver

Orbweaver infers Gaussian ensembles of protein Cα positions from refined
single-particle cryo-EM datasets. Use `orbweaver run config.yaml` for end-to-end
runs, starting with `examples/particle-to-ensemble/` when verifying a new
environment without experimental data.

## Core CLI workflow

Run CPU preflight before allocating a GPU node:

```bash
orbweaver run config.yaml --through validate     # CPU: prepare + frame check
orbweaver run config.yaml --through placement    # CPU: + probe placement
orbweaver covariance --check-gpu                 # GPU node: compile & test CUDA 12 kernels
orbweaver run config.yaml                       # Full run (verifies & reuses checkpoints)
```

For CPU-only reruns from saved raw probe covariances, use fresh output directories.
Never repeat the GPU stage for a reporting or fitting change. If you selected a
region, use `results/focus/` instead of `results/covariance/` for that region.

```bash
orbweaver covariance-report results/covariance --output results/qc-rerun
orbweaver ensemble results/covariance --model fitted.cif --output results/ensemble-rerun
```

## Non-negotiable invariants

- **Never fabricate or alter data silently:** do not invent half-set assignments,
  duplicate a half-set file to bypass errors, silently flip `image_sign`, or
  auto-dock/translate a model after a failed frame check.
- **Never re-expand symmetry:** expand poses only on unexpanded inputs; image
  pixels are stored once (do not multiply disk budgets by symmetry order).
- **Use full models for the prior:** pass the complete single-model PDB/mmCIF in
  the reference map frame to `orbweaver ensemble` even when probes cover a subset
  of chains (truncating the model changes the elastic network).
- **Fit from raw covariances, never QC exports:** `orbweaver ensemble` consumes
  raw `probe_covariance.npz`, `C_half0.npy`, and `C_half1.npy` from the same run.
  Do not fit from `qc/deflated_matrices.npz` or truncate the fit at a QC rank.
- **Diagnose before interpreting:** check `validate/summary.txt` (both particle
  and model verdicts), probe placement (`placement/probes.cmm`), deflated
  half-set agreement (`qc/index.html`), and compare `targets_covariance_3Nx3N.npy`
  against `prior_covariance_3Nx3N.npy`. Note that a dip at one rank in the
  overlap curve can simply reflect mode-order swapping, and strong half-set
  agreement does not rule out shared bias.

## Output contract (downstream analysis)

`results/ensemble/` contains:

- `mean.npy`: `(N, 3)` fitted Cα coordinates in Å (model frame).
- `targets_covariance_3Nx3N.npy` and `prior_covariance_3Nx3N.npy`: `(3N, 3N)`
  Cartesian covariances in Å², **atom-major** (`x1, y1, z1, x2, y2, z2, ...`).
- `atoms.json`: exact residue/atom ordering matching rows and columns.
- `report.json`: calibration scale, dilution factor, observable dimension,
  half-set uncertainty summary, and timings.

When sampling conformers with NumPy, use `rng.multivariate_normal(..., method="eigh")`
(rigid-body modes are zeroed, so Cholesky can fail). Aligning two ensembles
requires transforming both `mean` and the `(3N, 3N)` covariance into a shared frame.

## Codebase layout (`orbweaver/`)

- `io/`: CryoSPARC `.cs` and RELION 3.1+ `.star` readers, preparation, symmetry
  expansion, prepared workdir contract, and ChimeraX marker export.
- `validation/`: CPU backprojection and model-to-map frame checks.
- `probes/`: map-based probe placement and linearized atomic forward model.
- `covariance/`: GPU probe-covariance estimator and bundled CUDA 12 C++ kernels
  (compiled on first use to `~/.cache/orbweaver/cuda` by default).
- `ensemble/`: elastic-network prior, scale calibration, and analytic atomic
  covariance fit.
- `workflow/`: stage orchestration, checkpoint verification, resume, and provenance.

Keep CLI entry points thin, keep cluster scheduling outside the estimator, and
preserve probe order and atom identity across all stages. Any change to numerical
behavior should be backed by a small deterministic unit test.

## Documentation map

Read the relevant guide under `docs/` before making assumptions:

- `docs/workflow.md` — end-to-end config, preflight decisions, and resume.
- `docs/compute-resources.md` — CPU/GPU allocation, disk/scratch formulas, L4 baselines.
- `docs/particle-io.md` — `.cs`/`.star` conventions, rotations, FFT shifts, symmetry.
- `docs/frame-validation.md` — FSC thresholds, exit codes (`0`/`1`/`2`/`3`), failure hints.
- `docs/probe-covariance.md` — placement, GPU config, deflation, and QC metrics.
- `docs/atomic-ensemble.md` — ANM prior, calibration, and output files.
- `docs/results.md` — four-step scientific QC checklist.

## Setup and tests

Follow [Set up Python](README.md#set-up-python), then from the repository root:

```bash
pip install .                  # full workflow (both .cs and .star inputs)
pip install '.[test]'          # development / pytest
python -m pytest tests
```

- GPU kernel check: `orbweaver covariance --check-gpu` (or export
  `ORBWEAVER_CHECK_GPU=1` before submitting `examples/particle-to-ensemble/run.sbatch`).
- Optional RELION symmetry parity test: set `ORBWEAVER_RELION_REFINE` to a local
  `relion_refine` executable and run `python -m pytest -q tests/parity/test_relion_symmetry.py`.
