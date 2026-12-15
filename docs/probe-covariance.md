# Probe covariance estimation

This stage estimates the density covariance between local Gaussian probes directly
from a [prepared particle workdir](particle-io.md), producing three raw
matrices: one from all poses and one from each independent half-set. A CPU
postprocessing step then computes deflated matrices and half-set reproducibility
diagnostics.

Note that this stage measures density covariance in probe space, not atomic
coordinates; noise-corrected matrices need not be positive semidefinite.

## GPU setup

On a Linux GPU node with one visible NVIDIA GPU, CUDA 12 (`nvcc` on `PATH`), and
a compatible C++ compiler, run from the repository root:

```bash
pip install .
orbweaver covariance --check-gpu
```

The package bundles CUDA C++ sources and compiles them on first use into
`$XDG_CACHE_HOME/orbweaver/cuda` (default `~/.cache/orbweaver/cuda`), keyed by
source digest, build flags, GPU architecture, `nvcc`, and JAX versions. There is
no CPU fallback for covariance estimation.

## Probe placement (CPU)

By default, Orbweaver low-pass filters the prepared map (8 Å), creates an Otsu
envelope mask (largest connected component, holes filled, 2-voxel dilation), and
samples a box-anchored 7 Å lattice with Gaussian probes of width σ = 7 Å.
Supplying a fitted atomic model filters lattice sites to within 3 Å of an atom
(it does not move probes onto atoms). Because the largest-component rule can
exclude detached domains, inspect placement on CPU before requesting a GPU:

```bash
orbweaver place-probes --volume prepared/volume.mrc --model fitted.cif --output placement
chimerax prepared/volume.mrc placement/probes.cmm
```

Omit `--model` to cover the entire density envelope, pass `--chains H L` to
restrict to specific chains, or add `--include-solvent` to append solvent probes
3–8 Å outside the mask (use `--help` for all options). With a model, the distance
filter applies to both molecular and solvent probes. Input maps must be cubic,
isotropic MRCs with standard XYZ axis order and zero grid starts (origin offsets
are respected).

## Running covariance estimation (GPU)

Start from a [frame-validated](frame-validation.md) prepared workdir (single
accelerating voltage across the stack; do not re-expand an already symmetry-expanded
workdir). Configure a YAML file (paths are relative to the YAML file; `output`
must be a new directory):

```yaml
workdir: prepared
output: measured
model: fitted.cif
placement:
  chains: [H, L]  # omit to include all chains
  distance: 3.0
```

Alternatively, omit `model` and `placement` and set `probes: placement/probes.npz`.
The NPZ must contain `positions` of shape `(P, 3)` in box-centered Å, scalar
`sigma` in Å, `box_size`, `pixel_size`, and `n_molecular`.

Run locally or via Slurm:

```bash
orbweaver covariance config.yaml
# Or on Slurm:
sbatch examples/covariance/run.sbatch "$PWD/config.yaml"
```

### Key runtime options

- `scratch`: existing directory for temporary sparse extraction files (defaults
  beside `output` and is cleaned up automatically; must have sufficient free disk).
- `frequency_budget`: default `100000` (changes the estimator if altered).
- `batch_size` (50 poses), `block_size` (2,500 frequencies), `chunk_size`
  (10,000 poses): tune downward on memory-constrained GPUs without changing
  target selection.
- `diagnostics: false`: skip CPU QC reporting on the GPU node and run it later
  with `orbweaver covariance-report`.

See the [compute and storage guide](compute-resources.md) for reference GPU
timings and scratch sizing.

## Outputs and quality control

Raw outputs are published atomically once all three covariance matrices pass
finite-value checks:

- `probes.npz`, `probes.cmm` — probe geometry and ChimeraX markers in covariance
  row order.
- `probe_covariance.npz` — full raw matrix `C_probe`, geometry, Fourier target
  indices, and mean Fourier coefficients.
- `C_half0.npy`, `C_half1.npy` — independent half-set raw covariances.
- `report.json` — hardware, JAX version, counts, noise variance, scratch usage,
  peak allocator VRAM (when available), and stage timings.

### Inspecting the QC report (`qc/index.html`)

Open `qc/index.html` in a browser (or regenerate it on CPU with
`orbweaver covariance-report path/to/raw --output path/to/new-report`):

- **Deflation (`qc/deflated_matrices.npz`):** projects out the global
  mean-amplitude (scale) and constant (offset) directions using a shared basis
  across both halves, without spectral clipping, occupancy correction, or pose
  removal.
- **Reproducibility metrics (`qc/metrics.json`):** raw and deflated half-set
  Pearson *r* (all entries including diagonal), negative diagonal fraction,
  negative spectral mass fraction, and reproducible positive rank. Note that
  high half-set correlation alone does not guarantee signal if shared noise bias
  dominates; predominantly negative deflated variances flag a likely
  noise-correction issue.
- **Subspace overlap (`qc/diagnostics.npz`):** compares positive half-set
  eigenspaces across candidate ranks (up to `min(500, floor(0.75 * P))`) using
  the smallest squared canonical cosine at each rank, corrected for a `1/P`
  baseline (threshold `0.10`). Saved matrices are never truncated by this
  diagnostic rank.
