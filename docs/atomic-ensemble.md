# Atomic ensemble inference

The final stage runs on CPU after [probe-covariance estimation](probe-covariance.md),
using neither the particle stack nor the rendered QC report:

```bash
orbweaver ensemble measured --model fitted.cif --output results/ensemble
```

The Python entry point is `orbweaver.ensemble.infer_ensemble(source, model, output, cutoff=15.0)`.

## Inputs and requirements

- **`measured/`** must contain `probe_covariance.npz`, `C_half0.npy`, and
  `C_half1.npy` from the same covariance run in identical probe order (pass the
  raw covariance checkpoint, not the deflated QC export).
- **`--model`** should be the full fitted single-model PDB/mmCIF in the reference
  map frame, even if probes were placed only on a subset of chains—truncating the
  model alters its elastic network and prior. No docking or origin adjustment is
  performed; run [frame validation](frame-validation.md) (`orbweaver validate`) upstream.
- **`--output`** must be a new directory (existing outputs are not overwritten).
- Do not duplicate a half-set file to bypass missing halves; identical halves
  produce a zero uncertainty estimate and Orbweaver rejects the fit.

## How the fit works

- **Mechanical prior:** Built from the fitted Cα coordinates as a unit-spring
  anisotropic elastic network (default cutoff `15 Å`, configurable with
  `--cutoff`). Rigid-body and near-zero Hessian modes (eigenvalues `≤ 1e-6`) are
  discarded; the Gaussian prior assigns inverse-stiffness variance to the
  remaining internal modes.
- **Probe response & calibration:** A linearized Gaussian probe response maps
  Cartesian Cα displacements to density changes. Scale calibration uses the median
  ratio of dilution-corrected measured amplitude to model amplitude over molecular
  probes above the 10th percentile of absolute model amplitude. Solvent probes
  are excluded from calibration.
- **Deflation & inference:** Global scaling and offset directions are projected
  out of both the measurements and the forward response. Before projection,
  Orbweaver symmetrizes each half-set matrix by mirroring its lower triangle.
  Inference uses the full signed matrices (not a positive truncation or QC rank
  cutoff), with row-weighted uncertainty estimated from the half-set difference
  and a unit-weight Gaussian KL prior penalty. Directions unobservable by the
  probes remain at the prior.

## Outputs

All covariance rows and columns use atom-major order (`x1, y1, z1, x2, y2, z2, ...`):

| File | Contents |
| --- | --- |
| `mean.npy` | `(N, 3)` fitted Cα coordinates in the model frame (Å) |
| `atoms.json` | Ordered chain, residue number, insertion code, residue name, and atom name |
| `prior_covariance_3Nx3N.npy` | Elastic-network prior covariance before updating with data (Å²) |
| `targets_covariance_3Nx3N.npy` | Inferred Cartesian Cα covariance in the same order and units (Å²) |
| `report.json` | Calibration scale, dilution multiplier, probe/site counts, observable dimension, half-set uncertainty summary, backend, and timings |

### Interpreting the fit

Always compare `targets_covariance_3Nx3N.npy` against `prior_covariance_3Nx3N.npy`
(including off-diagonal correlations, not just per-residue RMSF) and inspect the
upstream probe QC report. A converged fit does not validate bad inputs: the prior
will still yield smooth motions when probe signal is weak or biased. If scale
calibration fails, check map polarity, model frame alignment, probe coverage, and
the measured Fourier mean before changing model parameters.
