# Frame validation (preflight)

`orbweaver validate` runs on CPU (no GPU, CryoSPARC server, or RELION binary
needed) to check that your particle poses, reference map, and atomic model share
the same coordinate frame before running GPU covariance estimation. Inputs are
never modified.

## Running validation

Validate either an already-prepared workdir or native CryoSPARC/RELION inputs
(on native inputs, only the sampled particles are prepared):

```bash
# Prepared workdir (checked against its own volume.mrc):
orbweaver validate --workdir prepared --model fitted.cif --output frame-check

# Native CryoSPARC:
orbweaver validate --cs project/J42/particles.cs --project-root project \
  --volume reference.mrc --model fitted.pdb --output cs-check

# Native RELION 3.1+ STAR (set --image-sign for the actual stack, not the extension):
orbweaver validate --star project/Refine3D/job042/run_data.star --project-root project \
  --image-sign +1 --volume reference.mrc --model fitted.cif --output star-check
```

Use the same import flags you plan to use for production (`orbweaver validate --help`
lists `--passthrough`, `--path-prefix`, and `--flip` options). If you need a rigid
frame transform, run `prepare_particles` with that transform first and validate
the prepared workdir. Atomic models must be in Å relative to the map's zero
origin (no automatic recentering or alignment is performed). The Python
equivalents are `orbweaver.validation.validate` and `validate_source`.

## What gets checked

1. **Particles vs. reference map:** Samples up to 8,192 original images by default
   (4,096 per half-set, without symmetry expansion; adjust with `--particles`),
   computes a coarse CTF-weighted backprojection for each half and both halves
   combined, and scores the fixed-frame signed Fourier shell correlation (FSC)
   against the supplied reference map.
2. **Model vs. reference map:** Rasterizes heavy atoms onto the same coarse grid
   and computes a local signed FSC within a padded model envelope (so partial
   models do not need to explain the entire complex). Any heavy atom outside the
   box fails the model check.

Both checks use the median signed FSC over at least four usable shells in the
**40–12 Å** band. The particle check scores only shells with half-map FSC ≥ 0.2.
It also requires at least eight images per half-set and ≥ 60% common Fourier
voxel coverage across the band. Insufficient particle support yields an
**INCONCLUSIVE** particle verdict regardless of the score.

| Median signed FSC | Verdict |
| --- | --- |
| `≥ 0.45` | **PASS** |
| `0.20` to `< 0.45` | **INCONCLUSIVE** |
| `< 0.20` | **FAIL** |

Overall status passes only if both checks pass (a definite failure overrides an
inconclusive check). **Exit codes:** `0` pass, `1` fail, `3` inconclusive,
`2` invalid inputs.

## Outputs and troubleshooting

Each run writes to a new directory specified by `--output`:

- `summary.txt` & `report.json` — separate particle/model verdicts, FSC summaries,
  center-of-mass (COM) diagnostics, and optional shift/polarity hints.
- `fsc.csv` — per-shell half-map, particle/reference, and full/local
  model/reference FSC curves.
- `backprojection.mrc`, `reference.mrc`, `model_proxy.mrc` — coarse-grid maps in
  the same frame for visual inspection in ChimeraX.

**Common failure modes:**

- **Strong negative particle FSC:** check for inverted contrast. For RELION,
  `--image-sign -1` inverts the stored pixels; `+1` leaves them unchanged.
- **Reported translation hint:** for non-polarity failures, if an integer shift
  estimated on one half lifts the other half's FSC by > 0.2 to ≥ 0.45, the report
  prints the shift from backprojection toward reference (diagnostic only; nothing
  is modified).
- **Particles pass, model fails:** check that the model belongs to the selected
  map and shares its zero origin.
- **Inconclusive particles:** increase `--particles` if signal is weak (use
  `--particles 1024` only for fast screening).

**Limitations:** Preflight catches gross misregistration, contrast flips, and
frame mismatches—it is not a resolution estimate and cannot verify absolute hand,
symmetry-equivalent poses, side-chain accuracy, or per-particle pose quality.
