# Run from particles to an atomic ensemble

On Linux, [set up Python](../README.md#set-up-python), then run `pip install .`
from the repository root.
Use the CUDA toolkit described in `compute-resources.md`
on the GPU node. Run `orbweaver covariance --check-gpu` there once before
starting a long job. A generated synthetic RELION example, including the
stack, model and Slurm invocation, is in `examples/particle-to-ensemble/`.

```yaml
output: results
inputs:
  cryosparc: J42/particles.cs
  project_root: .
  volume: fitted_map.mrc
  model: full_model.cif
  probe_model: selected_region.cif
prepare:
  box_size: 128
  symmetry: C1
```

For RELION 3.1+ with optics and particles blocks, the corresponding complete
configuration is:

```yaml
output: results
inputs:
  relion: Refine3D/job042/run_data.star
  project_root: .
  volume: fitted_map.mrc
  model: full_model.cif
  image_sign: 1  # use -1 if the input stack requires a contrast inversion
prepare:
  box_size: 128
  symmetry: C1
```

Paths are relative to the YAML file. The density map and model must already
describe the same coordinate frame. For CryoSPARC metadata split between
tables, add `inputs.passthrough`. For RELION replace `cryosparc` with
`relion: refined.star` and supply `image_sign: 1` or `-1` appropriate to
the stack. Set `prepare.flip` or `prepare.frame: [Q, t]` only when the map
is already in that transformed frame. See `particle-io.md` for source
format constraints, CTF handling, and symmetry conventions. Without
`box_size`, preparation keeps the native box (must be even).

For an existing prepared stack, use `inputs.workdir: prepared` and
`inputs.model`; omit the native metadata, map, project root and `prepare`.
The prepared map, poses, original half assignments and any expansion are
used as supplied. Do not expand it again.

**Probe selection and atomic fit are distinct.** `inputs.model` is validated
against the map and supplies the C-alpha network for the fit. The optional
`inputs.probe_model` limits which map-grid sites are measured (default: keep
sites within 3 A of its atoms). Set both fields to the same file if that is
what you intend. Without a probe model the whole molecular envelope is used.
Alternatively, `inputs.probes` can name previously saved geometry. Use
`placement`, `covariance` and `ensemble` mappings to pass the options in
`probe-covariance.md` and `atomic-ensemble.md` (e.g. `ensemble: {cutoff: 15}`).

For a regional fit from a broader measurement, set `inputs.focus_model` to
the fitted model of the region. This selects matching rows and columns from
the raw full and half-set matrices *before* nuisance deflation, QC and fitting.
It does not change the GPU measurement or truncate the atomic network. The
optional `focus` mapping accepts `chains` and `distance` (default: 3 A).
The manuscript runs used this post-measurement selection.

## Stage boundaries

```bash
orbweaver run config.yaml                    # full run
orbweaver run config.yaml --through placement # optional CPU preflight
orbweaver run config.yaml --through covariance # stop after the GPU stage
```

Use the same command in an allocation or on a workstation. Resume on CPU
with `orbweaver run config.yaml` once covariance has finished. Use a shared
filesystem and the same package source, configuration and inputs on both
nodes.
Native metadata must still be readable for input identity checks.

| Checkpoint | Inspect |
| --- | --- |
| `prepare/` | Centered stack, map, poses and original half sets; omitted for supplied workdirs |
| `validate/` | Read `summary.txt`. FAIL stops the workflow. INCONCLUSIVE also stops by default; after inspection explicitly set `validation: {allow_inconclusive: true}` to proceed. FAIL cannot be overridden. |
| `placement/` | Open `probes.cmm` with the prepared map |
| `covariance/` | Raw full and two half-set matrices; GPU work is complete |
| `focus/` | Optional: selected raw matrices, indices in the original grid, and ChimeraX markers |
| `qc/` | Open `index.html`. Half-set agreement is diagnostic, not an automatic rank gate. |
| `ensemble/` | Fitted mean, ordered sites, prior, inferred covariance and `report.json` |

## Resume and provenance

Rerun the same command. Completed stages are verified and reused; a failed
or interrupted stage restarts from its beginning. Each stage is published
by directory rename only after the outputs and `stage.json` have been
written. An advisory filesystem lock prevents two runs writing the same
output. An abrupt machine termination can leave a hidden `.working-*`
directory; it is never used as a checkpoint. A failed QC render or ensemble
fit does **not** invalidate the measurement checkpoint.

Each finished invocation leaves a JSON receipt in `.attempts/` with the
resolved configuration, timestamps, stages computed/reused, and any error.
Manifests record package-source fingerprint, parameters, input/dependency
fingerprints, elapsed time and output inventory. Small inputs, metadata,
numerical outputs and code are SHA-256 hashed. For MRC/MRCS files over
128 MiB the identity check uses file size, inode, mtime and ctime to avoid
streaming tens of GB just to resume. This is not a content checksum for a
large stack: keep inputs immutable. A missing, changed or unmanaged checkpoint
is refused rather than silently reused or overwritten. Use a new output for
changed analyses; to try a different fit with the same measurements use
`orbweaver ensemble results/covariance --model ... --output new-fit`.
