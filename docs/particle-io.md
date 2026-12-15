# Particle metadata, images, and coordinate conventions

Orbweaver operates on refined single-particle datasets (not raw movies, particle
extraction, or 3D refinement). It accepts either a CryoSPARC `.cs` particle table
or a RELION 3.1+ optics/particles `.star` file, the referenced `.mrcs` stacks, and
the reference map in the refined pose frame.

## Reading and preparing particles

Core I/O uses NumPy, SciPy, and `mrcfile` (NumPy FFT backend by default).
The standard installation (`pip install .`) includes both `cryosparc-tools`
for `.cs` inputs and `starfile` for `.star` inputs. Opening an already-prepared
workdir does not invoke either reader.

Both readers parse metadata only (without loading stack pixels) and return a
unified `ParticleTable` (`orbweaver.io.particles`) with poses, translations,
optics, half-sets, and stack references in shared physical units.

Choose one reader. For CryoSPARC:

```python
from orbweaver.io import read_cryosparc

table = read_cryosparc("project/J42/particles.cs", project_root="project")
```

Or for a refined RELION 3.1+ STAR file:

```python
from orbweaver.io import read_relion

# image_sign=+1 leaves pixels unchanged; use -1 only if contrast must be inverted.
table = read_relion(
    "project/Refine3D/job042/run_data.star",
    project_root="project",
    image_sign=+1,
)
```

Then prepare the particles from either format:

```python
from orbweaver.io import open_prepared, prepare_particles

data = prepare_particles(table, "fitted-frame.mrc", "prepared", box_size=120)
print(data.n_images, data.n_poses, data.pixel_size)

# Reopen later (validates headers and metadata without loading the stack):
data = open_prepared("prepared")
```

### Key options and requirements

- **Coordinate agreement:** Supply the map corresponding to the refined poses (or
  its explicitly transformed equivalent) with the same physical field of view as the
  particles. Any atomic model used downstream must already lie in that map's frame.
  Input MRC maps must be cubic, canonical XYZ-axis volumes with zero origin/start.
- **Frame transforms:** For an already Z-flipped map, pass `flip=True` (transforms
  poses, not map pixels). Rigid frame transforms operate in centered coordinates
  (Å). Transforms are applied in fixed order: Z-flip, rigid transform, then
  centering and Fourier cropping.
- **Companion / relocated files:** Pass `passthrough="...cs"` to join split
  CryoSPARC tables by UID. For relocated RELION stacks, pass
  `path_prefix=(old_root, new_root)` to `read_relion`. Both roots must be
  absolute paths; no basename fallback search is performed.
- **Higher-order optics & polarity:** STAR files do not encode image polarity; set
  `image_sign` explicitly. Datasets with nonzero higher-order optics require
  `basic_ctf_only=True` to omit those terms (omitted fields are logged).
  Pre-CTF-corrected, premultiplied, or phase-flipped stacks are not supported.
- **Strict validation:** Non-finite values, missing halves/poses/required CTF
  fields, mixed physical sampling, odd target box sizes, missing/truncated stacks,
  and pre-STAR-3.1 pixel-origin files raise errors rather than silently continuing.
- **Prepared output (`prepared/`):** Written atomically into a fresh directory
  containing `particles.mrcs` (float32), `metadata.npz`, `volume.mrc`,
  `import_log.json` (provenance), and `source_rows.npz` (source mappings).

## Symmetry expansion

By default each particle contributes one pose (`C1`), regardless of refinement
symmetry. For unexpanded inputs, pass `symmetry=` (e.g., `symmetry="D7"`) to
`prepare_particles` to expand poses around the box center. Image pixels are stored
only once; all symmetry mates share the original particle's group, CTF, and
half-set.

| Setting | Poses / image | Orientation in the final, centered map frame |
| --- | ---: | --- |
| `Cn` | `n` | *n*-fold axis along Z (`cyclic_order=n` is an alias; do not pass both) |
| `Dn` | `2n` | *n*-fold along Z, perpendicular 2-fold along X |
| `T` | 12 | RELION tetrahedral setting, 3-fold along Z |
| `O` | 24 | 4-fold axes along X, Y, and Z |
| `I1`, `I2` | 60 | 2-fold axes along X, Y, Z; nearest 5-fold to +Z in YZ (`I1`) or XZ (`I2`) |
| `I3`, `I4` | 60 | 5-fold along Z, 2-fold along Y (differing rotations about Z) |

Bare `I` aliases RELION's `I2`; prefer explicit numbered settings (`I1`–`I4`).
Symmetry poses are stored as `R_particle @ S_mate` (mate 0 = identity), using
RELION-compatible matrices. Helical symmetry, reflections, and off-center symmetry
axes are not supported.

## Coordinate and metadata conventions

| Quantity | CryoSPARC | RELION 3.1+ | Orbweaver internal convention |
| --- | --- | --- | --- |
| **Image** | `blob/path`, `blob/idx` | `rlnImageName` (`n@path`) | Path + 0-based slice (`n - 1` for STAR) |
| **Pose** | `alignments3D/pose` | `Rot`, `Tilt`, `Psi` (deg) | Proper 3×3 matrix (Cartesian volume → image, column vectors) |
| **Shift** | `alignments3D/shift` × `alignments3D/psize_A` | `OriginXAngst`, `OriginYAngst` | Physical x, y translation (Å); divided by source pixel size before FFT |
| **Half-set** | `alignments3D/split` | `rlnRandomSubset` | `0` / `1` (`subset - 1` for STAR) |
| **Sampling** | `blob/shape`, `blob/psize_A` | `ImageSize`, `ImagePixelSize` (optics group) | Square box, isotropic Å/pixel |
| **CTF** | `df1_A`, `df2_A`, `df_angle_rad`, `phase_shift_rad`, `accel_kv`, `cs_mm`, `amp_contrast` | `DefocusU/V`, `DefocusAngle`, `PhaseShift`, `Voltage`, `SphericalAberration`, `AmplitudeContrast` | Å, degrees, kV, mm, unitless amplitude contrast (missing phase shift = 0) |
| **Polarity** | `blob/sign` | Explicit `image_sign` | Explicit multiplier (`+1` or `-1`), applied once |

- **Rotation matrices:** CryoSPARC's pose is the transpose of the active Rodrigues
  rotation; RELION's equivalent active matrix is `Rz(-psi) @ Ry(-tilt) @ Rz(-rot)`
  (per [RELION conventions](https://relion.readthedocs.io/en/latest/Reference/Conventions.html)).
- **Centering phase shift:** Applied once before Fourier cropping via
  `exp(-2πi (fx * sx + fy * sy))` with spatial frequencies in cycles per source
  pixel; prepared images require no further translation.

## Inspecting probe placement in ChimeraX

Open the prepared map and exported probe markers together (any fitted model in the
same frame opens directly without alignment):

```bash
chimerax prepared/volume.mrc probes.cmm
```

Orange markers are molecular probes and cyan markers are solvent probes; each
sphere radius equals one Gaussian standard deviation (marker 1 corresponds to
covariance row 0). For a cleaner view with translucent density (`#1`) and smaller
center markers (`#2`), run in ChimeraX:

```text
set bgColor white
volume #1 style surface color #9dabba
transparency #1 76 target s
size #2 atomRadius 0.85
```

To export markers programmatically from box-centered coordinates (Å):

```python
from orbweaver.io import write_probe_markers

half_box_A = box_size * pixel_size_A / 2
write_probe_markers(
    "probes.cmm",
    positions_A,
    origin_xyz_A=(half_box_A,) * 3,
    sigma_A=sigma_A,
    n_molecular=n_molecular,
)
```
