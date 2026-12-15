# Compute and storage requirements

All stages except probe-covariance estimation run on CPU. You can run preparation,
validation, probe placement, reporting, and atomic ensemble fitting on a CPU node,
and reserve a GPU node only for covariance estimation.

## Stage-by-stage guide

| Stage | Compute | Memory & disk scaling |
| --- | --- | --- |
| **Install & metadata** | CPU | Scales with pose rows; does not load particle stacks into RAM. |
| **Prepare stack** | CPU + fast disk | Reserve at least `4 * (N * B^2 + B^3)` bytes of disk (`N` original images, `B` box size; do not multiply by symmetry order—poses expand, pixels do not). Reduce `batch_size` if host RAM is tight. |
| **Validate frame** | CPU (1 core, ~2 GiB RAM) | Samples up to 8,192 images; ~40–46 s on prepared stacks (longer when reading native `.star`/`.cs` files directly). |
| **Place probes** | CPU (<1 GiB RAM) | Scales with map voxel count; ~1.5 s and ~200 MiB RAM for a 162³ map (825 probes). |
| **Compile GPU kernels** | Target GPU node | Compiled on first use from bundled CUDA 12 sources (~15 s cold compile, <1 s cached). Run `orbweaver covariance --check-gpu` before submitting a full job. |
| **Probe covariance** | 1× NVIDIA GPU (24 GB class, e.g. L4) + 64 GiB host RAM | Scales with pose rows, target frequencies `M`, probe count `P`, and scratch bandwidth. Needs additional scratch space beyond the prepared stack (see below). |
| **QC report** | CPU | Uses saved covariances only (no stack or GPU). Memory scales as `O(P^2)`, eigensolve as `O(P^3)`. Use `diagnostics: false` to run separately on CPU. |
| **Atomic ensemble fit** | CPU (2+ BLAS threads, ≥2 GiB RAM) | ~8 s and ~415 MiB RAM at 786 Cα sites / 146 probes. Dense float64 outputs use `16 * (3N)^2` bytes on disk (~85 MiB at 786 sites); diagonalization scales as `O(N^3)`. |

## Reference workloads (NVIDIA L4, 24 GB)

Measured on prepared stacks with the installed workflow (covariance stage only;
excludes download, preparation, reporting, and fitting):

| Dataset | Images / poses | Box | Probes (`P`) / Freqs (`M`) | Prepared stack | Extraction scratch | Peak JAX VRAM | L4 wall time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Antigen-free Fab | 526,502 / 526,502 | 120 | 400 / 11,458 | 28.2 GiB | 4.8 GiB | 8.3 GiB | 13.2 min |
| Antigen-bound Fab (C3) | 359,144 / 1,077,432 | 162 | 825 / 28,544 | 35.1 GiB | 18.1 GiB | 11.4 GiB | 100.6 min |

Note that the bound dataset has fewer source images but takes ~7.5× longer because
runtime and scratch scale with expanded poses, box size, probes, and target
frequencies—not image count alone. For significantly larger boxes or probe counts,
test a small particle subset with production geometry and settings first.

## First-time GPU setup

The package bundles CUDA C++ sources and compiles kernels on first use:

1. On the target compute node, verify `nvidia-smi`, `nvcc --version` (CUDA 12
   toolkit, not just the driver), and `c++ --version`.
2. Ensure the environment has a writable compiler/kernel cache and sufficient
   scratch space.
3. Run `orbweaver covariance --check-gpu` twice to confirm kernels compile cleanly
   and reload from cache before launching a production run.
