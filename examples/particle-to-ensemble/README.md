# Particle to ensemble

This example generates a small synthetic RELION refinement, fitted coordinates
and reference map. It exercises installation and workflow plumbing, not the
scientific accuracy of the fit. No private data are needed.

From the repository root, [set up Python](../../README.md#set-up-python), then run:

```bash
pip install .
cd examples/particle-to-ensemble
python make_demo.py input
orbweaver run config.yaml --through placement
```

Preflight can run on a CPU login node. Use the same environment on the GPU node.

For the complete run, use Linux with a CUDA 12 toolkit (`nvcc` on PATH), a
compatible C++ compiler, one NVIDIA GPU and a writable compiler cache. Keep
the same working directory and environment. On a workstation:

```bash
orbweaver covariance --check-gpu
orbweaver run config.yaml
```

On a cluster, activate the environment and load the toolkit on the compute
node. Use your site's GPU partition and memory request, for example:

```bash
sbatch --partition=YOUR_GPU_PARTITION --mem=16G run.sbatch "$PWD/config.yaml"
```

For a first-time GPU setup, export `ORBWEAVER_CHECK_GPU=1` before submitting;
the example job will compile and smoke-test the kernels before the run.

Open `results/qc/index.html` for the probe measurements. The final mean,
prior, inferred covariance and ordered atom identifiers are in
`results/ensemble/`. Run the command again: it should verify and reuse all
six checkpoints. See `docs/workflow.md` in the repository for real inputs,
preflight decisions and recovery.
