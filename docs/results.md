# Is this ensemble interpretable?

Before drawing biological conclusions from a fitted ensemble, check four things:

1. **Verify the coordinate frame (`results/validate/summary.txt`).** Confirm that
   both the particle backprojection and the fitted atomic model pass independently
   against the reference map. An inconclusive particle verdict can indicate
   weak signal or too few sampled particles; a strong negative correlation points
   to inverted image contrast. See [frame validation](frame-validation.md).
2. **Inspect probe coverage (`results/placement/probes.cmm`).** Open the probes
   over `results/prepare/volume.mrc` in ChimeraX, or use `volume.mrc` from your
   supplied workdir if you prepared the particles separately. Verify that the
   probes cover the regions whose motions you want to infer. Check
   `results/focus/` as well if you used regional probe selection.
3. **Check half-set reproducibility (`results/qc/index.html`).** Start with the
   deflated matrices: do clear covariance patterns survive after removing global
   scale and offset? The subspace-overlap curve compares the *subspaces* spanned
   by the leading directions. A temporary dip followed by recovery can occur
   when nearby modes swap order between halves. Persistently weak half-set
   agreement warrants checking poses, half-set splits, noise, and particle count;
   conversely, strong agreement does not rule out shared bias. See
   [probe covariance](probe-covariance.md).
4. **Compare the inferred ensemble against its prior (`results/ensemble/`).**
   Inspect both `targets_covariance_3Nx3N.npy` and `prior_covariance_3Nx3N.npy`
   (ordered by `atoms.json`). A smooth motion already present in the elastic-network
   prior is not, on its own, evidence that the particles resolved it. Equilibrium
   covariances describe fluctuation amplitudes and correlations, not timescales
   or transition rates. See [atomic ensemble inference](atomic-ensemble.md).
