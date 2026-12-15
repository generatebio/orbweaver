"""Headless rendering for the probe covariance report."""

import numpy as np


def render(dest, raw, projected, stats, curves):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    p, n = stats["probes"], stats["molecular_probes"]
    # One scale for every panel. Saturation is solely a display choice.
    vmax = max(np.quantile(np.abs(c), 0.99) for c in (*raw, *projected))
    if vmax == 0:
        vmax = max(float(np.abs(c).max()) for c in (*raw, *projected)) or 1.
    stats["heatmap_symmetric_limit"] = float(vmax)
    fig = Figure(figsize=(10.2, 7.1), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2, 3, sharex=True, sharey=True)
    fig.suptitle("Probe covariance", weight="bold", fontsize=17)
    for i, (name, matrices) in enumerate((("Raw", raw), ("Deflated", projected))):
        for j, (label, c) in enumerate(zip(("All particles", "Half set 0", "Half set 1"), matrices)):
            ax = axes[i, j]
            im = ax.imshow(c, origin="upper", extent=(0.5, p+.5, p+.5, .5),
                           cmap="RdBu_r", vmin=-vmax, vmax=vmax, interpolation="nearest")
            if 0 < n < p:
                ax.axhline(n+.5, color="#333333", lw=.6, ls=":")
                ax.axvline(n+.5, color="#333333", lw=.6, ls=":")
            if i == 0:
                ax.set_title(label)
            if j == 0:
                ax.set_ylabel(name + "  |  probe index", weight="bold")
            if i == 1:
                ax.set_xlabel("Probe index")
            ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
            ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
    bar = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=.72, extend="both", pad=.02)
    bar.set_label("Probe density covariance")
    fig.savefig(dest / "matrices.png", dpi=150)

    detail = Figure(figsize=(5.8, 4.6), layout="constrained")
    FigureCanvasAgg(detail)
    ax = detail.subplots()
    limit = float(np.quantile(np.abs(projected[0]), .99)) or float(np.abs(projected[0]).max()) or 1.
    im = ax.imshow(projected[0], extent=(.5, p+.5, p+.5, .5), cmap="RdBu_r",
                   vmin=-limit, vmax=limit, interpolation="nearest")
    ax.set(title="Deflated covariance | all particles", xlabel="Probe index", ylabel="Probe index")
    detail.colorbar(im, ax=ax, extend="both", label="Probe density covariance")
    detail.savefig(dest / "deflated_detail.png", dpi=150)

    fig = Figure(figsize=(8.3, 3.1), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    shown = 0
    for name, color, ls in (("raw", "#a04017", "--"), ("deflated", "#166369", "-")):
        score = curves[name+"_overlap"][:20]
        if len(score):
            shown = max(shown, len(score))
            ax.plot(np.arange(1, len(score)+1), score, ls, marker="o", ms=3.5,
                    color=color, label=name.capitalize())
    ax.set(xlabel="Number of leading directions compared", ylabel="Half-set overlap")
    ax.set_ylim(min(-.05, ax.get_ylim()[0]), 1.05)
    if shown:
        ax.set_xticks(sorted({1, shown, *range(5, shown, 5)}))
        ax.legend(frameon=False)
    else:
        ax.text(.5, .5, "No leading directions available to compare",
                transform=ax.transAxes, ha="center")
        ax.set_xticks([])
    ax.spines[["right", "top"]].set_visible(False)
    fig.savefig(dest / "diagnostics.png", dpi=150)
    def value(x):
        return "Undefined" if x is None else f"{x:.3f}"
    raw_r = value(stats["raw"]["halfset_pearson_r"])
    deflated_r = value(stats["deflated"]["halfset_pearson_r"])
    warning = (f"<p><strong>Check the noise correction:</strong> "
               f"{stats['deflated']['negative_diagonal_fraction']:.0%} of deflated probe variances "
               "are negative. Agreement between halves does not rule out a shared bias.</p>"
               if stats["deflated"]["negative_diagonal_fraction"] > .5 else "")
    (dest / "index.html").write_text(f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Orbweaver | Probe covariance</title><style>
body{{font:16px/1.5 system-ui;color:#202526;max-width:950px;margin:auto;padding:1.5rem}}
img{{width:100%;height:auto}} table{{border-collapse:collapse}} td,th{{text-align:left;
padding:.25rem 1.25rem .25rem 0;border-bottom:1px solid #ddd}} h1,h2{{line-height:1.2}}
</style><main><h1>Probe covariance</h1><p>{p} probes &middot; {n} molecular</p>
<table><tr><th>Half-set comparison</th><th>Raw</th><th>Deflated</th></tr>
<tr><th>Matrix agreement (Pearson r)</th><td>{raw_r}</td><td>{deflated_r}</td></tr></table>{warning}
<h2>Do the leading directions agree?</h2><p>At one direction, the plot compares the strongest
covariance direction in each half. At larger counts it shows the weakest overlap between the
two leading subspaces. One means perfect agreement; values near zero indicate little overlap
after baseline correction.</p>
<img src="diagnostics.png" alt="Raw and deflated overlap for up to 20 leading directions">
<h2>What changed after deflation?</h2><p>Deflation removes global scaling and offset.
All six maps use the same clipped scale: red is positive covariance, blue is negative.
{"Dotted lines separate molecular and solvent probes." if 0 < n < p else ""}</p>
<img src="matrices.png" alt="Full and half-set matrices before and after nuisance projection">
<details><summary>Inspect the deflated matrix on its own color scale</summary>
<img style="max-width:650px" src="deflated_detail.png" alt="Deflated covariance on its own scale"></details>
<p><a href="metrics.json">Numerical summary (JSON)</a></p></main></html>""")
