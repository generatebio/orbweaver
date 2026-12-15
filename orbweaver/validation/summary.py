"""Plain-language interpretation of the fixed-frame checks; no scoring logic."""


def format_summary(report):
    p, m, sample = report["particles"], report["model_check"], report["sample"]
    conclusion = {
        "pass": "No gross frame mismatch detected at the tested scales.",
        "fail": "At least one input disagrees with the reference map.",
        "inconclusive": "Not enough evidence to confirm a common frame.",
    }[report["status"]]
    halves = sample["used_by_half"]
    lines = [
        f"Frame check: {report['status'].upper()}. {conclusion}",
        (
            f"Sample: {sum(halves):,} of {sum(sample['available_by_half']):,} original images "
            f"({halves[0]:,} and {halves[1]:,} in the two halves; no symmetry copies)."
        ),
        "",
    ]
    message = {
        "pass": "The sampled particles reconstruct the reference map in the expected frame.",
        "fail": "The sampled particles reconstruct a map that disagrees with the reference.",
        "inconclusive": "The reconstruction does not give a clear frame check.",
    }[p["status"]]
    lines.append(f"Particle poses: {p['status'].upper()}. {message}")
    lines.append(
        f"  The two halves reproduced signal in {p['supported_shells']} of "
        f"{p['tested_shells']} tested frequency shells (40-12 A band)."
    )
    if p["median_supported_fsc"] is not None:
        lines.append(
            f"  Backprojection-to-reference FSC: {p['median_supported_fsc']:.2f} "
            "(median over supported shells)."
        )
    if p["com_distance_A"] is not None:
        lines.append(f"  Density centers are {p['com_distance_A']:.1f} A apart.")
    lines.extend("  " + reason for reason in p["evidence_limits"])
    if p["status"] == "inconclusive":
        available = sample["available_by_half"]
        if min(available) < 8:
            lines.append(
                "  Check the original half-set assignments; one half has fewer than eight images."
            )
        elif p["tested_shells"] < 4:
            lines.append(
                "  Too few shells fit this grid and scoring band; more particles cannot fix that."
            )
        elif any(taken < total for taken, total in zip(halves, available)):
            limit = min(4 * sample["requested_limit"], 2 * max(available))
            lines.append(f"  Try --particles {limit} in a new output directory and compare the result.")
        else:
            lines.append(
                "  All available images were used. Inspect the half sets, poses and angular coverage."
            )
    if p["status"] == "fail":
        hint = p["diagnostic_only"] or {}
        if hint.get("check") == "contrast polarity":
            lines.append("  Strong negative agreement: check the input image polarity.")
        elif hint.get("check") == "origin offset":
            shift = ", ".join(f"{v:.1f}" for v in hint["translate_backprojection_xyz_A"])
            lines.append(
                f"  Check the map origin: shifting the backprojection by ({shift}) A in XYZ "
                "improved agreement on the held-out half. No shift was applied."
            )
        else:
            lines.append("  Check that the map came from these particles and poses, in the same frame.")
    message = {
        "pass": "The fitted coordinates agree with density in the modeled region.",
        "fail": "Inspect the model placement, map origin and selected map/model pair.",
        "inconclusive": "Local density agreement is unclear; inspect the model overlaid on the reference.",
    }[m["status"]]
    lines.extend(["", f"Atomic model: {m['status'].upper()}. {message}"])
    if m["atoms_outside"]:
        lines.append(f"  {m['atoms_outside']:,} heavy atoms lie outside the map box.")
    if m["median_local_fsc"] is not None:
        lines.append(f"  Model-to-reference FSC: {m['median_local_fsc']:.2f} (local median).")
    if m["com_distance_A"] is not None:
        lines.append(
            f"  Local density centers are {m['com_distance_A']:.1f} A apart (diagnostic only)."
        )
    return "\n".join(lines)
