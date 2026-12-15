"""Command-line interface to the Orbweaver workflow."""

import argparse
from pathlib import Path


def main(argv=None):
    from .validation.preflight import DEFAULT_PARTICLES
    from .validation.summary import format_summary
    from .workflow import STAGES

    parser = argparse.ArgumentParser(prog="orbweaver")
    sub = parser.add_subparsers(required=True, dest="command")
    workflow = sub.add_parser("run", help="run or resume a particle-to-ensemble workflow")
    workflow.add_argument("config", type=Path, help="workflow YAML; paths relative to this file")
    workflow.add_argument("--through", choices=STAGES,
                          default="ensemble", help="stop after this stage (default: ensemble)")
    ensemble = sub.add_parser("ensemble", help="infer an atomic C-alpha ensemble on CPU")
    ensemble.add_argument("source", type=Path, help="raw covariance directory (not qc/)")
    ensemble.add_argument("--model", type=Path, required=True, help="fitted protein PDB or mmCIF")
    ensemble.add_argument("--output", type=Path, required=True, help="new directory for the ensemble")
    ensemble.add_argument("--cutoff", type=float, default=15., help="ANM contact cutoff in angstroms (default 15)")
    place = sub.add_parser("place-probes", help="place Gaussian probes on a map (CPU only)")
    place.add_argument("--volume", required=True, type=Path, help="cubic isotropic MRC map")
    place.add_argument("--output", required=True, type=Path, help="new directory for NPZ and CMM")
    place.add_argument("--model", type=Path, help="keep probes near atoms in this fitted PDB/mmCIF")
    place.add_argument("--chains", nargs="+", help="restrict model filter to these chain IDs")
    for flag, default, meaning in (
        ("sigma", 7., "Gaussian probe standard deviation"),
        ("grid-spacing", 7., "distance between lattice sites"),
        ("lowpass", 8., "low-pass resolution before masking"),
        ("distance", 3., "maximum distance from a selected model atom"),
        ("shell-inner", 3., "inner solvent shell distance"),
        ("shell-outer", 8., "outer solvent shell distance"),
    ):
        place.add_argument("--"+flag, type=float, default=default,
                           help=meaning+" in angstroms (default: %(default)s)")
    place.add_argument("--include-solvent", action="store_true", help="append exterior shell probes")
    qc = sub.add_parser("covariance-report", help="regenerate covariance diagnostics on CPU")
    qc.add_argument("source", type=Path, help="directory with raw full and half-set matrices")
    qc.add_argument("--output", type=Path, help="new directory (default: SOURCE/qc)")
    cov = sub.add_parser("covariance", help="estimate full and half-set probe covariances on one GPU")
    cov.add_argument(
        "config", type=Path, nargs="?", help="YAML configuration; paths relative to this file"
    )
    cov.add_argument(
        "--check-gpu", action="store_true", help="compile/load kernels and test against NumPy"
    )
    check = sub.add_parser(
        "validate", help="check particles, map and fitted model in their supplied frames"
    )
    inputs = check.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--workdir", type=Path, help="prepared Orbweaver workdir (uses its volume.mrc)")
    inputs.add_argument("--cs", type=Path, help="refined CryoSPARC particle table")
    inputs.add_argument("--star", type=Path, help="refined RELION 3.1+ STAR")
    check.add_argument("--project-root", type=Path, help="root for native stack paths")
    check.add_argument("--volume", type=Path, help="map in the supplied pose frame (native inputs)")
    check.add_argument("--model", type=Path, required=True, help="fitted single-model PDB or mmCIF")
    check.add_argument(
        "--output", type=Path, required=True, help="new directory for JSON report and maps"
    )
    check.add_argument(
        "--particles",
        type=int,
        default=DEFAULT_PARTICLES,
        help="maximum original images (default: %(default)s)",
    )
    check.add_argument("--seed", type=int, default=0)
    check.add_argument("--image-sign", type=int, choices=[-1, 1], help="required for STAR")
    check.add_argument("--passthrough", type=Path, help="optional CS companion")
    check.add_argument(
        "--path-prefix", nargs=2, metavar=("OLD", "NEW"), help="relocate STAR stack paths"
    )
    check.add_argument(
        "--basic-ctf-only", action="store_true", help="acknowledge omitted higher-order optics"
    )
    check.add_argument("--flip", action="store_true", help="native poses for an already Z-flipped map")
    args = parser.parse_args(argv)
    if args.command == "run":
        try:
            from .workflow.run import run
            run(args.config, through=args.through)
        except (ValueError, KeyError, TypeError, OSError, ImportError, RuntimeError) as exc:
            workflow.exit(2, f"orbweaver run: {exc}\n")
        return 0
    if args.command == "ensemble":
        from .ensemble import infer_ensemble

        try:
            report = infer_ensemble(args.source, args.model, args.output, cutoff=args.cutoff)
        except (ValueError, KeyError, OSError, ImportError, RuntimeError) as exc:
            ensemble.exit(2, f"orbweaver ensemble: {exc}\n")
        print(f"Inferred covariance for {report['ca_sites']} C-alpha sites: {args.output}")
        return 0
    if args.command == "place-probes":
        from .io.probes import place_probes

        try:
            grid = place_probes(**{k: v for k, v in vars(args).items() if k != "command"})
        except (ValueError, TypeError, OSError, RuntimeError) as exc:
            place.exit(2, f"orbweaver place-probes: {exc}\n")
        print(f"{grid.n_molecular} molecular and {grid.n_probes-grid.n_molecular} solvent probes. "
              f"Inspect {args.output / 'probes.cmm'} with {args.volume}.")
        return 0
    if args.command == "covariance-report":
        from .io import write_covariance_report

        dest = args.output or args.source / "qc"
        try:
            write_covariance_report(args.source, dest)
        except (ValueError, KeyError, OSError, ImportError, RuntimeError) as exc:
            qc.exit(2, f"orbweaver covariance-report: {exc}\n")
        print(f"Covariance report: {dest / 'index.html'}")
        return 0
    if args.command == "covariance":
        from .covariance.config import run_config

        if args.check_gpu == bool(args.config):
            cov.error("specify either a configuration file or --check-gpu")

        try:
            if args.check_gpu:
                from .covariance.cuda.check import check_gpu
                import json

                print(json.dumps(check_gpu(), indent=2))
                return 0
            report = run_config(args.config)
        except (ValueError, TypeError, KeyError, OSError, ImportError, RuntimeError) as exc:
            cov.exit(2, f"orbweaver covariance: {exc}\n")
        print(f"Estimated {report['probes']} x {report['probes']} covariances on {report['device']}.")
        return 0
    from .io import read_cryosparc, read_relion
    from .validation import validate, validate_source

    options = {"particles": args.particles, "seed": args.seed}
    try:
        if args.workdir:
            if any(
                (
                    args.volume,
                    args.project_root,
                    args.passthrough,
                    args.path_prefix,
                    args.image_sign,
                    args.basic_ctf_only,
                    args.flip,
                )
            ):
                check.error("native-import options cannot be used with --workdir")
            report = validate(args.workdir, args.model, args.output, **options)
        else:
            if not args.project_root or not args.volume:
                check.error("native input requires --project-root and --volume")
            if args.cs:
                if args.image_sign or args.path_prefix:
                    check.error("--image-sign and --path-prefix are STAR options")
                table = read_cryosparc(
                    args.cs,
                    project_root=args.project_root,
                    passthrough=args.passthrough,
                    basic_ctf_only=args.basic_ctf_only,
                )
            else:
                if args.image_sign is None or args.passthrough:
                    check.error("--star requires --image-sign and does not take --passthrough")
                table = read_relion(
                    args.star,
                    project_root=args.project_root,
                    image_sign=args.image_sign,
                    path_prefix=args.path_prefix,
                    basic_ctf_only=args.basic_ctf_only,
                )
            report = validate_source(
                table, args.volume, args.model, args.output, flip=args.flip, **options
            )
    except (ValueError, OSError, KeyError, RuntimeError, ImportError) as exc:
        check.exit(2, f"orbweaver validate: {exc}\n")
    print(format_summary(report))
    print(f"\nFull results: {args.output / 'report.json'}")
    return {"pass": 0, "fail": 1, "inconclusive": 3}[report["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
