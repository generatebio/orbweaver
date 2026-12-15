"""Local/Slurm coordinator; computational work stays in the existing stage APIs."""

import json
from pathlib import Path

import numpy as np

from ..io import open_prepared, prepare_particles, read_cryosparc, read_relion
from ..io.covariance import focus_covariances
from ..io.probes import place_probes, write_geometry
from ..probes.geometry import ProbeGrid
from ..validation import validate
from . import STAGES
from .checkpoints import checkpoint, digest, fingerprint, locked, track_attempt
from .config import read_config


def _files(paths):
    return {str(p): fingerprint(p) for p in paths}


def _source_revision():
    package = Path(__file__).resolve().parents[1]
    return digest(
        {
            str(p.relative_to(package)): fingerprint(p)
            for ext in ("*.py", "*.cu")
            for p in sorted(package.rglob(ext))
        }
    )


def _measure(workdir, probes, output, options):
    import jax

    from ..covariance.stage import estimate_covariance

    jax.config.update("jax_enable_x64", True)
    estimate_covariance(workdir, probes, output, diagnostics=False, **options)


def run(config, *, through="ensemble"):
    """Run or verify checkpoints in dependency order; never overwrite conflicting results."""
    from ..ensemble import infer_ensemble
    from ..io import write_covariance_report

    if through not in STAGES:
        raise ValueError(f"Unknown stage: {through}")
    cfg = read_config(config)
    root, inputs = cfg["output"], cfg["inputs"]
    state = {}
    revision = _source_revision()

    def step(name, inputs_and_options, action):
        key, state[name] = checkpoint(root, name, dict(code=revision, **inputs_and_options), action)
        print(f"{name}: {state[name]}", flush=True)
        return key

    with locked(root), track_attempt(cfg, through, revision, state):
        if through != "prepare" and not inputs["model"].is_file():
            raise FileNotFoundError(inputs["model"])
        if STAGES.index(through) >= STAGES.index("focus") and "focus_model" in inputs:
            if not inputs["focus_model"].is_file():
                raise FileNotFoundError(inputs["focus_model"])
        if STAGES.index(through) >= STAGES.index("placement"):
            for key in ("probe_model", "probes"):
                if key in inputs and not inputs[key].is_file():
                    raise FileNotFoundError(inputs[key])
        if "workdir" in inputs:
            workdir = inputs["workdir"]
            work = open_prepared(workdir)
            prepared = digest(_files((work.volume, work.stack, workdir / "metadata.npz")))
            state["prepare"] = "supplied"
        else:
            common = {
                "project_root": inputs["project_root"],
                "basic_ctf_only": inputs.get("basic_ctf_only", False),
            }
            if "cryosparc" in inputs:
                table = read_cryosparc(
                    inputs["cryosparc"], passthrough=inputs.get("passthrough"), **common
                )
            else:
                table = read_relion(
                    inputs["relion"],
                    image_sign=inputs["image_sign"],
                    path_prefix=inputs.get("path_prefix"),
                    **common,
                )
            settings = {"box_size": table.box, **cfg["prepare"]}
            paths = [
                inputs[k] for k in ("volume", "cryosparc", "passthrough", "relion") if k in inputs
            ]
            native_options = {
                k: v
                for k, v in inputs.items()
                if k not in ("model", "probe_model", "probes", "focus_model")
            }
            prepared = step(
                "prepare",
                {
                    "files": _files([*paths, *table.paths]),
                    "settings": settings,
                    "native": native_options,
                },
                lambda out: prepare_particles(table, inputs["volume"], out, **settings),
            )
            workdir = root / "prepare"
            work = open_prepared(workdir)
        if through == "prepare":
            return state

        options = cfg["validation"].copy()
        allow = options.pop("allow_inconclusive", False)
        model = inputs["model"]
        model_id = _files([model])
        step(
            "validate",
            {"prepared": prepared, "model": model_id, "options": options},
            lambda out: validate(workdir, model, out, **options),
        )
        verdict = json.loads((root / "validate/report.json").read_text())["status"]
        print(
            f"Frame check: {verdict.upper()} ({root / 'validate/summary.txt'})",
            flush=True,
        )
        if verdict != "pass" and not (allow and verdict == "inconclusive"):
            raise ValueError(
                f"Frame validation {verdict}; stopping before covariance. See "
                f"{root / 'validate/summary.txt'}"
            )
        if through == "validate":
            return state

        def place(out):
            if "probes" in inputs:
                grid = ProbeGrid.read(inputs["probes"], work.box, work.pixel_size)
                out.mkdir()
                write_geometry(out, grid, np.full(3, work.box * work.pixel_size / 2))
            else:
                place_probes(
                    work.volume,
                    out,
                    model=inputs.get("probe_model"),
                    sampling=work.pixel_size,
                    **cfg["placement"],
                )

        placed = step(
            "placement",
            {
                "prepared": prepared,
                "options": cfg["placement"],
                "files": _files([inputs[k] for k in ("probes", "probe_model") if k in inputs]),
            },
            place,
        )
        if through == "placement":
            return state
        measured = step(
            "covariance",
            {"prepared": prepared, "placement": placed, "options": cfg["covariance"]},
            lambda out: _measure(workdir, root / "placement/probes.npz", out, cfg["covariance"]),
        )
        if through == "covariance":
            return state
        measure_dir = root / "covariance"
        if "focus_model" in inputs:
            focus_model = inputs["focus_model"]
            measured = step(
                "focus",
                {
                    "measured": measured,
                    "model": _files([focus_model]),
                    "options": cfg["focus"],
                },
                lambda out: focus_covariances(
                    root / "covariance", out, focus_model, **cfg["focus"]
                ),
            )
            measure_dir = root / "focus"
        if through == "focus":
            return state
        step(
            "qc",
            {"measured": measured},
            lambda out: write_covariance_report(measure_dir, out),
        )
        if through == "ensemble":
            step(
                "ensemble",
                {"measured": measured, "model": model_id, "options": cfg["ensemble"]},
                lambda out: infer_ensemble(measure_dir, model, out, **cfg["ensemble"]),
            )
        return state
