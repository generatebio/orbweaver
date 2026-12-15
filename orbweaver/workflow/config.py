"""Read a portable run configuration and reject ambiguous input combinations."""

import math
from pathlib import Path

import yaml


def _mapping(value, allowed, where):
    if not isinstance(value, dict) or not set(value) <= set(allowed):
        raise ValueError(f"{where}: expected a mapping with keys from {sorted(allowed)}")
    return value.copy()


def read_config(path):
    path = Path(path).resolve()
    try:
        cfg = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML: {path}") from exc
    sections = {
        "prepare": {"box_size", "flip", "frame", "symmetry", "batch_size", "backend"},
        "validation": {"particles", "seed", "allow_inconclusive"},
        "placement": {
            "sigma",
            "grid_spacing",
            "lowpass",
            "include_solvent",
            "shell_inner",
            "shell_outer",
            "distance",
            "chains",
        },
        "covariance": {
            "scratch",
            "batch_size",
            "block_size",
            "chunk_size",
            "frequency_budget",
        },
        "ensemble": {"cutoff"},
        "focus": {"chains", "distance"},
    }
    cfg = _mapping(cfg, {"output", "inputs", *sections}, "config")
    for key, fields in sections.items():
        cfg[key] = _mapping(cfg.get(key, {}), fields, key)
    inputs = _mapping(
        cfg.get("inputs"),
        {
            "workdir",
            "cryosparc",
            "relion",
            "project_root",
            "volume",
            "model",
            "probe_model",
            "focus_model",
            "probes",
            "passthrough",
            "image_sign",
            "path_prefix",
            "basic_ctf_only",
        },
        "inputs",
    )
    cfg["inputs"] = inputs
    kinds = set(inputs) & {"workdir", "cryosparc", "relion"}
    if len(kinds) != 1 or "model" not in inputs:
        raise ValueError("Specify one of workdir, cryosparc or relion, and the fitted model")
    if "workdir" in kinds:
        if cfg["prepare"] or set(inputs) - {
            "workdir",
            "model",
            "probes",
            "probe_model",
            "focus_model",
        }:
            raise ValueError("Prepared input must not be imported, expanded or reframed again")
    else:
        if not {"project_root", "volume"} <= inputs.keys():
            raise ValueError("Native input requires project_root and volume")
        if "relion" in kinds:
            if inputs.get("image_sign") not in (-1, 1) or "passthrough" in inputs:
                raise ValueError("RELION needs image_sign +/-1; passthrough is CryoSPARC-only")
        elif {"image_sign", "path_prefix"} & inputs.keys():
            raise ValueError("image_sign and path_prefix are RELION-only")
    if "probes" in inputs and ("probe_model" in inputs or cfg["placement"]):
        raise ValueError("Saved probes and placement options are mutually exclusive")
    if cfg["focus"] and "focus_model" not in inputs:
        raise ValueError("Post-measurement focus requires inputs.focus_model")
    if "probe_model" not in inputs and {"chains", "distance"} & cfg["placement"].keys():
        raise ValueError("Model distance and chain filtering require inputs.probe_model")
    for section, names in (
        ("prepare", ("box_size", "batch_size")),
        ("validation", ("particles",)),
        ("covariance", ("frequency_budget", "batch_size", "block_size", "chunk_size")),
    ):
        for name in set(names) & cfg[section].keys():
            v = cfg[section][name]
            if type(v) is not int or v <= 0:
                raise ValueError(f"{section}.{name} must be a positive integer")
    if "cutoff" in cfg["ensemble"]:
        cutoff = cfg["ensemble"]["cutoff"]
        if type(cutoff) not in (int, float) or not math.isfinite(cutoff) or cutoff <= 0:
            raise ValueError("ensemble.cutoff must be positive and finite")

    def resolve(value):
        if not isinstance(value, str) or not value.strip():
            raise ValueError("Expected a nonempty path in config")
        return (path.parent / value).resolve()

    cfg["output"] = resolve(cfg.get("output"))
    for key in inputs.keys() - {"image_sign", "path_prefix", "basic_ctf_only"}:
        inputs[key] = resolve(inputs[key])
    if "scratch" in cfg["covariance"]:
        cfg["covariance"]["scratch"] = resolve(cfg["covariance"]["scratch"])
    for options, key in (
        (inputs, "basic_ctf_only"),
        (cfg["prepare"], "flip"),
        (cfg["placement"], "include_solvent"),
        (cfg["validation"], "allow_inconclusive"),
    ):
        if key in options and type(options[key]) is not bool:
            raise ValueError(f"{key} must be a YAML boolean")
    return cfg
