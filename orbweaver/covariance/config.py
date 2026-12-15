"""CLI configuration, kept separate from the numerical estimator."""

from pathlib import Path


def run_config(path):
    import jax
    import yaml

    from .stage import estimate_covariance

    path = Path(path).resolve()
    try:
        config = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML: {path}") from exc
    required = {"workdir", "output"}
    optional = {"probes", "model", "placement", "scratch", "batch_size", "block_size",
                "chunk_size", "frequency_budget", "diagnostics"}
    if (
        not isinstance(config, dict)
        or not required <= config.keys()
        or config.keys() - required - optional
    ):
        raise ValueError(f"Expected {sorted(required)}; optional fields are {sorted(optional)}")
    for key in (required | {"scratch", "probes", "model"}).intersection(config):
        if not isinstance(config[key], str) or not config[key]:
            raise ValueError(f"{key} must be a nonempty path")
        config[key] = path.parent / config[key]
    jax.config.update("jax_enable_x64", True)
    return estimate_covariance(**config)
