"""Exercise real native import and preflight; substitute only explicitly named stages."""

import json
import runpy
from pathlib import Path

import pytest
import numpy as np
import yaml

import orbweaver.workflow.run as runner
from orbweaver import ensemble, io
from orbweaver.workflow.checkpoints import locked


@pytest.fixture
def demo(tmp_path):
    example = Path(__file__).resolve().parents[2] / "examples/particle-to-ensemble"
    runpy.run_path(str(example / "make_demo.py"))["generate"](tmp_path / "input")
    path = tmp_path / "config.yaml"
    path.write_bytes((example / "config.yaml").read_bytes())
    return path


def test_restart_after_qc_failure_never_repeats_measurement(demo, monkeypatch):
    calls = []

    def measure(work, probes, out, options):
        calls.append("gpu")
        assert Path(probes).is_file()
        out.mkdir()
        (out / "raw").write_bytes(b"measurement checkpoint placeholder")

    def fail(source, out):
        out.mkdir()
        raise RuntimeError("injected QC failure")

    def finish(source, out):
        out.mkdir()
        (out / "done").write_text("ok")

    monkeypatch.setattr(runner, "_measure", measure)
    monkeypatch.setattr(io, "write_covariance_report", fail)
    monkeypatch.setattr(ensemble, "infer_ensemble", lambda source, model, out: finish(source, out))
    with pytest.raises(RuntimeError, match="injected QC"):
        runner.run(demo)
    root = demo.parent / "results"
    assert not (root / "qc").exists() and (root / "covariance/stage.json").is_file()
    receipt = json.loads(next((root / ".attempts").glob("*.json")).read_text())
    assert receipt["status"] == "failed" and receipt["error"] == "injected QC failure"
    monkeypatch.setattr(io, "write_covariance_report", finish)
    state = runner.run(demo)
    assert state["qc"] == state["ensemble"] == "computed"
    assert state["covariance"] == "reused"
    assert set(runner.run(demo).values()) == {"reused"}
    (root / "covariance/raw").write_text("corrupted")
    with pytest.raises(ValueError, match="damaged covariance"):
        runner.run(demo)
    assert calls == ["gpu"]


@pytest.mark.parametrize("verdict", ["fail", "inconclusive"])
def test_frame_gate_precedes_gpu(demo, monkeypatch, verdict):
    def fake_validate(work, model, out, **options):
        out.mkdir()
        (out / "report.json").write_text(json.dumps({"status": verdict}))

    monkeypatch.setattr(runner, "validate", fake_validate)
    with pytest.raises(ValueError, match="stopping before covariance"):
        runner.run(demo)
    assert not (demo.parent / "results/placement").exists()
    with demo.open("a") as file:
        file.write("\nvalidation: {allow_inconclusive: true}\n")
    if verdict == "inconclusive":
        assert runner.run(demo, through="placement")["validate"] == "reused"
    else:
        with pytest.raises(ValueError, match="Frame validation fail"):
            runner.run(demo, through="placement")


def test_changed_native_input_and_concurrent_writers_are_rejected(demo):
    runner.run(demo, through="prepare")
    table = demo.parent / "input/particles.star"
    with table.open("a") as f:
        f.write("\n# changed input\n")
    with pytest.raises(ValueError, match="Changed inputs"):
        runner.run(demo, through="prepare")
    with locked(demo.parent / "results"), pytest.raises(RuntimeError, match="Another workflow"):
        runner.run(demo)


def test_focus_uses_selected_raw_matrices(demo, monkeypatch):
    cfg = yaml.safe_load(demo.read_text())
    cfg["inputs"]["focus_model"] = "input/region.pdb"
    demo.write_text(yaml.safe_dump(cfg))
    with pytest.raises(FileNotFoundError, match="region.pdb"):
        runner.run(demo)
    assert not (demo.parent / "results/prepare").exists()
    model = demo.parent / cfg["inputs"]["model"]
    # The last site is in the connected lobe selected by this demo's envelope mask.
    site = [s for s in model.read_text().splitlines() if s.startswith("ATOM")][-1]
    (model.parent / "region.pdb").write_text(site + "\nEND\n")
    cfg["focus"] = {"distance": 8}
    demo.write_text(yaml.safe_dump(cfg))

    def measure(work, probes, out, options):
        with np.load(probes) as grid:
            n = len(grid["positions"])
            c = np.arange(n * n).reshape(n, n).astype(float)
            out.mkdir()
            io.write_probe_covariances(
                out,
                c,
                c + 1,
                c + 2,
                **dict(grid),
                target_indices=np.array([0]),
                mu_hat=np.array([1.0]),
            )

    monkeypatch.setattr(runner, "_measure", measure)
    state = runner.run(demo, through="focus")
    assert state["focus"] == "computed"
    root = demo.parent / "results"
    with (
        np.load(root / "covariance/probe_covariance.npz") as raw,
        np.load(root / "focus/probe_covariance.npz") as focus,
    ):
        idx = focus["source_probe_indices"]
        assert 0 < len(idx) < len(raw["positions"])
        expected = raw["C_probe"][np.ix_(idx, idx)]
        np.testing.assert_array_equal(focus["C_probe"], expected)
        for i in range(2):
            np.testing.assert_array_equal(
                np.load(root / "focus" / f"C_half{i}.npy"), expected + i + 1
            )
