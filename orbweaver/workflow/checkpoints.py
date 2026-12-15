"""Publish and verify individual stages under a single run-directory lock."""

import fcntl
import hashlib
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def fingerprint(path):
    path = Path(path)
    st = path.stat()
    if not path.is_file():
        raise ValueError(f"Expected a file: {path}")
    if path.suffix.lower() in {".mrcs", ".mrc"} and st.st_size > (128 << 20):
        return {
            "size": st.st_size,
            "mtime_ns": st.st_mtime_ns,
            "inode": st.st_ino,
            "ctime_ns": st.st_ctime_ns,
        }
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            h.update(chunk)
    return {"sha256": h.hexdigest(), "size": st.st_size}


def inventory(directory):
    return {
        str(p.relative_to(directory)): fingerprint(p)
        for p in sorted(directory.rglob("*"))
        if p.is_file() and p != directory / "stage.json"
    }


@contextmanager
def locked(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".orbweaver.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another workflow is using {root}") from exc
        yield


@contextmanager
def track_attempt(cfg, through, revision, stages):
    """Keep a receipt even when the frame check or a later computation fails."""
    root = cfg["output"]
    started = datetime.now(timezone.utc)
    receipt = {
        "config": cfg,
        "through": through,
        "code": revision,
        "started_utc": started.isoformat(),
        "stages": stages,
    }
    try:
        yield
        receipt["status"] = "complete"
    except Exception as exc:
        receipt.update(status="failed", error=str(exc))
        raise
    finally:
        receipt.setdefault("status", "interrupted")
        receipt["finished_utc"] = datetime.now(timezone.utc).isoformat()
        attempts = root / ".attempts"
        attempts.mkdir(exist_ok=True)
        with NamedTemporaryFile(mode="w", dir=attempts, delete=False) as f:
            json.dump(receipt, f, indent=2, default=str)
            f.write("\n")
        Path(f.name).rename(attempts / (started.strftime("%Y%m%dT%H%M%S%fZ") + ".json"))


def checkpoint(root, name, signature, action):
    dest = root / name
    key = digest(signature)
    if dest.exists() or dest.is_symlink():
        manifest = dest / "stage.json"
        if not manifest.is_file():
            raise ValueError(f"Unmanaged or incomplete {dest}; use a new output directory")
        data = json.loads(manifest.read_text())
        if data.get("signature") != key or inventory(dest) != data.get("files"):
            raise ValueError(
                f"Changed inputs/settings or damaged {name} checkpoint: {dest}; "
                "use a new output directory"
            )
        return key, "reused"
    with TemporaryDirectory(dir=root, prefix=f".working-{name}-") as tmp:
        print(f"{name}: starting", flush=True)
        staging = Path(tmp) / name
        start = monotonic()
        action(staging)
        files = inventory(staging)
        if not files:
            raise RuntimeError(f"{name} produced no files")
        (staging / "stage.json").write_text(
            json.dumps(
                {
                    "signature": key,
                    "inputs": signature,
                    "files": files,
                    "seconds": monotonic() - start,
                },
                indent=2,
                default=str,
            )
            + "\n"
        )
        staging.rename(dest)
    return key, "computed"
