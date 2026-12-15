"""Build the two JAX FFI libraries outside the installed package (Linux)."""

import fcntl
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory


def cuda_device():
    import jax

    devices = jax.local_devices()
    if len(devices) != 1 or not getattr(devices[0], "compute_capability", None):
        raise RuntimeError(
            "Covariance needs one visible NVIDIA GPU. Check the JAX CUDA backend and CUDA_VISIBLE_DEVICES."
        )
    return devices[0]


def kernel_library(source):
    import jax
    import jaxlib

    cap = str(cuda_device().compute_capability)
    if not re.fullmatch(r"[0-9]+\.[0-9]+", cap):
        raise RuntimeError(f"Unrecognized GPU compute capability: {cap}")
    nvcc = shutil.which("nvcc")
    if not nvcc:
        raise RuntimeError(
            "CUDA compiler nvcc not found on PATH; load the CUDA toolkit on the compute node."
        )
    flags = ["-std=c++17", "-O3", "-shared", "-Xcompiler", "-fPIC", "-arch=sm_" + cap.replace(".", "")]
    version = subprocess.check_output([nvcc, "--version"], text=True)
    key = hashlib.sha256(
        source.read_bytes()
        + json.dumps([flags, nvcc, version, jax.__version__, jaxlib.__version__]).encode()
    ).hexdigest()
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    root = base / "orbweaver" / "cuda" / key
    root.mkdir(parents=True, exist_ok=True)
    lib = root / (source.stem + ".so")
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not lib.exists():
            with TemporaryDirectory(dir=root) as tmp:
                output = Path(tmp) / lib.name
                cmd = [nvcc, *flags, "-I" + str(jax.ffi.include_dir()), "-o", str(output), str(source)]
                try:
                    subprocess.run(cmd, check=True)
                except subprocess.CalledProcessError as e:
                    raise RuntimeError(
                        f"nvcc could not build {source.name}; see compiler output above"
                    ) from e
                output.replace(lib)
    return lib
