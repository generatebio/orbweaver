"""Read refined RELION optics/particles STAR tables without opening image stacks."""

from ast import literal_eval
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from .particles import ParticleTable, vector


def _required(frame, fields, block):
    missing = set(fields.split()) - set(frame.columns)
    if missing:
        raise ValueError(f"Missing RELION {block} fields: {sorted(missing)}")


def _nonzero_coefficients(values):
    for value in values:
        coeffs = np.asarray(literal_eval(value) if isinstance(value, str) else value, dtype=float)
        if np.any(coeffs != 0):
            return True
    return False


def _check_optics(optics, particles, basic_ctf_only):
    omitted = set()
    for block in (optics, particles):
        for key in (
            "rlnCtfDataAreCtfPremultiplied",
            "rlnCtfDataArePhaseFlipped",
            "rlnCtfDataAreCtfCorrected",
        ):
            if key in block and np.any(block[key] != 0):
                raise ValueError(f"Unsupported preprocessed images: {key}")
        for key in ("rlnOddZernike", "rlnEvenZernike", "rlnBeamTiltX", "rlnBeamTiltY"):
            if key in block and _nonzero_coefficients(block[key]):
                omitted.add(key)
        mag = ("rlnMagMat00", "rlnMagMat01", "rlnMagMat10", "rlnMagMat11")
        if any(k in block for k in mag):
            _required(block, " ".join(mag), "magnification matrix")
            if np.any(block[list(mag)].to_numpy() != [1, 0, 0, 1]):
                omitted.update(mag)
    if omitted and not basic_ctf_only:
        raise ValueError(f"Unsupported optics {sorted(omitted)}; requires basic_ctf_only=True")
    return sorted(omitted)


def _stack_refs(names, project_root, path_prefix):
    refs = names.str.extract(r"^([0-9]+)@(.+)$")
    if refs.isna().any().any():
        raise ValueError("Expected RELION rlnImageName 'one-based-index@stack'")
    indices = refs[0].to_numpy(dtype=np.int64)
    if np.any(indices < 1):
        raise ValueError("RELION image indices start at one")
    unique, ids = np.unique(refs[1].to_numpy(dtype=str), return_inverse=True)
    if path_prefix is not None:
        old, new = map(Path, path_prefix)
        if not (old.is_absolute() and new.is_absolute()):
            raise ValueError("path_prefix must contain two absolute directories")
    paths = []
    for name in unique:
        path = project_root / name
        if path_prefix is not None and path.is_relative_to(old):
            path = new / path.relative_to(old)
        paths.append(path.resolve())
    if len(set(paths)) != len(paths):
        raise ValueError("Multiple stack names resolve to the same path")
    return tuple(paths), ids, indices - 1, unique.tolist()


def _join_optics(p, optics, basic_ctf_only):
    _required(
        p,
        "rlnImageName rlnOpticsGroup rlnAngleRot rlnAngleTilt rlnAnglePsi "
        "rlnOriginXAngst rlnOriginYAngst rlnRandomSubset rlnDefocusU rlnDefocusV rlnDefocusAngle",
        "particle",
    )
    _required(
        optics,
        "rlnOpticsGroup rlnImageSize rlnImagePixelSize rlnVoltage "
        "rlnSphericalAberration rlnAmplitudeContrast",
        "optics",
    )
    if any(k in p for k in ("rlnOriginX", "rlnOriginY", "rlnOriginZAngst", "rlnTomoName")):
        raise ValueError("Legacy pixel origins or tomography metadata are not supported")
    for block in (p, optics):
        vector(block.rlnOpticsGroup.to_numpy(), len(block), "optics group", integer=True)
    if (
        p.empty
        or not optics.rlnOpticsGroup.is_unique
        or not p.rlnOpticsGroup.isin(optics.rlnOpticsGroup).all()
    ):
        raise ValueError("Empty particle table or missing/duplicate optics group")
    optics = optics.set_index("rlnOpticsGroup")
    used = optics.loc[p.rlnOpticsGroup.unique()]
    omitted = _check_optics(used, p, basic_ctf_only)
    if "rlnImageDimensionality" in used and np.any(used.rlnImageDimensionality != 2):
        raise ValueError("Expected 2D particle images")
    boxes = vector(used.rlnImageSize, len(used), "box size", integer=True)
    px = vector(used.rlnImagePixelSize, len(used), "pixel size")
    if np.any(boxes != boxes[0]) or np.any(px != px[0]):
        raise ValueError("Optics groups must use a common sampling grid")
    return optics.loc[p.rlnOpticsGroup], int(boxes[0]), float(px[0]), omitted


def _ctf(p, optics):
    fields = (
        ("defocus_u", "rlnDefocusU"),
        ("defocus_v", "rlnDefocusV"),
        ("astigmatism_angle", "rlnDefocusAngle"),
        ("voltage", "rlnVoltage"),
        ("cs", "rlnSphericalAberration"),
        ("amplitude_contrast", "rlnAmplitudeContrast"),
        ("phase_shift", "rlnPhaseShift"),
    )
    result = {}
    for key, col in fields:
        if col in p and col in optics and not np.array_equal(p[col].to_numpy(), optics[col].to_numpy()):
            raise ValueError(f"Conflicting particle and optics values for {col}")
        src = p if col in p else optics
        # Only phase shift is optional in both tables.
        result[key] = (
            src[col].to_numpy(dtype=np.float32) if col in src else np.zeros(len(p), dtype=np.float32)
        )
    return result


def read_relion(particles, *, project_root, image_sign, path_prefix=None, basic_ctf_only=False):
    """Read a 3.1+ refined single-particle STAR in original particle-row order.

    image_sign is the multiplier (+1 or -1) required by the supplied stack.
    path_prefix=(old_root, new_root) optionally relocates absolute stack names.
    basic_ctf_only records explicit omission of higher-order aberrations;
    it cannot undo preprocessing such as CTF premultiplication.
    """
    import starfile

    if isinstance(image_sign, bool) or image_sign not in (-1, 1):
        raise ValueError("image_sign must be +1 or -1")
    blocks = starfile.read(particles, always_dict=True, parse_as_string=["rlnImageName"])
    if not {"particles", "optics"} <= blocks.keys():
        raise ValueError("Expected a RELION 3.1+ STAR with optics and particles blocks")
    p = blocks["particles"]
    optics, box, px, omitted = _join_optics(p, blocks["optics"], basic_ctf_only)
    root = Path(project_root).resolve()
    paths, path_ids, indices, names = _stack_refs(p.rlnImageName, root, path_prefix)
    angles = p[["rlnAnglePsi", "rlnAngleTilt", "rlnAngleRot"]].to_numpy(dtype=float)
    rotations = Rotation.from_euler("ZYZ", -angles, degrees=True).as_matrix()
    shifts_A = p[["rlnOriginXAngst", "rlnOriginYAngst"]].to_numpy(dtype=float)
    n = len(p)
    halves = vector(p.rlnRandomSubset, n, "random subset", integer=True)
    if not np.isin(halves, [1, 2]).all():
        raise ValueError("rlnRandomSubset must be 1 or 2")

    table = ParticleTable(
        paths,
        path_ids,
        indices,
        np.arange(n),
        rotations.astype(np.float32),
        shifts_A,
        np.full(n, image_sign, dtype=np.int8),
        (halves - 1).astype(np.uint32),
        _ctf(p, optics),
        box,
        px,
        {
            "format": "relion",
            "source": str(Path(particles).resolve()),
            "project_root": str(root),
            "source_stack_names": names,
            "uid_kind": "source_row",
            "path_prefix": list(map(str, path_prefix)) if path_prefix else None,
            "basic_ctf_only": basic_ctf_only,
            "omitted_optics": omitted,
        },
    )
    table.validate()
    return table
