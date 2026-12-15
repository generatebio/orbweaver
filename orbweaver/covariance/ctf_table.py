import numpy as np

from .ctf import CTFParams


class CTFArray:
    """Array-backed CTF parameters that act like a list of CTFParams.

    Stores all CTF parameters as contiguous numpy arrays for fast loading,
    but supports indexing (ctf[i] -> CTFParams) and slicing (ctf[a:b] -> list)
    for backward compatibility with code expecting List[CTFParams].
    """

    __slots__ = (
        "defocus_u",
        "defocus_v",
        "astigmatism_angle",
        "voltage",
        "cs",
        "amplitude_contrast",
        "phase_shift",
        "b_factor",
        "_n",
    )

    def __init__(
        self,
        defocus_u,
        defocus_v,
        astigmatism_angle,
        voltage,
        cs,
        amplitude_contrast,
        phase_shift,
        b_factor=None,
    ):
        self.defocus_u = np.asarray(defocus_u, dtype=np.float32)
        self.defocus_v = np.asarray(defocus_v, dtype=np.float32)
        self.astigmatism_angle = np.asarray(astigmatism_angle, dtype=np.float32)
        self.voltage = np.asarray(voltage, dtype=np.float32)
        self.cs = np.asarray(cs, dtype=np.float32)
        self.amplitude_contrast = np.asarray(amplitude_contrast, dtype=np.float32)
        self.phase_shift = np.asarray(phase_shift, dtype=np.float32)
        self.b_factor = (
            np.asarray(b_factor, dtype=np.float32)
            if b_factor is not None
            else np.zeros(len(self.defocus_u), dtype=np.float32)
        )
        self._n = len(self.defocus_u)

    def __len__(self):
        return self._n

    def __getitem__(self, idx):
        if isinstance(idx, (int, np.integer)):
            return CTFParams(
                defocus_u=float(self.defocus_u[idx]),
                defocus_v=float(self.defocus_v[idx]),
                astigmatism_angle=float(self.astigmatism_angle[idx]),
                voltage=float(self.voltage[idx]),
                cs=float(self.cs[idx]),
                amplitude_contrast=float(self.amplitude_contrast[idx]),
                phase_shift=float(self.phase_shift[idx]),
            )
        elif isinstance(idx, slice):
            return [self[i] for i in range(*idx.indices(self._n))]
        elif isinstance(idx, (list, np.ndarray)):
            return [self[i] for i in idx]
        raise TypeError(f"Invalid index type: {type(idx)}")

    def __iter__(self):
        for i in range(self._n):
            yield self[i]
