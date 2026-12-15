from dataclasses import dataclass
from typing import List, Tuple

import numpy as np

import jax.numpy as jnp
from jax import jit


@dataclass
class CTFParams:
    """
    CTF parameters for cryo-EM imaging.

    Attributes
    ----------
    defocus_u : float
        Defocus along first principal axis in Angstroms (underfocus positive)
    defocus_v : float
        Defocus along second principal axis in Angstroms
    astigmatism_angle : float
        Angle of astigmatism in degrees
    voltage : float
        Acceleration voltage in kV (default 300)
    cs : float
        Spherical aberration in mm (default 2.7)
    amplitude_contrast : float
        Fraction of amplitude contrast (default 0.1)
    phase_shift : float
        Phase shift in degrees (default 0, for phase plate)
    b_factor : float
        Envelope B-factor in Å² (default 0)
    """

    defocus_u: float
    defocus_v: float
    astigmatism_angle: float = 0.0
    voltage: float = 300.0
    cs: float = 2.7
    amplitude_contrast: float = 0.1
    phase_shift: float = 0.0
    b_factor: float = 0.0

    @property
    def defocus(self) -> float:
        """Mean defocus."""
        return (self.defocus_u + self.defocus_v) / 2.0

    @property
    def astigmatism(self) -> float:
        """Astigmatism magnitude."""
        return abs(self.defocus_u - self.defocus_v)

    @classmethod
    def from_defocus(cls, defocus: float, **kwargs) -> "CTFParams":
        """Create CTFParams with isotropic defocus."""
        return cls(defocus_u=defocus, defocus_v=defocus, **kwargs)


def electron_wavelength(voltage_kv: float) -> float:
    """
    Compute relativistic electron wavelength.

    Parameters
    ----------
    voltage_kv : float
        Acceleration voltage in kV

    Returns
    -------
    wavelength : float
        Wavelength in Angstroms
    """
    # Physical constants
    h = 6.62607015e-34  # Planck's constant (J·s)
    m0 = 9.1093837015e-31  # Electron rest mass (kg)
    e = 1.602176634e-19  # Elementary charge (C)
    c = 299792458.0  # Speed of light (m/s)

    voltage = voltage_kv * 1000  # Convert to V

    # Relativistic wavelength
    wavelength = h / np.sqrt(2 * m0 * e * voltage * (1 + e * voltage / (2 * m0 * c**2)))

    return wavelength * 1e10  # Convert to Angstroms


_ctf_jit_cache = {}


def _compute_ctf_batch_jax(
    shape: Tuple[int, int],
    pixel_size: float,
    params_list: List[CTFParams],
    centered: bool = True,
) -> np.ndarray:
    """JAX implementation of batch CTF computation (~200x faster)."""
    ny, nx = shape
    cache_key = (ny, nx, pixel_size, centered, params_list[0].voltage)

    # Get or create JIT-compiled function
    if cache_key not in _ctf_jit_cache:
        # Build frequency grid
        if centered:
            fy = jnp.fft.fftshift(jnp.fft.fftfreq(ny, pixel_size))
            fx = jnp.fft.fftshift(jnp.fft.fftfreq(nx, pixel_size))
        else:
            fy = jnp.fft.fftfreq(ny, pixel_size)
            fx = jnp.fft.fftfreq(nx, pixel_size)

        Fy, Fx = jnp.meshgrid(fy, fx, indexing="ij")
        s2 = Fx**2 + Fy**2
        angle = jnp.arctan2(Fy, Fx)
        wavelength = electron_wavelength(params_list[0].voltage)

        # Create JIT-compiled function with captured constants
        @jit
        def _compute(du, dv, aa, w, ps, c, bf):
            du = du[:, None, None]
            dv = dv[:, None, None]
            aa = aa[:, None, None]
            w = w[:, None, None]
            ps = ps[:, None, None]
            c = c[:, None, None]
            bf = bf[:, None, None]

            defocus = 0.5 * (du + dv) + 0.5 * (du - dv) * jnp.cos(2 * (angle - aa))
            cs_ang = c * 1e7
            chi = jnp.pi * wavelength * s2 * (defocus - 0.5 * cs_ang * wavelength**2 * s2)
            chi = chi + ps

            ctf = -jnp.sqrt(1 - w**2) * jnp.sin(chi) - w * jnp.cos(chi)
            envelope = jnp.exp(-bf * s2 / 4)
            return (ctf * envelope).astype(jnp.float32)

        _ctf_jit_cache[cache_key] = _compute

    _compute = _ctf_jit_cache[cache_key]

    # Extract parameters as numpy arrays first (much faster than jnp.array on lists)
    defocus_u = np.array([p.defocus_u for p in params_list], dtype=np.float32)
    defocus_v = np.array([p.defocus_v for p in params_list], dtype=np.float32)
    ast_angle = np.radians(np.array([p.astigmatism_angle for p in params_list], dtype=np.float32))
    amp_contrast = np.array([p.amplitude_contrast for p in params_list], dtype=np.float32)
    phase_shift = np.radians(np.array([p.phase_shift for p in params_list], dtype=np.float32))
    cs = np.array([p.cs for p in params_list], dtype=np.float32)
    b_factor = np.array([p.b_factor for p in params_list], dtype=np.float32)

    # Convert to JAX arrays in one batch (transfers to GPU)
    result = _compute(
        jnp.asarray(defocus_u),
        jnp.asarray(defocus_v),
        jnp.asarray(ast_angle),
        jnp.asarray(amp_contrast),
        jnp.asarray(phase_shift),
        jnp.asarray(cs),
        jnp.asarray(b_factor),
    )
    return np.array(result)


def compute_ctf_array_batch(params, image_shape, pixel_size):
    return _compute_ctf_batch_jax(image_shape, pixel_size, params, centered=True)
