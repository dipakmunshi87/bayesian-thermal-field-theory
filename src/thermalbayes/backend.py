# Copyright (c) 2026 Dipak Munshi.
# SPDX-License-Identifier: GPL-3.0-or-later
# This file is part of thermalbayes. See the LICENSE file for the full GPL-3.0 text.
"""Pluggable array backend: NumPy (default), JAX, or PyTorch.

The numerical core (FFT-diagonal covariances, conjugate gradient, Langevin
dynamics) is written against a small :class:`Backend` interface rather than
against NumPy directly, so the same code runs on CPU with NumPy or on CPU/GPU
with JAX or PyTorch.

Choosing a backend
------------------
- Set the environment variable ``THERMALBAYES_BACKEND`` to ``numpy``, ``jax`` or
  ``torch`` before importing, **or**
- call :func:`set_backend` at runtime.

```python
import thermalbayes as tb
tb.set_backend("jax")          # or "torch", or "numpy"
```

Design choices
--------------
- **float64 everywhere.** JAX and Torch default to float32; both backends here
  force float64 so results match NumPy to tight tolerances.
- **Reproducible randomness.** White noise is drawn with a NumPy
  ``Generator`` (seeded) and moved to the backend. This keeps results identical
  across backends for the same seed and sidesteps the differing RNG APIs; the
  heavy FFT/solve work still runs on the chosen backend/device.
- **Lattice geometry and the dense fallbacks stay in NumPy** — they are cheap,
  run once, and never touch the hot path.
"""

from __future__ import annotations

import math
import os
from typing import Any, TypeAlias

import numpy as np

__all__ = ["Backend", "get_backend", "set_backend", "available_backends", "to_numpy"]

#: Any backend array (numpy.ndarray, jax.Array, or torch.Tensor).
NDArrayLike: TypeAlias = Any


class Backend:
    """Abstract array backend. Subclasses wrap numpy / jax.numpy / torch."""

    name: str

    # -- creation / conversion ------------------------------------------------
    def asarray(self, x: Any) -> NDArrayLike:  # noqa: D102
        raise NotImplementedError

    def to_numpy(self, x: Any) -> np.ndarray:  # noqa: D102
        raise NotImplementedError

    def to_float(self, x: Any) -> float:
        """Convert a 0-d array / scalar to a Python float."""
        return float(self.to_numpy(x))

    def zeros(self, shape: tuple[int, ...]) -> NDArrayLike:  # noqa: D102
        raise NotImplementedError

    def zeros_like(self, x: NDArrayLike) -> NDArrayLike:  # noqa: D102
        raise NotImplementedError

    def stack(self, xs: list[NDArrayLike]) -> NDArrayLike:  # noqa: D102
        raise NotImplementedError

    # -- FFT ------------------------------------------------------------------
    def fftn(self, x: NDArrayLike) -> NDArrayLike:  # noqa: D102
        raise NotImplementedError

    def ifftn(self, x: NDArrayLike) -> NDArrayLike:  # noqa: D102
        raise NotImplementedError

    def real(self, x: NDArrayLike) -> NDArrayLike:  # noqa: D102
        raise NotImplementedError

    # -- elementwise ----------------------------------------------------------
    def sqrt(self, x: NDArrayLike) -> NDArrayLike:  # noqa: D102
        raise NotImplementedError

    def exp(self, x: NDArrayLike) -> NDArrayLike:  # noqa: D102
        raise NotImplementedError

    def log(self, x: NDArrayLike) -> NDArrayLike:  # noqa: D102
        raise NotImplementedError

    def abs(self, x: NDArrayLike) -> NDArrayLike:  # noqa: D102
        raise NotImplementedError

    def clip_min(self, x: NDArrayLike, lo: float) -> NDArrayLike:
        """Clip ``x`` from below at the scalar ``lo``."""
        raise NotImplementedError

    def where(self, cond: np.ndarray, a: NDArrayLike, b: NDArrayLike) -> NDArrayLike:  # noqa: D102
        raise NotImplementedError

    def roll(self, x: NDArrayLike, shift: int, axis: int) -> NDArrayLike:  # noqa: D102
        raise NotImplementedError

    # -- reductions -----------------------------------------------------------
    def sum(self, x: NDArrayLike) -> NDArrayLike:  # noqa: D102
        raise NotImplementedError

    def mean(self, x: NDArrayLike) -> NDArrayLike:  # noqa: D102
        raise NotImplementedError

    def amax(self, x: NDArrayLike) -> float:
        """Return the maximum element as a Python float."""
        raise NotImplementedError

    # -- helpers --------------------------------------------------------------
    def dot(self, a: NDArrayLike, b: NDArrayLike) -> float:
        """Real inner product ``⟨a, b⟩`` as a Python float."""
        return self.to_float(self.sum(a * b))

    def white_noise(self, shape: tuple[int, ...], rng: np.random.Generator) -> NDArrayLike:
        """Standard-normal noise drawn in NumPy and moved to the backend."""
        return self.asarray(rng.standard_normal(shape))

    def __repr__(self) -> str:
        return f"<thermalbayes backend: {self.name}>"


class NumpyBackend(Backend):
    """The default backend; plain NumPy, CPU, float64."""

    name = "numpy"

    def asarray(self, x: Any) -> np.ndarray:
        return np.asarray(x, dtype=np.float64)

    def to_numpy(self, x: Any) -> np.ndarray:
        return np.asarray(x)

    def zeros(self, shape: tuple[int, ...]) -> np.ndarray:
        return np.zeros(shape, dtype=np.float64)

    def zeros_like(self, x: np.ndarray) -> np.ndarray:
        return np.zeros_like(x)

    def stack(self, xs: list[np.ndarray]) -> np.ndarray:
        return np.stack(xs)

    def fftn(self, x: np.ndarray) -> np.ndarray:
        return np.fft.fftn(x)

    def ifftn(self, x: np.ndarray) -> np.ndarray:
        return np.fft.ifftn(x)

    def real(self, x: np.ndarray) -> np.ndarray:
        return np.real(x)

    def sqrt(self, x: np.ndarray) -> np.ndarray:
        return np.sqrt(x)

    def exp(self, x: np.ndarray) -> np.ndarray:
        return np.exp(x)

    def log(self, x: np.ndarray) -> np.ndarray:
        return np.log(x)

    def abs(self, x: np.ndarray) -> np.ndarray:
        return np.abs(x)

    def clip_min(self, x: np.ndarray, lo: float) -> np.ndarray:
        return np.maximum(x, lo)

    def where(self, cond: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.where(cond, a, b)

    def roll(self, x: np.ndarray, shift: int, axis: int) -> np.ndarray:
        return np.roll(x, shift, axis=axis)

    def sum(self, x: np.ndarray) -> np.ndarray:
        return np.sum(x)

    def mean(self, x: np.ndarray) -> np.ndarray:
        return np.mean(x)

    def amax(self, x: np.ndarray) -> float:
        return float(np.max(x))


class JaxBackend(Backend):
    """JAX backend (CPU/GPU/TPU), float64 enabled."""

    name = "jax"

    def __init__(self) -> None:
        import jax

        jax.config.update("jax_enable_x64", True)
        import jax.numpy as jnp

        self._jnp = jnp

    def asarray(self, x: Any) -> Any:
        return self._jnp.asarray(np.asarray(x), dtype=self._jnp.float64)

    def to_numpy(self, x: Any) -> np.ndarray:
        return np.asarray(x)

    def zeros(self, shape: tuple[int, ...]) -> Any:
        return self._jnp.zeros(shape, dtype=self._jnp.float64)

    def zeros_like(self, x: Any) -> Any:
        return self._jnp.zeros_like(x)

    def stack(self, xs: list[Any]) -> Any:
        return self._jnp.stack(xs)

    def fftn(self, x: Any) -> Any:
        return self._jnp.fft.fftn(x)

    def ifftn(self, x: Any) -> Any:
        return self._jnp.fft.ifftn(x)

    def real(self, x: Any) -> Any:
        return self._jnp.real(x)

    def sqrt(self, x: Any) -> Any:
        return self._jnp.sqrt(x)

    def exp(self, x: Any) -> Any:
        return self._jnp.exp(x)

    def log(self, x: Any) -> Any:
        return self._jnp.log(x)

    def abs(self, x: Any) -> Any:
        return self._jnp.abs(x)

    def clip_min(self, x: Any, lo: float) -> Any:
        return self._jnp.maximum(x, lo)

    def where(self, cond: np.ndarray, a: Any, b: Any) -> Any:
        return self._jnp.where(self._jnp.asarray(cond), a, b)

    def roll(self, x: Any, shift: int, axis: int) -> Any:
        return self._jnp.roll(x, shift, axis=axis)

    def sum(self, x: Any) -> Any:
        return self._jnp.sum(x)

    def mean(self, x: Any) -> Any:
        return self._jnp.mean(x)

    def amax(self, x: Any) -> float:
        return float(self._jnp.max(x))


class TorchBackend(Backend):
    """PyTorch backend (CPU/GPU), float64."""

    name = "torch"

    def __init__(self, device: str | None = None) -> None:
        import torch

        self._torch = torch
        self._device = torch.device(device) if device is not None else None
        self._dtype = torch.float64

    def asarray(self, x: Any) -> Any:
        t = self._torch
        if isinstance(x, t.Tensor):
            out = x.to(self._dtype)
        else:
            out = t.as_tensor(np.asarray(x, dtype=np.float64), dtype=self._dtype)
        return out.to(self._device) if self._device is not None else out

    def to_numpy(self, x: Any) -> np.ndarray:
        if isinstance(x, self._torch.Tensor):
            return x.detach().cpu().numpy()
        return np.asarray(x)

    def zeros(self, shape: tuple[int, ...]) -> Any:
        return self._torch.zeros(shape, dtype=self._dtype, device=self._device)

    def zeros_like(self, x: Any) -> Any:
        return self._torch.zeros_like(x)

    def stack(self, xs: list[Any]) -> Any:
        return self._torch.stack(xs)

    def fftn(self, x: Any) -> Any:
        return self._torch.fft.fftn(x)

    def ifftn(self, x: Any) -> Any:
        return self._torch.fft.ifftn(x)

    def real(self, x: Any) -> Any:
        return self._torch.real(x) if x.is_complex() else x

    def sqrt(self, x: Any) -> Any:
        return self._torch.sqrt(x)

    def exp(self, x: Any) -> Any:
        return self._torch.exp(x)

    def log(self, x: Any) -> Any:
        return self._torch.log(x)

    def abs(self, x: Any) -> Any:
        return self._torch.abs(x)

    def clip_min(self, x: Any, lo: float) -> Any:
        return self._torch.clamp(x, min=lo)

    def where(self, cond: np.ndarray, a: Any, b: Any) -> Any:
        mask = self._torch.as_tensor(np.asarray(cond), dtype=self._torch.bool)
        if self._device is not None:
            mask = mask.to(self._device)
        return self._torch.where(mask, self.asarray(a), self.asarray(b))

    def roll(self, x: Any, shift: int, axis: int) -> Any:
        return self._torch.roll(x, shifts=shift, dims=axis)

    def sum(self, x: Any) -> Any:
        return self._torch.sum(x)

    def mean(self, x: Any) -> Any:
        return self._torch.mean(x)

    def amax(self, x: Any) -> float:
        return float(self._torch.max(x))


_BACKENDS: dict[str, type[Backend]] = {
    "numpy": NumpyBackend,
    "jax": JaxBackend,
    "torch": TorchBackend,
}

_current: Backend = NumpyBackend()


def available_backends() -> list[str]:
    """Return the backends that can actually be imported in this environment."""
    found = ["numpy"]
    for name in ("jax", "torch"):
        try:
            __import__(name)
            found.append(name)
        except ImportError:
            pass
    return found


def set_backend(name: str, **kwargs: Any) -> Backend:
    """Select the global array backend.

    Parameters
    ----------
    name:
        One of ``"numpy"``, ``"jax"`` or ``"torch"``.
    **kwargs:
        Backend-specific options (e.g. ``device="cuda"`` for torch).

    Returns
    -------
    Backend
        The activated backend.

    Raises
    ------
    ValueError
        If ``name`` is unknown.
    ImportError
        If the requested backend's package is not installed.
    """
    global _current
    key = name.lower()
    if key not in _BACKENDS:
        raise ValueError(f"unknown backend {name!r}; choose from {sorted(_BACKENDS)}")
    _current = _BACKENDS[key](**kwargs)
    return _current


def get_backend() -> Backend:
    """Return the currently active backend."""
    return _current


def to_numpy(x: Any) -> np.ndarray:
    """Convert a backend array to a NumPy array (for plotting, metrics, I/O)."""
    return _current.to_numpy(x)


# Honour the environment variable at import time.
_env = os.environ.get("THERMALBAYES_BACKEND")
if _env:
    try:
        set_backend(_env)
    except (ValueError, ImportError) as exc:  # pragma: no cover - env misconfig
        import warnings

        warnings.warn(f"THERMALBAYES_BACKEND={_env!r} ignored: {exc}", stacklevel=2)

# `math` is re-exported for modules that need scalar transcendentals.
_LOG_TWO_PI = math.log(2.0 * math.pi)
