"""Array backend helpers.

NumPy is the default CPU backend. PyTorch is optional and kept behind this
small adapter so the same reference kernels can later run on CUDA tensors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Backend:
    """Minimal array backend used by the migration reference code."""

    name: str = "numpy"
    device: str = "cpu"
    dtype: Any = np.float64

    @property
    def is_torch(self) -> bool:
        return self.name == "torch"

    @property
    def xp(self) -> Any:
        if not self.is_torch:
            return np
        import torch

        return torch

    def asarray(self, data: Any) -> Any:
        if not self.is_torch:
            return np.asarray(data, dtype=self.dtype)

        torch = self.xp
        dtype = self.dtype
        if dtype is np.float64:
            dtype = torch.float64
        elif dtype is np.float32:
            dtype = torch.float32
        return torch.as_tensor(data, dtype=dtype, device=self.device)

    def zeros(self, shape: tuple[int, ...]) -> Any:
        if not self.is_torch:
            return np.zeros(shape, dtype=self.dtype)
        return self.xp.zeros(shape, dtype=self.asarray([0.0]).dtype, device=self.device)

    def full(self, shape: tuple[int, ...], fill_value: Any) -> Any:
        if not self.is_torch:
            return np.full(shape, fill_value, dtype=self.dtype)
        return self.xp.full(shape, fill_value, dtype=self.asarray([0.0]).dtype, device=self.device)

    def zeros_like(self, array: Any) -> Any:
        if not self.is_torch:
            return np.zeros_like(array)
        return self.xp.zeros_like(array)

    def moveaxis(self, array: Any, source: int, destination: int) -> Any:
        if not self.is_torch:
            return np.moveaxis(array, source, destination)
        return self.xp.movedim(array, source, destination)

    def to_numpy(self, array: Any) -> np.ndarray:
        if not self.is_torch:
            return np.asarray(array)
        return array.detach().cpu().numpy()


def get_backend(name: str = "numpy", device: str = "cpu") -> Backend:
    """Return a backend descriptor.

    Parameters
    ----------
    name:
        ``"numpy"`` or ``"torch"``. Torch is imported lazily.
    device:
        Torch device string. Keep ``"cpu"`` for the current migration target;
        use ``"cuda"`` later without changing the numerical API.
    """

    normalized = name.lower()
    if normalized not in {"numpy", "torch"}:
        raise ValueError(f"unsupported backend: {name!r}")
    return Backend(name=normalized, device=device)


def infer_backend(array: Any) -> Backend:
    """Return the backend that matches an existing array or tensor."""

    if type(array).__module__.split(".")[0] == "torch":
        return get_backend("torch")
    return get_backend("numpy")
