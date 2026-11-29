"""Halo exchange abstractions.

``fill_periodic_halo`` is single-process and CPU-friendly;
``exchange_axis_halo_mpi`` performs the same ghost-cell exchange across MPI
ranks with mpi4py, so distributed runs need no change in the solver kernels.
"""

from __future__ import annotations

from typing import Any


def fill_periodic_halo(field: Any, na: int, *, axes: tuple[int, ...] = (-1,)) -> Any:
    """Fill ghost cells by periodic wrapping in-place and return ``field``."""

    if na <= 0:
        raise ValueError("na must be positive")

    ndim = field.ndim
    for axis in axes:
        ax = axis % ndim
        n = field.shape[ax]
        if n <= 2 * na:
            raise ValueError("field is too small for the requested halo width")

        left_ghost = [slice(None)] * ndim
        right_interior = [slice(None)] * ndim
        left_ghost[ax] = slice(0, na)
        right_interior[ax] = slice(n - 2 * na, n - na)
        field[tuple(left_ghost)] = field[tuple(right_interior)]

        right_ghost = [slice(None)] * ndim
        left_interior = [slice(None)] * ndim
        right_ghost[ax] = slice(n - na, n)
        left_interior[ax] = slice(na, 2 * na)
        field[tuple(right_ghost)] = field[tuple(left_interior)]

    return field


def exchange_axis_halo_mpi(
    field: Any,
    na: int,
    comm: Any,
    *,
    axis: int = -1,
    left_rank: int | None = None,
    right_rank: int | None = None,
) -> Any:
    """Exchange one axis of ghost cells with ``mpi4py``.

    The exchange uses explicit contiguous send/receive buffers instead of MPI
    indexed datatypes. That is easier to validate and keeps the GPU path open
    through explicit host/device staging.
    """

    if comm is None:
        raise ValueError("comm is required for MPI halo exchange")
    if na <= 0:
        raise ValueError("na must be positive")

    ndim = field.ndim
    ax = axis % ndim
    n = field.shape[ax]
    if n <= 2 * na:
        raise ValueError("field is too small for the requested halo width")

    try:
        from mpi4py import MPI
    except ImportError as exc:
        raise RuntimeError("mpi4py is required for exchange_axis_halo_mpi") from exc

    rank = comm.Get_rank()
    size = comm.Get_size()
    left = (rank - 1) % size if left_rank is None else left_rank
    right = (rank + 1) % size if right_rank is None else right_rank

    left_send_slice = [slice(None)] * ndim
    right_send_slice = [slice(None)] * ndim
    left_recv_slice = [slice(None)] * ndim
    right_recv_slice = [slice(None)] * ndim
    left_send_slice[ax] = slice(na, 2 * na)
    right_send_slice[ax] = slice(n - 2 * na, n - na)
    left_recv_slice[ax] = slice(0, na)
    right_recv_slice[ax] = slice(n - na, n)

    left_send = field[tuple(left_send_slice)].copy()
    right_send = field[tuple(right_send_slice)].copy()
    left_recv = left_send.copy()
    right_recv = right_send.copy()

    comm.Sendrecv(right_send, dest=right, sendtag=101, recvbuf=left_recv, source=left, recvtag=101)
    comm.Sendrecv(left_send, dest=left, sendtag=102, recvbuf=right_recv, source=right, recvtag=102)

    if left != MPI.PROC_NULL:
        field[tuple(left_recv_slice)] = left_recv
    if right != MPI.PROC_NULL:
        field[tuple(right_recv_slice)] = right_recv
    return field


def mpi_halo_exchange_plan() -> dict[str, str]:
    """Document the intended mpi4py halo-exchange plan."""

    return {
        "x_faces": "use contiguous face buffers first",
        "periodic_y": "match periodic-y wrapping before adding free-space/PML boundary cases",
        "gpu_later": "keep send/recv buffers backend-neutral; CUDA-aware MPI can be optional later",
    }
