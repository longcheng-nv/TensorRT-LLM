"""Output-format plan of the MVP reference path."""

from __future__ import annotations


def output_format_plan() -> dict[str, str]:
    """Capture the staged output migration choice."""

    return {
        "baseline": "single-process raw files for exact shape/layout checks",
        "parallel_cpu": "mpi4py or collective HDF5 after halo behavior is validated",
        "gpu_ready": "write from host staging buffers unless CUDA-aware I/O is explicitly added",
    }
