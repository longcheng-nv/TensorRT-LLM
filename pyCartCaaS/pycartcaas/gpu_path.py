"""GPU guardrails: the intended order for moving the reference CPU kernels to NVIDIA GPUs."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class KernelPort:
    name: str
    current_cpu_reference: str
    preferred_gpu_path: str
    defer_reason: str = ""


GPU_PORT_ORDER = (
    KernelPort(
        name="DRP7 derivatives",
        current_cpu_reference="pycartcaas.stencil.drp7",
        preferred_gpu_path="PyTorch tensor slices for parity; Triton or CuTe DSL for fused NVIDIA kernels",
    ),
    KernelPort(
        name="LDDRK recurrence",
        current_cpu_reference="pycartcaas.lddrk.lddrk_step",
        preferred_gpu_path="torch CUDA state with Triton/CuTe DSL stage-fusion kernels",
    ),
    KernelPort(
        name="PML damping and auxiliary updates",
        current_cpu_reference="pycartcaas.pml",
        preferred_gpu_path="fused Triton or CuTe DSL kernels after CPU parity",
    ),
    KernelPort(
        name="CuTe DSL backend",
        current_cpu_reference="pycartcaas.operators.OperatorRegistry placeholder",
        preferred_gpu_path="NVIDIA-first Python-native custom kernels for Blackwell-oriented tiling and pipelines",
        defer_reason="keep optional until nvidia-cutlass-dsl is available in the runtime environment",
    ),
    KernelPort(
        name="MPI halo exchange",
        current_cpu_reference="pycartcaas.halo.exchange_axis_halo_mpi",
        preferred_gpu_path="host-staged buffers first; CUDA-aware MPI only after profiling",
        defer_reason="communication semantics must be validated before device-direct exchange",
    ),
    KernelPort(
        name="IBM forcing and distributed linear solve",
        current_cpu_reference="pycartcaas.core2d.ib influence-matrix forcing path",
        preferred_gpu_path="SciPy/PETSc CPU parity first, then evaluate torch/CuPy sparse or custom kernels",
        defer_reason="irregular scatter and custom Cholesky/PCG dominate correctness risk",
    ),
)


def gpu_port_order() -> tuple[KernelPort, ...]:
    """Return the intended order for moving CPU kernels to NVIDIA GPUs."""

    return GPU_PORT_ORDER
