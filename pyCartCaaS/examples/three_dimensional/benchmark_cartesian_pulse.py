r"""Time Cartesian FP64 Navier–Stokes steps for a compact pressure pulse with WALE and PML.

Run from the pyCartCaaS project directory. CPU smoke run and checkpoint:

    OMP_NUM_THREADS=1 python examples/three_dimensional/benchmark_cartesian_pulse.py \
        --device cpu --warmup 0 --steps 2 --checkpoint /tmp/pulse-2

Resume the same physical grid on two CPU ranks split along X:

    OMP_NUM_THREADS=1 torchrun --standalone --nproc-per-node=2 \
        examples/three_dimensional/benchmark_cartesian_pulse.py --device cpu \
        --grid 2 1 1 --warmup 0 --steps 2 --restart /tmp/pulse-2

GPU example (one CUDA device per local rank; --cute enables the optional CuTe kernels):

    torchrun --standalone --nproc-per-node=2 examples/three_dimensional/benchmark_cartesian_pulse.py \
        --device cuda --grid 2 1 1 --shape 64 64 64 --cute --warmup 8 --steps 20

All ranks must see the same checkpoint directory. The physical shape must match on
restart. Portable checkpoint I/O needs six Z planes per rank. Warmup advances physical time. Timing covers the fluid steps, including
CFL and stage validation. This analytic case has no moving geometry or wall solve.
"""
import argparse
import json
import math
import os
from pathlib import Path
from statistics import mean, median
import sys
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--shape", type=int, nargs=3, default=(32, 32, 32), metavar=("NX", "NY", "NZ"))
    parser.add_argument("--grid", type=int, nargs=3, metavar=("PX", "PY", "PZ"),
                        help="Cartesian process grid (default: all ranks along Z)")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--steps", type=int, default=5, help="measured steps after warmup")
    parser.add_argument("--cute", action="store_true", help="compile the fused CuTe DSL fluid kernels on CUDA")
    parser.add_argument("--checkpoint", type=Path, help="write the final state into this directory")
    parser.add_argument("--restart", type=Path, help="read a checkpoint directory or its manifest.json")
    args = parser.parse_args()
    world = int(os.environ.get("WORLD_SIZE", "1"))
    args.grid = tuple(args.grid or (1, 1, world))
    if min(args.grid) < 1 or math.prod(args.grid) != world:
        parser.error("--grid must contain positive factors whose product equals WORLD_SIZE")
    if min(args.shape) < 16 or any(n // p < 6 for n, p in zip(args.shape, args.grid)):
        parser.error("--shape requires at least 16 cells per axis and six per split block")
    if (args.restart or args.checkpoint) and args.shape[2] // world < 6:
        parser.error("the portable checkpoint format requires at least six Z planes per rank")
    if args.steps < 1 or args.warmup < 0:
        parser.error("--steps must be positive and --warmup must be nonnegative")
    if args.cute and args.device != "cuda":
        parser.error("--cute requires --device cuda")
    return args


def run(args, device):
    import torch
    import torch.distributed as dist
    from pycartcaas.core3d.config import CaseConfig3D
    from pycartcaas.core3d.distributed import DistributedSolver3D
    from pycartcaas.core3d.distributed_io import load_checkpoint, save_checkpoint

    nx, ny, nz = args.shape
    config = CaseConfig3D(
        nx=nx, ny=ny, nz=nz, length_x=2., length_y=2., length_z=2.,
        backend="torch", device=str(device), ns_flag=1, viscous_scheme="energy_stable",
        reynolds=1000., les_model="wale", boundary_condition="nonlinear_pml", pml_cells=4,
        low_memory_rk=True, streamed_energy_rhs=True, persistent_rk_buffers=True,
        compact_pml_aux=True, compile_rhs=args.cute, fused_energy_kernels=args.cute,
        energy_kernel_backend="cute_dsl" if args.cute else "triton",
    )
    solver = DistributedSolver3D.initialize(config, process_grid=args.grid)
    try:
        solver.boundary_signature = {"example": "cartesian-pressure-pulse-v1"}
        if args.restart:
            load_checkpoint(solver, args.restart)
        else:
            state = solver.state
            x, y, z = (torch.as_tensor(axis, dtype=state.q.dtype, device=device)
                       for axis in (state.x, state.y, state.z))
            radius_squared = x.square() + y[:, None].square() + z[:, None, None].square()
            pulse = torch.clamp(1. - radius_squared / 0.25, min=0.).pow(4)
            state.q[4].add_(pulse, alpha=1.e-3 / (config.gamma - 1.))
            solver.initial_integrals = solver._integrals()

        initial_step = solver.state.iteration
        for _ in range(args.warmup):
            solver.step(diagnostics=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        if dist.is_initialized():
            dist.barrier()
        times = []
        for _ in range(args.steps):
            start = perf_counter()
            solver.step(diagnostics=False)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            times.append(1000. * (perf_counter() - start))

        # Ranks complete each accepted step collectively. Reduce after the timed window.
        samples = torch.tensor(times, dtype=torch.float64, device=device)
        if dist.is_initialized():
            dist.all_reduce(samples, op=dist.ReduceOp.MAX)
        if args.checkpoint:
            save_checkpoint(solver, args.checkpoint)
        if solver.rank == 0:
            times = samples.tolist()
            report = dict(case="cartesian_pressure_pulse", shape_xyz=args.shape,
                          process_grid_xyz=args.grid, world_size=solver.world_size,
                          device=device.type, hardware_rank0=torch.cuda.get_device_name(device)
                          if device.type == "cuda" else "CPU", torch_version=str(torch.__version__),
                          cute=args.cute, warmup=args.warmup, steps=args.steps,
                          initial_iteration=initial_step, final_iteration=solver.state.iteration,
                          physical_time=solver.state.time, last_dt=solver.last_dt,
                          step_ms_max_over_ranks=times, mean_ms=mean(times), median_ms=median(times))
            print(json.dumps(report, indent=2, allow_nan=False))
    finally:
        solver.close()


def main():
    args = arguments()
    import torch
    import torch.distributed as dist

    device = torch.device(args.device)
    if args.device == "cuda":
        device = torch.device("cuda", int(os.environ.get("LOCAL_RANK", "0")))
        torch.cuda.set_device(device)
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")
    try:
        run(args, device)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
