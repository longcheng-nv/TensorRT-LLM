# Memory schedules and performance options of the distributed 3-D solver

The distributed 3-D path (`pycartcaas.core3d.distributed_harness`) has a set of opt-in execution
options. None of them changes the grid, the PML, the equations or the FP64 arithmetic; they change
how and where the work is done. All are OFF by default. Execution options can be switched on or off
when restarting from an existing checkpoint (the restart check exempts execution-only keys, and
`load_checkpoint` re-slices the state for a different `z_slab_planes`).

## Memory schedules (`config` keys)

| Key | Requires | Effect |
|---|---|---|
| `low_memory_rk` | - | low-memory SSPRK3 registers |
| `streamed_energy_rhs` | energy-stable N-S | the shared field preparation exports 18 instead of 36 fields; one direction's Euler/viscous flux pair is live at a time |
| `persistent_rk_buffers` | `low_memory_rk` | one fresh stage register per step and one persistent conservative-RHS buffer; the PML auxiliary RHS is consumed inside its fused stage update |
| `compact_pml_aux` | `streamed_energy_rhs`, `persistent_rk_buffers` | each PML auxiliary field is stored only on its own layer boxes (it is identically zero elsewhere); checkpoints keep the dense layout, so dense and compact runs restart from each other |
| `fused_energy_kernels` | `streamed_energy_rhs`, `compile_rhs` | one kernel per direction evaluates the Euler flux derivative, the viscous term, the hyper-viscous correction, the PML coupling and the stage/memory write without flux or directional temporaries |

With all five, the per-rank memory of the rotor12 case (860 x 860 x 939 cells on 8 ranks) is
estimated by the planner at about 54 GB.

## Numerical status of the execution options below

- **Bit-identical to the default path** (same conservative state, history and probes): every IB
  execution option, `z_slab_planes`, the halo transports, the root-projection options of
  `PCC_IB_ROOT_FAST`, the libm helper, the split CuTe field preparation and the CuTe energy-kernel
  schedules. With `ib_gpu_projection` the diagnostic force/torque reductions run on the GPU and
  differ from the host sums at round-off; with uneven `z_slab_planes` global sums (mass, energy)
  differ in the last bits because the partial sums are grouped differently.
- **Round-off level differences** (FMA contraction in the CuTe DSL kernels): the three CuTe
  backends `energy_kernel_backend`, `dc_filter_backend`, `filter_backend` = `cute_dsl`. Unit-level
  differences are <= 2.3e-15; on the rotor12 case the IB force differs by about 1e-13 relative.

## Case-file keys

Inside `config`:

| Key | Values | Effect |
|---|---|---|
| `energy_kernel_backend` | `triton` (default), `cute_dsl` | fused energy-direction kernels in CuTe DSL (`core3d/energy_cute.py`, `core3d/prepare_cute.py`); requires `fused_energy_kernels` |
| `dc_filter_backend` | `torch` (default), `cute_dsl` | sensor-gated in-place adaptive discontinuity-capturing filter (`core3d/dc_filter_cute.py`) |
| `filter_backend` | `torch` (default), `cute_dsl` | one fused sixth-difference background-filter kernel from a 3-plane face exchange (`core3d/filter_cute.py`) |

Top level of the case file:

| Key | Values | Effect |
|---|---|---|
| `ib_geometry_prefetch` | bool | builds the next IB pose (delta operators, root preparation) in a background thread |
| `ib_geometry_prefetch_workers` | 1 (default), 2 | prefetch threads |
| `ib_root` | rank index (default 0), `"auto"` | rank of the IB root solve; `auto` takes the rank owning most of the body's (swept) z band |
| `ib_root_gpu_coalesced_blocks` | bool | coalesced block-Jacobi storage of the root GPU solve (needs `ib_linear_solver = root_gpu`, N-S and `ib_root_gpu_graph_batch_size = 8`) |
| `ib_gpu_projection` | bool | device-resident IB projection: no host round trip of the support cells, root prebuild on a side stream overlapped with the fluid kernels, light poses on ranks without support cells, Gram matrix / Morton order / principal blocks built on the GPU |
| `ib_dc_overlap` | bool | the root rank filters interior planes, projects the IB, then finishes the face planes (needs `dc_filter_backend = cute_dsl`) |
| `z_slab_planes` | list, one plane count per rank, summing to `nz` | uneven z decomposition, e.g. a thin IB-root slab; the root slab must contain the body's delta-support band |

## Environment variables

| Variable | Values | Effect |
|---|---|---|
| `PCC_CUTE_PREPARE` | `fused` (default), `split` | two-kernel CuTe field preparation (pointwise kernel + stencil kernel); only with `energy_kernel_backend = cute_dsl` |
| `PCC_HALO_MODE` | `packed2` (default), `packed1`, `component` | halo transport; `packed1` (one NCCL group per exchange) is the fastest on NVLink nodes, `component` is kept for reference |
| `PCC_IB_ROOT_FAST` | comma list, empty = default | root-projection launch work: `block=cols16_r256_pipe` (block-Jacobi kernel with 16 loads in flight), `iters=1` (one captured PCG iteration launched per batch), `predict` (enqueue the expected batches before the first convergence read; extra iterations are exact no-ops), `precapture` (graph capture in the root prebuild), `async` (one host read per solve), `morton` (fused Morton-code kernel), `devpose` (root pose assembled on the GPU; falls back to the CPU build for periodic axes, a root that does not own every support cell, int32 overflow or an oversized support box) |
| `PCC_LIBM_HELPER` | path of `libpcc_libm.so` | element-wise glibc `pow`/`asin`/`cos` for the CPU pose builder without per-element Python calls; build it with `native/pcc_libm/build.sh` |
| `PCC_CUTE_ENERGY_SCHEDULE` | e.g. `edge=BS,BSK,BSH;interior=BS,BSK,BS` | overrides the per-direction schedule of the CuTe energy kernels (all schedules are bit-identical) |

## Fast configuration of the rotor12 case

`examples/three_dimensional/configs/rotor12_re5000_h16/rotor12_ns_re5000_h16_t50_thesis_stretched_pml40_lowmem_ckpt2_fast_8gpu.json`
enables all case keys above, together with these environment variables:

```bash
bash native/pcc_libm/build.sh
export PCC_CUTE_PREPARE=split PCC_HALO_MODE=packed1 \
       PCC_IB_ROOT_FAST=block=cols16_r256_pipe,iters=1,predict,precapture,async,morton,devpose \
       PCC_LIBM_HELPER=$PWD/native/pcc_libm/libpcc_libm.so
```

On 8x B200 a step of this configuration takes about 0.17 s, against about 1.4 s for the default
configuration (benchmark mode with the IB, restarted from a late checkpoint of the case). The
`z_slab_planes` split is specific to 8 ranks and to this mesh: rank 3 owns z planes 400-431, which
contain the rotor's support band (planes 407-428); re-tune it for other GPU counts or meshes. The
CuTe DSL options need `nvidia-cutlass-dsl` and a CUDA GPU.
