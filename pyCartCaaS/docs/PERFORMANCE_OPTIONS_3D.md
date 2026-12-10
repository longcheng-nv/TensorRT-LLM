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

## Cartesian rotor execution options

The Cartesian benchmark distributes the three-dimensional volume and assigns whole blades to wall-solve owners. The options below apply to the 3-D CUDA path. The measured full-domain case used the public 11+9 blade geometry, a 1128 × 1128 × 1013 mesh, viscous WALE flow, Euler-based nonlinear PML and three SSPRK stages per accepted step.

| Option | Where it applies |
|---|---|
| `PCC_CARTESIAN_DIRECT_RHS=1` | Trimmed Cartesian tiles can write owned RHS values directly into the destination. With fused energy kernels this path requires the CuTe DSL backend. |
| `PCC_RK_FLOW_EPILOGUE=1` | The final direction of an eligible trimmed FP64 tile performs the conservative SSPRK update using private stage registers. This requires compiled, fused CuTe energy kernels. |
| `PCC_CARTESIAN_OWNED_PML=1` | Eligible tiles update their own intersection with the compact Euler PML boxes. The rollback state remains available for rejected steps. |
| `PCC_CARTESIAN_OWNED_DC_INPLACE=1` | The owned pressure filter may update an exclusively held RK result in place. Shared or borrowed state follows the ordinary filter path. |
| `PCC_WALL_PROBE_SPALDING=1` with `PCC_WALL_FUSE_POINTS=1` | FP64 probe interpolation, the Spalding iteration and the shear update share a kernel for supported wall rows. `PCC_WALL_PROBE_SPALDING_CHECK=shared` combines exception checks. Near-zero speeds and unsupported layouts use the original model. |
| `PCC_WALL_SLIP_CHECK=csr` | An ordered CSR interpolation checks post-correction normal slip and finiteness. Marginal slip, nonfinite values and custom interpolation retain the original check. |
| `PCC_RK_RELEASE_REJECTED=1` | Persistent low-memory Torch RK can release private rejected outputs before exact-division replay after pending CUDA work completes. A forced retry matched all 191,520 conservative and PML words in a filtered viscous test. The test checked register lifetime and rollback. |

The wall options have different local and distributed costs. For 20 blades and three physical RK inputs, shared Spalding fusion reduced the sum of local projection medians from 169.51 to 150.37 ms on one H100 PCIe. In a full eight-GPU forward/reverse comparison, rank-local projection fell from 25.29 to 23.60 ms per step while the complete step rose from 674.67 to 679.59 ms. The maximum conservative-field difference was 3.31 × 10⁻¹³, the maximum torque difference was 2.03 × 10⁻¹⁵ and every PML word matched. A separate slip-check replay on H100 NVL matched 27,302,135 FP64 words across all 60 blade/stage combinations, including corrected fields, loads and diagnostics.

### Precompile the three measured direction variants

`PCC_CUTE_DIRECTION_PREWARM` names a JSON plan shared by all ranks. The solver uses a real launch to obtain pointer alignment, tensor dtypes and scalar argument types, then compiles the requested second divide mode without running it. On the later native call it checks the full static key and flat argument ABI before reusing the executable. The flow, fast-division decision and exact replay use their ordinary inputs. Unset the variable for the on-demand control. Different tile settings can produce a different key and naturally compile on demand.

The supplied plan contains the measured X and Y native-division variants and the Z fast-division variant. It uses direct launch level 2 and 19 aligned tensor operands. The companion Bash settings and leaf partition reproduce the measured kernel selectors. Use one process per GPU on eight hosts for the original placement. These paths are relative to the repository's `pyCartCaaS/` directory. [Three-signature plan](../examples/three_dimensional/configs/cror_11x9/direction_prewarm_gh200_2x2x2.json) · [Measured environment](../examples/three_dimensional/configs/cror_11x9/direction_prewarm_gh200_2x2x2_env.sh) · [2 × 2 × 2 leaf partition](../examples/three_dimensional/configs/cror_11x9/direction_prewarm_leaves_2x2x2.json)

```bash
rotor_cfg=examples/three_dimensional/configs/cror_11x9
source "$rotor_cfg/direction_prewarm_gh200_2x2x2_env.sh"
export PCC_CUTE_DIRECTION_PREWARM="$PWD/$rotor_cfg/direction_prewarm_gh200_2x2x2.json"
```

For the measured comparison, set `ROTOR_INPUTS` to the prepared R/256 rotor input manifest and `CHECKPOINT_96` to a compatible full-domain checkpoint at accepted step 96. Use the following arguments with the distributed rotor driver on each rank. Starting at a different physical step can change which variants appear during measurement.

```bash
driver=examples/three_dimensional/benchmark_rotor_cartesian_step.py
case_args=(--inputs "${ROTOR_INPUTS:?set the prepared rotor manifest}"
  --case full --grid 2 2 2 --node-block 1 1 1
  --operator-rhs-halo --overlap-brick-rhs --trim-rhs-tiles --reuse-cfl-halo
  --compress-inter-node predictive-bitcomp --owned-pressure-dc --pressure-gated-dc
  --local-wall-owners --sparse-wall-exchange --wall-preconditioner-travel .5
  --persistent-normal-pcg cooperative --normal-initial-guess stage
  --prefetch-wall --certify-wall-support --profile-placement --hash-state
  --restart "${CHECKPOINT_96:?set the full rotor checkpoint directory}"
  --warmup 8 --steps 20)
# Run under the site's existing eight-rank distributed launcher.
python "$driver" "${case_args[@]}" --output prewarmed.json
```

Eight GH200 480GB GPUs ran the native and prepared variants in both orders. Each pair used the same GPUs and rank mapping. Seven physical GPUs were common to both pairs. Every rank prepared and later consumed all three variants. Each native control made 23 direction compilations during measurement across the eight ranks. Each prepared control made zero. In the first prepared run, step 97 spent 3.77–4.07 s per rank compiling the variants.

| Physical interval | On demand | Prewarmed |
|---|---:|---:|
| Step 112 | 2,767.28 ms | 418.32 ms |
| Step 122, including its required exact-division replay | 3,304.22 ms | 1,347.52 ms |
| Steps 105–124, mean per accepted step | 715.60 ms | 492.41 ms |
| Other 18 measured steps, mean per accepted step | 457.80 ms | 449.02 ms |
| Steps 97–124, wall clock including warmup | 133.65 s | 131.19 s |

The 31.19% reduction in the 20-step average includes two late compilations on the critical path. The full cold-start comparison includes the cost of moving that work into warmup. The conservative and PML hashes matched on every rank. Step sizes, forces, torques, slip, residuals and PCG iteration counts also matched.

For a different mesh, code revision or kernel schedule, record the specializations from an on-demand run. The diagnostic wrapper runs the same Python driver on each rank and writes one JSONL file per rank to a new shared profile directory. Select the physical steps containing late compilations to build a plan. The `build` command only needs Python. [Profile recorder and plan generator](../examples/three_dimensional/build_direction_prewarm_plan.py)

```bash
tool=examples/three_dimensional/build_direction_prewarm_plan.py
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
unset PCC_CUTE_DIRECTION_PREWARM
# Run this record command under the same launcher and case settings as the control.
python "$tool" record --output-dir direction-profile -- \
  "$driver" "${case_args[@]}" --output on-demand.json
# After all ranks finish, run once.
python "$tool" build direction-profile direction-plan.json --steps 112 122
export PCC_CUTE_DIRECTION_PREWARM="$PWD/direction-plan.json"
```

### Three-stage halo reservation on the 144-partition grid

The experimental 6 × 6 × 4 placement fixes the volume and wall owners of the 1128 × 1128 × 1013 full rotor. Pass its JSON through the runner's `--placement-json` option. The alternative route keeps all five FP64 conservative words exact on each protected interface in the two swept rotor annuli. Outside the annuli it may reuse an earlier word when its absolute difference is at most 10⁻¹⁶ in nondimensional units. The rank selection requests whole-brick RHS on physical ranks 132, 133 and 142. It is specific to this placement. [144-partition placement](../examples/three_dimensional/configs/cror_11x9/hopper_144_candidate_placement.json) · [Swept rotor annuli](../examples/three_dimensional/configs/cror_11x9/rotor_exact_annuli.json)

```bash
rotor_cfg=examples/three_dimensional/configs/cror_11x9
export PCC_CARTESIAN_WHOLE_BRICKS=132,133,142
export PCC_RHS_PIPELINE_FACES=local-relay-edges PCC_RHS_BLOCK_PACK=1
export PCC_RHS_TRANSPORT=guarded-routed PCC_RHS_GUARD_ATOL=1e-16
export PCC_RHS_EXACT_REGION="$PWD/$rotor_cfg/rotor_exact_annuli.json"
export PCC_RHS_PREFIX_RESERVATION=lag3
export PCC_DC_FACE_SUMMARY=band PCC_DC_FACE_PREFETCH=pad1
```

Set these variables on every rank and use `--compress-inter-node predictive-bitcomp --operator-rhs-halo --overlap-brick-rhs --trim-rhs-tiles --owned-pressure-dc --pressure-gated-dc`. Predictive Bitcomp requires CuPy and nvCOMP 5 with `libnvcomp.so.5` built for the same CUDA major version as PyTorch. The local-relay route requires a multi-host Cartesian layout. Keep `PCC_RHS_REFERENCE_FACES` and `PCC_RHS_PREFIX_PACK` unset to select per-peer staging. Lag-three reservation sizes the first payload from the same connection three exchanges earlier. Excess bytes travel in a second transfer.

Replaying the step-104, 143 and 360 snapshots gave modeled times of 46.97, 46.68 and 48.51 ms per step. The model excludes pack/decode work, host submission, collective decisions, local transfers and contention. An accepted 144-GPU coupled timestep and a continuous acoustic comparison against native FP64 remain unverified for this specific combination.
