"""Exercise the reduced-output Cartesian RHS through all physical and PML RK stages."""

import pytest
import torch

from pycartcaas.core3d.config import CaseConfig3D
from pycartcaas.core3d.distributed import DistributedSolver3D


@pytest.mark.parametrize(
    "compiled",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="CuTe energy kernel"
            ),
        ),
    ],
)
def test_trimmed_tile_outputs_match_all_rk_stages(compiled, monkeypatch):
    monkeypatch.setenv("PCC_CARTESIAN_DIRECT_RHS", "0")
    cfg = CaseConfig3D.with_mesh(
        dict(
            kind="thesis_quartic",
            h=0.125,
            q0=1.04,
            **{j: dict(block=[-0.75, 0.75], physical=[-1.5, 1.5]) for j in "xyz"},
        ),
        10,
        backend="torch",
        device="cuda" if compiled else "cpu",
        compile_rhs=compiled,
        fused_energy_kernels=compiled,
        energy_kernel_backend="cute_dsl" if compiled else "triton",
        ns_flag=1,
        viscous_scheme="energy_stable",
        les_model="wale",
        les_dt_interval=1,
        reynolds=10000,
        reference_velocity=0.2,
        freestream_velocity=(0.0, 0.0, 0.2),
        persistent_rk_buffers=True,
        streamed_energy_rhs=True,
        low_memory_rk=True,
        compact_pml_aux=True,
    )
    dense, trimmed = [
        DistributedSolver3D.initialize(
            cfg, process_grid=(1, 1, 1), rhs_tile_depth=11, trim_rhs_tiles=trim
        )
        for trim in (False, True)
    ]
    _three_register_reference(dense)
    assert trimmed._rhs_storage.nbytes < dense._rhs_storage.nbytes
    assert (
        0
        < sum(tile[1].data.nbytes for tile in trimmed._rhs_tiles)
        < sum(tile[1].data.nbytes for tile in dense._rhs_tiles)
    )
    # The separate z slabs must write through all five conservative fields
    # with their original field pitch. Odd tile offsets exercise alignment.
    monkeypatch.setenv("PCC_CARTESIAN_DIRECT_RHS", "1")
    direct = DistributedSolver3D.initialize(
        cfg, process_grid=(1, 1, 1), rhs_tile_depth=11, trim_rhs_tiles=True
    )
    assert (
        direct.halo_workspace_metadata["rhs_direct_output_cells"]
        == cfg.nx * cfg.ny * cfg.nz
    )
    assert direct._rhs_storage.numel() == 0
    solvers = (dense, trimmed, direct)
    generator = torch.Generator(device=cfg.device).manual_seed(18769)
    state = dense.state
    initial = state.q + 0.01 * torch.randn(
        state.q.shape, generator=generator, device=cfg.device, dtype=state.q.dtype
    )
    # Deliberately sharp shear layers straddle both a z tile cut and a PML entrance.
    z = torch.arange(cfg.nz, dtype=initial.dtype, device=initial.device)[:, None, None]
    initial[1].add_(0.16 * torch.tanh(4 * (z - 10.5)))
    initial[2].add_(0.13 * torch.tanh(3 * (z - (cfg.nz - cfg.absorbing_cells - 0.5))))
    initial_aux = 0.001 * torch.randn(
        state.pml_aux.data.shape,
        generator=generator,
        device=cfg.device,
        dtype=state.q.dtype,
    )
    for solver in solvers:
        solver.state.q.copy_(initial)
        solver.state.pml_aux.data.copy_(initial_aux)
    assert dense.estimate_dt() == trimmed.estimate_dt() == direct.estimate_dt()
    dt = initial.new_tensor(dense.estimate_dt())
    bases = [solver.state.pml_aux.clone() for solver in solvers]
    aux = [solver.state.pml_aux for solver in solvers]
    for k in (1, 2, 3):
        fields = []
        for i, solver in enumerate(solvers):
            target = aux[i].empty_like() if k == 1 else aux[i]
            rhs = torch.empty_like(initial)
            solver._rhs_stage(solver.state.q, aux[i], rhs, (k, bases[i], target, dt))
            aux[i] = target
            fields.append(rhs)
            solver.state.q.add_(dt * rhs / 3)
        for i in (1, 2):
            assert torch.equal(fields[0].view(torch.int64), fields[i].view(torch.int64))
            assert torch.equal(
                aux[0].data.view(torch.int64), aux[i].data.view(torch.int64)
            )
    for solver in solvers:
        solver.state.q.copy_(initial)
        solver.state.pml_aux.data.copy_(initial_aux)
        solver.step(diagnostics=False)
    for solver in solvers[1:]:
        assert dense.last_dt == solver.last_dt
        assert torch.equal(
            dense.state.q.view(torch.int64), solver.state.q.view(torch.int64)
        )
        assert torch.equal(
            dense.state.pml_aux.data.view(torch.int64),
            solver.state.pml_aux.data.view(torch.int64),
        )


def _two_rank_worker(rank, path):
    import os
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method="file://" + path, rank=rank, world_size=2
    )
    try:
        cfg = CaseConfig3D(
            nx=28,
            ny=30,
            nz=47,
            pml_cells=6,
            periodic_axes=("y",),
            backend="torch",
            device="cpu",
            ns_flag=1,
            viscous_scheme="energy_stable",
            les_model="wale",
            reference_velocity=0.2,
            freestream_velocity=(0.0, 0.0, 0.2),
            compact_pml_aux=True,
            streamed_energy_rhs=True,
            low_memory_rk=True,
            persistent_rk_buffers=True,
        )
        options = dict(
            process_grid=(1, 1, 2),
            rhs_tile_depth=8,
            operator_rhs_halo=True,
            process_cuts_xyz=((0, 28), (0, 30), (0, 19, 47)),
        )
        os.environ["PCC_CARTESIAN_DIRECT_RHS"] = "0"
        setups = [
            DistributedSolver3D.initialize(
                cfg, **options, trim_rhs_tiles=v,
            )
            for v in (False, True)
        ]
        os.environ["PCC_CARTESIAN_DIRECT_RHS"] = "1"
        direct = DistributedSolver3D.initialize(cfg, **options, trim_rhs_tiles=True)
        assert direct._rhs_storage.numel() == 0
        setups.append(direct)
        dense = setups[0]
        rng = torch.Generator().manual_seed(9314 + rank)
        for field in (dense.state.q, dense.state.pml_aux.data):
            field.add_(
                0.02 * torch.randn(field.shape, generator=rng, dtype=field.dtype)
            )
        for solver in setups[1:]:
            solver.state.q.copy_(dense.state.q)
            solver.state.pml_aux.copy_(dense.state.pml_aux)
        for solver in setups:
            solver.step(diagnostics=False)
        for solver in setups[1:]:
            assert dense.last_dt == solver.last_dt
            assert torch.equal(
                dense.state.q.view(torch.int64), solver.state.q.view(torch.int64)
            )
            assert torch.equal(
                dense.state.pml_aux.data.view(torch.int64),
                solver.state.pml_aux.data.view(torch.int64),
            )
    finally:
        dist.destroy_process_group()


def test_two_rank_irregular_z_cuts_with_support_halo(tmp_path):
    import torch.multiprocessing as mp

    mp.start_processes(
        _two_rank_worker,
        args=(str(tmp_path / "trim-gloo"),),
        nprocs=2,
        start_method="fork",
    )


def _three_register_reference(solver):
    """Recreate the former stage-one-only target for each tile."""
    solver._rhs_tiles = [
        (*tile[:3], tile[2].empty_like().zero_(), *tile[4:])
        for tile in solver._rhs_tiles
    ]


def _poison_discarded_rollback(solver):
    """Prove unexported auxiliary halo cells cannot enter any retained update."""
    replaced = []
    discarded = 0
    for evaluate, aux, base, target, pairs, *geometry in solver._rhs_tiles:
        assert base is target and aux is not base
        mask = torch.ones_like(base.data, dtype=torch.bool)
        for _, _, box, local in pairs:
            mask[box.offset : box.offset + box.numel].view(box.shape)[local] = False
        discarded += int(mask.sum())

        def poisoned(q, a, *, out, stage, mask=mask, evaluate=evaluate):
            if stage[0] > 1:
                stage[1].data.masked_fill_(mask, float("nan"))
            return evaluate(q, a, out=out, stage=stage)

        replaced.append((poisoned, aux, base, target, pairs, *geometry))
    assert discarded > 0
    solver._rhs_tiles = replaced


def _aux_register_worker(rank, path):
    import torch.distributed as dist

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method="file://" + path, rank=rank, world_size=2
    )
    try:
        cfg = CaseConfig3D(
            nx=33,
            ny=31,
            nz=37,
            pml_cells=8,
            backend="torch",
            device="cpu",
            ns_flag=1,
            viscous_scheme="energy_stable",
            les_model="wale",
            reynolds=10000,
            reference_velocity=0.2,
            persistent_rk_buffers=True,
            streamed_energy_rhs=True,
            low_memory_rk=True,
            compact_pml_aux=True,
            dc_filter_enabled=True,
        )
        for trim in (False, True):
            # An x rank interface and z tile interfaces intersect nonzero PML boxes.
            args = dict(process_grid=(2, 1, 1), rhs_tile_depth=8, trim_rhs_tiles=trim)
            original = DistributedSolver3D.initialize(cfg, **args)
            shared = DistributedSolver3D.initialize(cfg, **args)
            allocated = shared.halo_workspace_metadata["rhs_tile_pml_scratch_bytes"]
            assert allocated == 2 * sum(t[1].data.nbytes for t in shared._rhs_tiles)
            _three_register_reference(original)
            _poison_discarded_rollback(shared)
            generator = torch.Generator().manual_seed(473 + rank)
            for field in (original.state.q, original.state.pml_aux.data):
                field.add_(
                    0.001
                    * torch.randn(field.shape, dtype=field.dtype, generator=generator)
                )
            original._farfield(original.state.q)
            original._farfield_aux(original.state.pml_aux)
            shared.state.q.copy_(original.state.q)
            shared.state.pml_aux.copy_(original.state.pml_aux)
            for step in range(3):
                if step == 1:
                    # Reject after stage 3, leaving both local scratch registers dirty.
                    validate = shared._validate_coupled

                    def reject(q, a):
                        validate(q, a)
                        raise FloatingPointError("test-induced rejection")

                    shared._validate_coupled = reject
                    with pytest.raises(
                        FloatingPointError, match="test-induced rejection"
                    ):
                        shared.step(diagnostics=False)
                    del shared._validate_coupled
                    assert shared.state.time == original.state.time
                    assert shared.state.iteration == original.state.iteration
                    torch.testing.assert_close(
                        shared.state.q.view(torch.int64),
                        original.state.q.view(torch.int64),
                        rtol=0,
                        atol=0,
                    )
                    assert torch.equal(
                        shared.state.pml_aux.data.view(torch.int64),
                        original.state.pml_aux.data.view(torch.int64),
                    )
                original.step(diagnostics=False)
                shared.step(diagnostics=False)
                assert shared.last_dt == original.last_dt
                assert torch.equal(
                    shared.state.q.view(torch.int64), original.state.q.view(torch.int64)
                )
                assert torch.equal(
                    shared.state.pml_aux.data.view(torch.int64),
                    original.state.pml_aux.data.view(torch.int64),
                )
    finally:
        dist.destroy_process_group()


def test_two_tile_pml_registers_nonzero_halos_and_retry(tmp_path):
    import torch.multiprocessing as mp

    mp.start_processes(
        _aux_register_worker,
        args=(str(tmp_path / "aux-gloo"),),
        nprocs=2,
        start_method="fork",
    )
