"""Exercise the compiled XY/Z filter through the Cartesian solver entry point."""
import pytest
import torch
from pycartcaas.core3d.config import CaseConfig3D
from pycartcaas.core3d.distributed import DistributedSolver3D


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("mapped,compiled", [(False, False), (False, True), (True, True)])
def test_xy_z_calibrated_filter_matches_compiled_cartesian_passes(monkeypatch, mapped, compiled):
    pytest.importorskip("cupy")
    options = dict(backend="torch", device="cuda", filter_sigma=.12, compile_rhs=compiled, ns_flag=1, viscous_scheme="energy_stable",
                   reference_velocity=.2, persistent_rk_buffers=True, streamed_energy_rhs=True,
                   low_memory_rk=True, compact_pml_aux=True)
    if mapped:
        mesh = dict(kind="thesis_quartic", h=.125, q0=1.04,
                    **{a:dict(block=[-.75,.75],physical=[-1.4,1.4]) for a in "xyz"})
        cfg = CaseConfig3D.with_mesh(mesh, 6, **options)
    else:
        cfg = CaseConfig3D(nx=35,ny=23,nz=21,pml_cells=5,periodic_axes=("y","z"),**options)
    monkeypatch.setenv("PCC_CARTESIAN_OWNED_FILTER","xy-z-compiled")
    solver = DistributedSolver3D.initialize(cfg,process_grid=(1,1,1))
    op = solver._owned_background_filter
    if mapped or not compiled:
        assert op is not None and op.two_pass
    # Some uniform compiled passes have a different FMA order. Calibration
    # takes the native path whenever its per-axis word comparison fails.
    field = torch.randn_like(solver.state.q)
    actual = solver._filter(field)
    solver._owned_background_filter = None
    expected = solver._filter(field)
    assert torch.equal(actual.view(torch.int64),expected.view(torch.int64))
