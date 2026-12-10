"""Device recurrence parity through topology, input, limit and stream changes."""

import pytest
import torch


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA scalar PCG")
@pytest.mark.parametrize("mode", ["graph", "cooperative"])
def test_scalar_pcg_replays_original_recurrence(mode):
    cp = pytest.importorskip("cupy")
    import cupyx.scipy.sparse as cs
    from pycartcaas.core3d.ib_normal_pcg import solve32
    from pycartcaas.core3d.ib_normal_workspace import PersistentNormalPCG
    from pycartcaas.core3d.ib_normal_cooperative import CooperativeNormalPCG

    workspace = (
        PersistentNormalPCG(batch=8) if mode == "graph" else CooperativeNormalPCG()
    )
    if (
        mode == "cooperative"
        and not cp.cuda.runtime.getDeviceProperties(0)["cooperativeLaunch"]
    ):
        pytest.skip("Cooperative launch support required")
    gen = cp.random.default_rng(377)
    n = 1031
    b = gen.random((n, 1), dtype=cp.float64)
    groups = (n + 31) // 32
    order = cp.arange(groups * 32, dtype=cp.int64).reshape(groups, 32)
    lower = cp.tile(cp.eye(32, dtype=cp.float64)[None], (groups, 1, 1))
    base = cs.eye(n, dtype=cp.float64, format="csr")
    tri = cs.diags([-0.3, 2.0, -0.2], [-1, 0, 1], shape=(n, n), format="csr")
    # Symmetric positive definite for all ordinary test inputs.
    tri = tri + tri.T
    tri.sort_indices()
    saved = []
    for stream in (cp.cuda.get_current_stream(), cp.cuda.Stream(non_blocking=True)):
        stream.wait_event(cp.cuda.get_current_stream().record())
        with stream:
            for mat in (base, tri, tri):
                mat.data *= 1.125
                args = cp, mat, lower, order, b, cp.linalg.norm(b), 1e-12, 513
                x, it = workspace.solve(*args)
                ref, orig_it = solve32(*args)
                assert bool(cp.array_equal(x.view(cp.uint64), ref.view(cp.uint64)))
                assert int(it.item()) == int(orig_it.item())
                saved.append((x, x.copy()))
            if mode == "graph":
                assert workspace.rebuilds == 2
            x, it = workspace.solve(
                cp, base, lower, order, cp.zeros_like(b), cp.asarray(0.0), 1e-12, 1
            )
            assert not bool(x.any()) and it.item() == 0
            with pytest.raises(RuntimeError, match="positive finite search curvature"):
                workspace.solve(cp, -base, lower, order, b, cp.linalg.norm(b), 1e-12, 8)
            with pytest.raises(RuntimeError, match="exceeded"):
                workspace.solve(cp, tri, lower, order, b, cp.linalg.norm(b), 1e-12, 1)
        stream.synchronize()
    for x, snapshot in saved:
        assert bool(cp.array_equal(x, snapshot))
