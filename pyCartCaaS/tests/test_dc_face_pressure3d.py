"""Keep the transmitted third-plane pressures and each directed face in its native order."""
import pytest
import torch

from pycartcaas.core3d.brick_dc_owned import OwnedPressureDC
from pycartcaas.core3d.brick_halo import BrickLayout
from pycartcaas.core3d.config import CaseConfig3D


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize("axis", range(3))
@pytest.mark.parametrize("sides", [(-1,), (1,), (-1, 1)])
@pytest.mark.parametrize("mode", ["pair", "pack-pair"])
def test_paired_face_pressure_restores_strided_remote_values(monkeypatch, axis, sides, mode):
    cp = pytest.importorskip("cupy")
    shape = (67, 25, 13)
    config = CaseConfig3D(nx=shape[0], ny=shape[1], nz=shape[2], backend="torch", device="cuda")
    layout = BrickLayout(shape, (1, 1, 1), 0)
    q = torch.ones((5, *reversed(shape)), device="cuda", dtype=torch.float64)
    dimensions = list(q.shape[1:])
    dimensions[2-axis] = 3
    ghosts, corrections = {}, {}
    for side in sides:
        face = torch.randn((5, *dimensions, 2), device=q.device, dtype=q.dtype)[..., 0]
        face[0].abs_().add_(1.)
        if mode == "pack-pair" and side < 0:
            dim = 3-axis
            face = face.narrow(dim,0,1).expand_as(face)
        ghosts[side] = face
        area = face[0].numel() // 3
        ids = torch.arange(area, device=q.device)[::7]
        pressure = torch.randn((len(ids), 2), device=q.device, dtype=q.dtype)[:, 0]
        pressure[0] = float("nan")
        corrections[side] = ids, pressure
    states = []
    for chosen in ("off", mode):
        monkeypatch.setenv("PCC_DC_FACE_PRESSURE", chosen)
        operator = OwnedPressureDC(config, layout, q)
        operator._far_pressure = corrections
        with cp.cuda.ExternalStream(torch.cuda.current_stream().cuda_stream):
            flow, pressures = operator._face_arrays(axis, ghosts)
        states.append([torch.from_dlpack(values[int(side > 0)]) for values in (flow, pressures) for side in sides])
    for native, paired in zip(*states):
        assert torch.equal(paired.view(torch.int64), native.view(torch.int64))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a CUDA device")
@pytest.mark.parametrize("band", [False, True])
def test_fused_column_selection_preserves_nan_padding_and_counts(band):
    pytest.importorskip("cupy")
    from pycartcaas.core3d.brick_dc_owned import active_columns, band_active_columns
    from pycartcaas.core3d.dc_column_selection import DCColumnSelection

    device = torch.device("cuda:0")
    groups, width = 5, 34
    lows = torch.tensor([1., float("nan"), 1., -float("inf"), 1.], device=device)
    highs = torch.tensor([1., 1., 1.01, float("inf"), 1.], device=device)
    bits = torch.tensor([255, 225, 127, 0, 252], dtype=torch.uint8, device=device)
    packet = bits if band else torch.cat((lows.view(torch.uint8), highs.view(torch.uint8), bits))
    offsets = torch.arange(8, device=device)
    count = torch.zeros((), dtype=torch.int64, device=device)
    decode = DCColumnSelection(device.index, band)
    expected_count = 0
    for ratio in (0., 1e-4):
        reference = (band_active_columns(packet, packet, offsets) if band else
                     active_columns(packet, packet, width, ratio, offsets))
        actual = decode(packet, packet, width, ratio, count)
        assert actual.shape == (groups, 8) and torch.equal(actual, reference)
        expected_count += int(reference.any(dim=1).sum())
    assert int(count) == expected_count
