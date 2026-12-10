"""Only spacings with an exactly representable, normal reciprocal can use multiplication."""
import numpy as np
import pytest

from pycartcaas.core3d.prepare_cute import _tag_dyadic_metrics


@pytest.mark.parametrize('spacings, expected_mode', [
    ([0.75, 0.3], 0),
    ([2.0**-1022, 1/256, 1/128, 2.0**1022], 1),
    ([0.75, 1/256, np.nextafter(1/128, 1), 2.0**1023], 2),
])
def test_tagged_metric_preserves_binary64_quotient(spacings, expected_mode):
    h = np.array(spacings)
    source = h.copy()
    mode, tagged = _tag_dyadic_metrics(h)
    assert mode == expected_mode
    np.testing.assert_array_equal(h.view(np.uint64), source.view(np.uint64))
    x = np.array([0., -0., 1., -1., 1/3, 0.65, np.nextafter(0., 1), -np.finfo(float).max])
    with np.errstate(over='ignore', under='ignore'):
        for divisor, value in zip(h, tagged):
            result = (x * -value) if value < 0 else (x / value)
            np.testing.assert_array_equal(result.view(np.uint64), (x / divisor).view(np.uint64))


def test_cached_axis_matches_mutations_and_unversioned_metrics():
    import torch
    from pycartcaas.core3d.prepare_cute import _dyadic_metrics
    h = torch.tensor((.5, .5, .3),dtype=torch.float64)
    assert _dyadic_metrics((h,h,h))[0] == (2,2,2)
    h.fill_(.25)
    mode, tensors = _dyadic_metrics((h,h,h))
    assert mode == (1,1,1) and torch.equal(tensors[0], torch.full_like(h,-4.))
    with torch.inference_mode():
        unsafe = h.clone()
        mode, tensors = _dyadic_metrics((unsafe,unsafe,unsafe))
        assert mode == (0,0,0) and tensors[0] is unsafe
