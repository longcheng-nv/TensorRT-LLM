"""Acceptance gates must reject failures, independently of pytest execution."""
import pytest
from pycartcaas.core3d.verification import _failed_checks,run_verification,THRESHOLDS


def test_verification_gate_walk_does_not_hide_nested_failure():
    report={"acoustics":[{"checks":{"convergence":True,"amplitude":False}}],
            "ib":{"checks":{"balance":False,"adjoint":True}}}
    assert _failed_checks(report)==["acoustics[0].amplitude","ib.balance"]
    assert THRESHOLDS["minimum_observed_order"]==3.


@pytest.mark.parametrize("grids",[(12,24),(12,12,24),(6,12,24)])
def test_verification_rejects_insufficient_or_unordered_refinements(tmp_path,grids):
    with pytest.raises(ValueError,match="three strictly increasing"):
        run_verification(tmp_path,grid_sizes=grids,make_plots=False)
