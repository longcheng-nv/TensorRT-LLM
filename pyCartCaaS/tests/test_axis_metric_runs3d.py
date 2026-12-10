"""Check that every specialized Hopper block has exactly the original staged metric rows."""
import numpy as np
import torch

from pycartcaas.core3d.axis_metric_runs import classify,plan


def test_wrap_tail_offset_and_mutation():
    h=1./256
    metric=torch.full((1,1,127),h,dtype=torch.float64)
    metric.flatten()[85:96]=h*2
    for span in (8,16,32):
        for first,last in ((0,127),(2,126),(17,85)):
            runs=plan(metric,first,last-first,span,h)
            labels={j:uniform for start,count,uniform in runs for j in range(start,start+count)}
            if not labels:continue
            assert sorted(labels)==list(range((last-first+span-1)//span))
            for i,uniform in labels.items():
                rows=(first+i*span+np.arange(-6,span+6))%metric.numel()
                assert uniform==bool((metric.flatten()[rows]==h).all())
    before=plan(metric,0,127,16,h)
    metric.flatten()[10]+=h
    after=plan(metric,0,127,16,h)
    assert before and after and before!=after
    metric.flatten()[10]-=h
    assert plan(metric,0,127,16,h)==before


def test_declines_small_or_fragmented_and_checks_last_halo():
    h=.125
    assert not classify(np.full(16,h),0,16,8,h)
    values=np.full(512,h)
    values[30::55]=h*2
    assert not classify(values,0,512,16,h)
    metric=np.full(115,h);metric[-1]=h*2
    runs=classify(metric,0,115,16,h)
    assert runs[0][2] is False and runs[-1][2] is False
    assert sum(n for _,n,_ in runs)==8
