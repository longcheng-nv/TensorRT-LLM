"""Geometric conservation of CTA partitions and the exported conservative-state pitches."""
from contextlib import nullcontext
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from pycartcaas.core3d.direction_bricks import windows,run

TILES=((64,4),(32,16),(32,16))


@pytest.mark.parametrize('k', [1, 2, 3])
def test_native_stage_only_needs_its_active_pml_partner(k, monkeypatch):
    from types import SimpleNamespace
    import torch
    from pycartcaas.core3d.direction_bricks import has_empty_auxiliary
    from pycartcaas.core3d.pml_compact import CompactPMLAux
    from pycartcaas.core3d.rhs_graph import CartesianRHSGraph
    empty = CompactPMLAux(((), (), ()), torch.empty(0), (2, 2, 2))
    live = SimpleNamespace(boxes=((object(),), (), ()))
    active = 2 if k == 1 else 1
    stage = [k, None, None, None]
    assert not has_empty_auxiliary(empty, stage, None)
    stage[active] = empty
    assert has_empty_auxiliary(empty, stage, None)
    stage[active] = live
    assert not has_empty_auxiliary(empty, stage, None)
    stage[active] = empty
    assert not has_empty_auxiliary(live, stage, None)
    observed = []
    def observe(cells, widths, rows, tier):
        observed.append(rows)
        return False
    monkeypatch.setenv('PCC_CUTE_REFERENCE_GRAPH_AXES','all')
    q = torch.empty((5, 2, 2, 2))
    instance = SimpleNamespace(eligible=observe)
    CartesianRHSGraph.run(instance, None, q, q, empty, stage, None, None, (0, 2, 0, 2))
    assert observed[-1] == (((), (), ()),) * 3
    stage[active] = None
    CartesianRHSGraph.run(instance, None, q, q, empty, stage, None, None, (0, 2, 0, 2))
    assert observed[-1] is None

@pytest.mark.parametrize('kind',['1x1','1x2','2x1','2x2'])
@pytest.mark.parametrize('width,height',[(177,173),(188,188),(192,192),(129,97)])
def test_all_direction_ctas_partition_the_original_window(kind,width,height):
    xl,yl=5,9
    original=(xl,xl+width,yl,yl+height)
    blocks=windows(original,233,TILES,kind) or [original]
    visits=np.zeros((height,width),np.int8)
    for x,xh,y,yh in blocks:
        assert (x-xl)%64==(y-yl)%32==0
        visits[y-yl:yh-yl,x-xl:xh-xl]+=1
    assert np.all(visits==1)
    for sx,sy in [(64,4),(16,32),(16,1)]:
        split=[(i,j) for l,r,t,b in blocks for j in range(t,b,sy) for i in range(l,r,sx)]
        normal={(i,j) for j in range(yl,yl+height,sy) for i in range(xl,xl+width,sx)}
        assert len(split)==len(normal) and set(split)==normal


def test_rk_slices_keep_independent_pitched_rollback_and_destination():
    original=(4,143,7,103);depth=65
    field=6_500;zstride=4_010;ystride=191
    # The fake launcher inspects the same pointer contract as the native kernel.
    buf=torch.empty(30000)
    base,dest=buf[:14500],buf[15000:]
    dt=torch.tensor(0.125)
    launches=[]
    def record(q,common,cfg,d,**args):
        l,h,t,b=args['owned_xy']
        if d<2:
            assert args['conservative_rk'] is None
        else:
            k,prev,target,step,f,z,y=args['conservative_rk']
            offset=(t-original[2])*ystride+l-original[0]
            assert prev.data_ptr()==base.data_ptr()+offset*base.element_size()
            assert target.data_ptr()==dest.data_ptr()+offset*dest.element_size()
            assert step is dt and (k,f,z,y)==(2,field,zstride,ystride)
        assert args['_tile_override']==TILES[d] and args['init']==(d==0)
        launches.append((d,args['owned_xy']))
    energy=SimpleNamespace(_tile=lambda j,*_,**kw:TILES[j],_common_launch=lambda *_,**kw:None,
                           fused_energy_direction=record)
    out=SimpleNamespace(shape=(5,depth,115,157))
    assert run(energy,None,None,None,out,slice(2,2+depth),original,(2,base,dest,dt,field,zstride,ystride),
               '1x1','2',lambda _:nullcontext())
    assert [d for d,_ in launches]==[0,1,2]*(len(launches)//3)


def test_unselected_sizes_keep_native_dispatch():
    assert not windows((0,188,0,188),240,TILES,'off')
    assert not windows((0,6,0,188),240,TILES,'1x1')
    assert not windows((0,564,0,564),480,TILES,'1x1')
