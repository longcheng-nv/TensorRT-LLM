import pytest
import numpy as np
import torch
from pycartcaas.core3d.halo_cartesian_source import cartesian_source_rows


def test_cartesian_source_warp_crosses_component_region_and_zero_padding():
    v=torch.empty((5,11,17,29),dtype=torch.float64)
    a,b=v[:,1:4,2:9,3:9],v[:,5:8,8:16,2:5]
    n=a.numel()+b.numel()
    packet=torch.empty(n+113,dtype=v.dtype)
    parts=[(a,packet[:a.numel()].view_as(a)),(b,packet[a.numel():n].view_as(b))]
    rows,first=cartesian_source_rows(packet,parts)
    exact=[]
    for view,_ in parts:
        for c,z,y,x in np.ndindex(tuple(view.shape)):
            exact.append(view.data_ptr()+8*sum(i*s for i,s in zip((c,z,y,x),view.stride())))
    exact += [0]*(len(packet)-n)
    for i,want in enumerate(exact):
        j=first[i//32]
        while i>=rows[j,0]:j+=1
        _,base,start,nx,ny,sz,sy,sx=rows[j]
        cell=i-start;line=cell//nx
        got=0 if not base else base+8*((line//ny)*sz+(line%ny)*sy+(cell%nx)*sx)
        assert got==want


@pytest.mark.skipif(not torch.cuda.is_available(),reason="CUDA")
@pytest.mark.parametrize("groups",[False,True])
def test_fused_cartesian_source_exact_raw_compressed_and_quiet(groups):
    from pycartcaas.core3d.halo_cartesian_source import CartesianSource
    from pycartcaas.core3d.halo_identical import IdenticalAdaptiveFace
    from pycartcaas.core3d.halo_sparse_groups import GroupSparseFace
    make=GroupSparseFace if groups else IdenticalAdaptiveFace
    device='cuda'
    v=torch.empty((5,13,67,97),device=device,dtype=torch.float64)
    views=[v[:,1:4,2:64,4:10],v[:,4:9,8:47,9:75]]
    real=sum(a.numel() for a in views)
    n=real+7
    source=torch.zeros(n,device=device,dtype=v.dtype)
    gathered=torch.full_like(source,13)
    parts=[];off=0
    for a in views:
        parts.append((a,gathered[off:off+a.numel()].view_as(a)));off+=a.numel()
    rr,rf=torch.empty_like(source),torch.empty_like(source)
    reference=make(source,rr);fused=make(gathered,rf);plan=CartesianSource(fused,gathered,parts)
    rng=np.random.default_rng(121039)
    for cycle,sign in enumerate((0,1,0,-1,0)):
        if cycle==0:v.zero_()
        if cycle==1:views[0][1,1,2,3]=1.
        if cycle==3:v.view(torch.int64).copy_(torch.from_numpy(rng.bit_generator.random_raw(v.numel()).view(np.int64).reshape(v.shape)))
        for view,packed in parts:
            source[packed.storage_offset():packed.storage_offset()+view.numel()].view_as(view).copy_(view)
        reference.measure();fused.measure(plan)
        s=int(reference.count.item())
        assert ((s>0)-(s<0))==sign and s==int(fused.count.item())
        assert torch.equal(source.view(torch.int64),gathered.view(torch.int64))
        expected=reference.pack(s);actual=fused.pack(s);assert torch.equal(expected,actual)
        for c,frame in ((reference,expected),(fused,actual)):
            c.receive(s).copy_(frame);c.unpack(s)
            for item in (c.target,c.predictor.tx_history,c.predictor.rx_history):
                assert torch.equal(torch.from_dlpack(item).view(torch.int64),source.view(torch.int64))
