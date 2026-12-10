"""Spatial fidelity masks must agree between a sending slice and its opposing ghost."""
from types import SimpleNamespace

import numpy as np
import pytest

from pycartcaas.core3d.brick_halo import BrickLayout
from pycartcaas.core3d.halo_guarded_source import guard_geometry, protected_mask


def test_guard_masks_include_every_forwarded_word_and_wrap_periodic_axes():
    shape=(24,20,23)
    axes=tuple(np.linspace(-1,1,n) for n in shape)
    geometry=axes,((.1,-.3,.25,.85,-.7,.5),)
    grid=(2,2,2)
    mixed_faces=0
    for rank in range(8):
        layout=BrickLayout(shape,grid,rank,('x','z'))
        for axis in range(3):
            for side in (-1,1):
                peer=layout.peer(axis,side)
                if peer is None:
                    continue
                other=BrickLayout(shape,grid,peer,('x','z'))
                current=protected_mask(layout,axis,side,geometry)
                incoming=protected_mask(other,axis,-side,geometry,receive=True)
                np.testing.assert_array_equal(current,incoming)
                mixed_faces+=bool(np.any(current) and np.any(~current))
    assert mixed_faces>0


def test_guard_rejects_bad_annuli_and_computes_true_uniform_centers(tmp_path):
    cfg=SimpleNamespace(mesh=None,origin=(.1,.3,.7),spacing=(.5,.25,.4))
    layout=BrickLayout((13,14,16),(1,1,1),0)
    file=tmp_path/'region.json'
    file.write_text('{"annuli":[{"center_xy":[0,0],"r_inner":1,"r_outer":0.5,"z_min":-1,"z_max":1}]}')
    with pytest.raises(ValueError,match='finite, ordered'):
        guard_geometry(cfg,layout,file)
    file.write_text('{"annuli":[{"center_xy":[0,0],"r_inner":0,"r_outer":0.5,"z_min":-1,"z_max":1}]}')
    axes,ann=guard_geometry(cfg,layout,file)
    assert ann==((0.,0.,0.,.5,-1.,1.),)
    for i in range(3):np.testing.assert_array_equal(axes[i],cfg.origin[i]+(np.arange(layout.shape_xyz[i])+.5)*cfg.spacing[i])


def test_routed_guard_tracks_original_owners_periodic_twins_and_source_relays():
    import torch
    from pycartcaas.core3d.halo_guarded_source import routed_mask
    from pycartcaas.core3d.rhs_relay_halo import relay_pieces

    shape=(25,22,21)
    axes=tuple(np.linspace(-1.1,1.4,n)**3 for n in shape)
    annulus=(.15,-.17,.22,.96,-.54,.65)
    geometry=axes,(annulus,)
    hosts=(0,2,3,1,0,3,0,1)
    rankmap=(4,0,7,3,5,1,6,2)
    packets={}
    counts=dict(pre=0, post=0, twins=0, padding=0, mixed=0)

    class UnequalCuts(BrickLayout):
        def cuts(self,axis):
            return (0,(10,8,9)[axis],self.shape_xyz[axis])

    for rank in range(8):
        layout=UnequalCuts(shape,(2,2,2),rank,('x','z'),brick_rank_map=rankmap)
        indices=[np.arange(lo,hi)%n for (lo,hi),n in zip(layout.padded_bounds(6),shape)]
        x,y,z=[a[i] for a,i in zip(axes,indices)]
        cx,cy,inner,outer,low,high=annulus
        r2=(x[None,:]-cx)**2+(y[:,None]-cy)**2
        truth=((r2>=inner**2)&(r2<=outer**2))[None,:,:]&((z>=low)&(z<=high))[:,None,None]
        marked=torch.from_numpy(np.broadcast_to(truth,(5,*truth.shape)).copy())
        waves=relay_pieces(layout,marked,hosts)
        for wave,neighbors in enumerate(waves):
            for peer,(outgoing,incoming) in neighbors.items():
                tx,rx=[sorted(values,key=lambda v:v[0]) for values in (outgoing,incoming)]
                sizes=[sum(v.numel() for _,v,_ in group) for group in (tx,rx)]
                for receive,entries in enumerate((tx,rx)):
                    n=sizes[receive];pad=max(sizes)-n if wave==1 else 0
                    mask=routed_mask(layout,entries,pad,geometry)
                    oracle=np.concatenate([*(v.numpy().ravel() for _,v,_ in entries),np.zeros(pad,np.bool_)])
                    np.testing.assert_array_equal(mask,oracle)
                    if not receive:
                        counts['pre']+=sum(int(forwarded) for _,_,forwarded in entries) if wave==1 else 0
                        counts['post']+=len(entries) if wave==2 else 0
                        counts['twins']+=int(len({(k[0],k[1],k[2]) for k,_,_ in entries})<len(entries))
                        counts['padding']+=pad
                        counts['mixed']+=int(np.any(mask) and np.any(~mask))
                    key=(rank,peer,wave) if not receive else (peer,rank,wave)
                    packets.setdefault(key,{})[receive]=mask
    for directions in packets.values():
        np.testing.assert_array_equal(directions[0],directions[1])
    assert all(counts.values()),counts


def test_fp64_deadband_pruning_bound_including_binade_boundaries():
    from pycartcaas.core3d.halo_guarded_contiguous import largest_hold_magnitude
    f=np.finfo(np.float64);minimum=np.nextafter(0.,1.)
    samples=np.concatenate([np.ldexp(np.ones(2098),np.arange(-1074,1024)),
        np.array([f.max,minimum,0.]),np.random.default_rng(15).bit_generator.random_raw(10000).view('f8')])
    samples=np.abs(samples[np.isfinite(samples)])
    below=np.nextafter(samples,0.)
    for tolerance in (0.,minimum,3*minimum,1e-300,1e-48,np.ldexp(1.,-160),1e-12,1.,f.max):
        limit=largest_hold_magnitude(tolerance)
        active=(below!=samples)&((samples-below)<=tolerance)
        assert np.all(samples[active]<=limit)
        if limit and limit<f.max:
            assert limit-np.nextafter(limit,0.)<=tolerance
            assert np.nextafter(limit,np.inf)-limit>tolerance
    assert largest_hold_magnitude(1e-48)==np.ldexp(1.,-107)
    for v in (-1.,np.nan,np.inf):
        with pytest.raises(ValueError):largest_hold_magnitude(v)
