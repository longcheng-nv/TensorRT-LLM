from types import SimpleNamespace

import numpy as np

from pycartcaas.core3d.brick_wall import RotorWallOwners
from pycartcaas.core3d.ib import rigid_motion


def test_rigid_speed_certificate_only_skips_a_proven_preconditioner_travel_check():
    rng=np.random.default_rng(1208)
    positions=rng.normal(size=(117,3))
    normals=positions/np.linalg.norm(positions,axis=1)[:,None]
    for v in (np.zeros(3),np.array((-.5,.9,.4))):
        w=np.array((.52,-.61,.37))
        center=np.array((.4,-.3,1.))
        bound=np.max(np.linalg.norm(np.cross(w,positions-center),axis=1))+np.linalg.norm(v)
        t0=.475
        p0=rigid_motion(positions,normals,w,center,v,t0)[0]
        probe=SimpleNamespace(_travel_bound=(bound,np.max(abs(positions)),np.linalg.norm(w),np.linalg.norm(v)),
                              _factor_pose_time=t0)
        for dt in (.2,-.012,0.,.555):
            time=t0+dt
            moved=rigid_motion(positions,normals,w,center,v,time)[0]
            fact=np.linalg.norm(moved-p0,axis=1).max()
            for tol in (max(0.,fact-1.e-10),np.nextafter(fact,np.inf),bound*abs(dt)+1e-9):
                probe.reuse_travel=tol
                certified=RotorWallOwners._reuse_from_speed_bound(probe,time)
                assert not certified or fact < tol
            assert certified
        probe.reuse_travel=1.e30
        assert not RotorWallOwners._reuse_from_speed_bound(probe,1.e20)
        probe._factor_pose_time=None
        assert not RotorWallOwners._reuse_from_speed_bound(probe,t0)
