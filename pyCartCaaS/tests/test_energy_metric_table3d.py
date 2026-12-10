from fractions import Fraction
import math

import numpy as np
import torch

from pycartcaas.core3d.energy_metric_table import for_launch, table_values


def test_cell_face_reciprocals_and_wrapped_cta_votes():
    rng=np.random.default_rng(97)
    for n in (1,7,63,188,255):
        h=np.exp2(rng.integers(-70,71,n,dtype=np.int64).astype(np.float64))
        h[::7]*=1.0625
        for length in (8,32,64,128):
            hh,recip,half_recip,vote=table_values(h,length).reshape(4,-1)
            np.testing.assert_array_equal(hh.view(np.int64),h.view(np.int64))
            def exact_recip(x):return float(1/Fraction.from_float(float(x)))
            dense=[exact_recip(x) for x in h]
            midpoint=[.5*(x+y) for x,y in zip(h,np.roll(h,-1))]
            faces=[exact_recip(x) for x in midpoint]
            assert dense==list(recip) and faces==list(half_recip)
            def differs(d,r):return Fraction.from_float(d)*Fraction.from_float(r)!=1
            hc=[differs(x,y) for x,y in zip(h,dense)]
            fc=[differs(x,y) for x,y in zip(midpoint,faces)]
            for i in range(n):
                expected=any(hc[(i+a-6)%n] for a in range(length+12)) or any(fc[(i+a-4)%n] for a in range(length+6))
                assert vote[i]==float(expected)


def test_source_version_and_unusual_metrics():
    q=torch.ones(17,dtype=torch.float64)
    table=for_launch(q,8)
    assert table is for_launch(q.view(-1),8)
    q[0]=1.25
    refreshed=for_launch(q,8)
    assert refreshed is not table and float(refreshed[17])==.8
    for h in (0.,-0.,-1.,2.**-80,2.**80,math.nan,math.inf):
        q[0]=h
        assert for_launch(q,8) is None
    with torch.inference_mode():
        assert for_launch(torch.ones(7,dtype=torch.float64),8) is None


def test_single_residual_certificate_at_closest_rounding_midpoints():
    from pycartcaas.core3d.energy_metric_table import one_correction
    rng=np.random.default_rng(842051)
    divisors=[(1.4-1)*.71,.5,1.25,1.5,.283,2.**-52,2.**71]
    divisors.extend(map(float,rng.uniform(.002,1.6,72)))
    assert one_correction(divisors[0])
    certified=0
    for d in divisors:
        if not one_correction(d):continue
        certified+=1
        D=Fraction(d);R=Fraction(1./d)
        M=int(math.frexp(d)[0]*2**53)
        trailing=(M & -M).bit_length()-1
        odd=M>>trailing
        ms={2**52,2**53-1,M,int(rng.integers(2**52,2**53))}
        if odd>1:
            for lower,upper,scale in ((2**52,M,53-trailing),(M,2**53,52-trailing)):
                for offset in (-5,-3,-1,1,3,5):
                    # Solve for exact quotients nearest a binary64 midpoint.
                    residue=((odd+offset)//2)*pow(2**scale,-1,odd)%odd
                    mx=residue+max(0,(lower-residue+odd-1)//odd)*odd
                    if mx<upper:
                        ms.add(mx)
        for m in ms:
            for power in (-899,-1,0,1,899):
                x=math.ldexp(m,power-52)
                for sign in (-1,1):
                    X=Fraction(x*sign)
                    q=Fraction(float(X*R))
                    residual=Fraction(float(X-q*D))
                    single=float(q+residual*R)
                    assert single.hex()==float(X/D).hex(),(d,x,sign)
    assert certified>=20


def test_constituent_and_cta_certificates_cover_cell_and_face_divisors():
    from pycartcaas.core3d.energy_metric_table import one_correction
    h=np.array([.5,.71,1.25,1.,.7,.75,1.,.5,.283,1.],dtype=np.float64)
    for mode in (2,3):
        _,cell,face,votes=table_values(h,8,mode).reshape(4,-1)
        mid=(h+np.roll(h,-1))*.5
        if mode==3:
            assert (np.signbit(cell)==[one_correction(float(t)) for t in h]).all()
            assert (np.signbit(face)==[one_correction(float(t)) for t in mid]).all()
        for i,v in enumerate(votes):
            if v==2:
                assert all(one_correction(float(h[(i+a)%len(h)])) for a in range(-6,14))
                assert all(one_correction(float(mid[(i+a)%len(h)])) for a in range(-4,10))
