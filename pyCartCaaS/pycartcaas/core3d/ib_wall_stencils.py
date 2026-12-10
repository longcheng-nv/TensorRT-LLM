"""Build the normal, probe and shear stencils in one shared Cartesian index space."""
from functools import lru_cache
import os

import numpy as np

from .ib_axis_device import wall_axis_part
from .ib_stencil_gpu import BITMAP_BUDGET, _module


@lru_cache(maxsize=16)
def _union_kernels(device):
    import cupy as cp
    module = cp.RawModule(code=r"""
    extern "C" __global__ void counts(int words,unsigned *m,int *prefix) {
        int i=blockIdx.x*blockDim.x+threadIdx.x;
        if (i>=words) return;
        unsigned combined=m[i]|m[words+i]|m[2LL*words+i];
        m[3LL*words+i]=combined;
        for (int k=0;k<4;k++)
            prefix[(long long)k*(words+1)+i+1]=__popc(m[(long long)k*words+i]);
    }
    extern "C" __global__ void indices(int words,const unsigned *m,const int *p,
            long long *normal,long long *probe,long long *shear,
            int z0,int y0,int x0,int by,int bx,const double* ax,const double* ay,const double* az,
            double* normal_xyz,double* stress_xyz) {
        int i=blockIdx.x*blockDim.x+threadIdx.x;
        if (i>=words) return;
        unsigned combined=m[3LL*words+i];
        int first=p[3LL*(words+1)+i];
        long long *to[3]={normal,probe,shear};
        for (int k=0;k<3;k++) {
            unsigned bits=m[(long long)k*words+i];
            int pos=p[(long long)k*(words+1)+i];
            while(bits) {
                unsigned lowest=bits & (0u-bits);
                to[k][pos]=first+__popc(combined & (lowest-1u));
                if(normal_xyz && k!=1) {
                    int cell=i*32+__ffs(lowest)-1, yz=cell/bx;
                    double* xyz=(k==0 ? normal_xyz : stress_xyz)+3LL*pos;
                    xyz[0]=ax[x0+cell%bx]; xyz[1]=ay[y0+yz%by]; xyz[2]=az[z0+yz/by];
                }
                ++pos;
                bits^=lowest;
            }
        }
    }
    """, options=("--std=c++11",))
    return module.get_function("counts"), module.get_function("indices")


def compact_wall_roles(cp, targets, axes, spacing, *, bitmap_budget=BITMAP_BUDGET, with_coordinates=False):
    """Return the three original CSR matrices, their maps and sorted union, or fall back."""
    n = len(targets[0])
    if n == 0 or 3*n > np.iinfo(np.int32).max or any(t.shape != (n, 3) for t in targets):
        return None
    all_targets = (targets.reshape(3*n,3) if hasattr(targets,"__cuda_array_interface__")
                   else np.concatenate(targets))
    part = wall_axis_part(cp, all_targets, axes, spacing)
    assembly=_prepare_roles(cp,part,n,axes,bitmap_budget,with_coordinates)
    if assembly is None:return None
    sizes,finish=assembly
    return finish(sizes.get().tolist())


def paired_wall_roles(cp,targets,axes,spacing,*,bitmap_budget=BITMAP_BUDGET,with_coordinates=False):
    """Build two independent triplets of CSR matrices and share shape synchronizations."""
    from .ib_axis_device import paired_axis_parts
    if len(targets)!=2 or any(len(group)!=3 for group in targets):
        raise ValueError("Each of the two poses needs normal, probe and shear coordinates")
    n=len(targets[0][0])
    if not n or 3*n>np.iinfo(np.int32).max or any(v.shape!=(n,3) for group in targets for v in group):
        return None
    xp=cp if hasattr(targets[0][0],"__cuda_array_interface__") else np
    positions=xp.stack([xp.concatenate(tuple(group),axis=0) for group in targets])
    parts=paired_axis_parts(cp,positions,axes,spacing)
    assemblies=[_prepare_roles(cp,part,n,axes,bitmap_budget,with_coordinates) for part in parts]
    if any(a is None for a in assemblies):return None
    sizes=cp.stack([r[0] for r in assemblies]).get().tolist()
    return [finish(lengths) for (_,finish),lengths in zip(assemblies,sizes)]


def _prepare_roles(cp,part,n,axes,bitmap_budget,with_coordinates):
    from cupyx.scipy.sparse import csr_matrix
    (z0,z1),(y0,y1),(x0,x1) = part["bounds"]
    nz,ny,nx = part["shape"]
    by,bx = y1-y0+1,x1-x0+1
    cells = (z1-z0+1)*by*bx
    words = (cells+31)//32
    width = part["width"]
    if (not words or max(nx,ny,nz,cells,n*width**3,n*32)>=2**31 or 32*words+16>bitmap_budget):
        return None

    parts = [dict(part,count=n,indices=part["indices"][:,i*n:(i+1)*n],
                  weights=part["weights"][:,i*n:(i+1)*n]) for i in range(3)]
    device = cp.cuda.Device().id
    mod = _module(device)
    mark, fill, ids = (mod.get_function(k) for k in ("mark","write_entries","active_ids"))
    counts, map_columns = _union_kernels(device)
    bounds = tuple(map(np.int32,(z0,z1,y0,x0,by,bx)))
    masks = cp.zeros((4,words),cp.uint32)
    ptr = cp.zeros((3,n+1),cp.int32)
    prefix = cp.zeros((4,words+1),cp.int32)
    marker_grid, word_grid = ((n+7)//8,), ((words+255)//256,)
    args = [(np.int32(n),np.int32(width),*p["indices"],*p["weights"],*bounds) for p in parts]
    packed=None
    if width==4 and os.getenv("PCC_WALL_STENCIL_LAYOUT")=="packed":
        from .ib_wall_packed_stencil import PackedRoleStencils
        packed=PackedRoleStencils(cp,n,words,part,bounds)
        packed.count(masks,ptr)
    else:
        for i,a in enumerate(args):
            mark(marker_grid,(256,),(*a,masks[i],ptr[i]))
    counts(word_grid,(256,),(np.int32(words),masks,prefix))
    cp.cumsum(ptr,axis=1,dtype=cp.int32,out=ptr)
    cp.cumsum(prefix,axis=1,dtype=cp.int32,out=prefix)
    # All three compact-column counts, three nonzero counts and the union size
    # share a single device-to-host synchronization.
    sizes=cp.concatenate((ptr[:,-1],prefix[:,-1]))
    def finish(lengths):
        union = cp.empty(lengths[6],cp.int64)
        ids(word_grid,(256,),(np.int32(words),masks[3],prefix[3],np.int32(z0),*bounds[2:],
                              np.int32(ny),np.int32(nx),union))
        maps = [cp.empty(lengths[3+i],cp.int64) for i in range(3)]
        if with_coordinates:
            coords=[cp.empty((len(maps[i]),3),cp.float64) if i!=1 else None for i in range(3)]
            axis_args=part.get("device_xyz")
            if axis_args is None:
                axis_args=tuple(cp.asarray(axis,dtype=cp.float64,order="C") for axis in axes)
            out_args=(coords[0],coords[2])
        else:
            coords=None
            axis_args=(np.uint64(0),)*3
            out_args=(np.uint64(0),)*2
        map_columns(word_grid,(256,),(np.int32(words),masks,prefix,*maps,np.int32(z0),np.int32(y0),
                                     np.int32(x0),np.int32(by),np.int32(bx),*axis_args,*out_args))
        matrices = []
        entries=packed.entries(cp,lengths,masks,prefix,ptr) if packed else None
        for i,a in enumerate(args):
            if packed:
                col,data=entries[i]
            else:
                col = cp.empty(lengths[i],cp.int32)
                data = cp.empty(lengths[i],cp.float64)
                fill(marker_grid,(256,),(*a,masks[i],prefix[i],ptr[i],col,data))
            matrices.append(csr_matrix((data,col,ptr[i]),shape=(n,lengths[3+i])))
        return parts,matrices,maps,union,coords
    return sizes,finish


def sliced_pose(points, normals, groups, time):
    """Keep contiguous material ranges as views through the original rigid transform."""
    from .ib import rigid_motion

    present = [g for g in groups if len(g[0])]
    prepared = []
    for indices, omega, center, translation in present:
        lo,hi = int(indices[0]),int(indices[-1])+1
        contiguous = (hi-lo==len(indices) and lo>=0 and hi<=len(points)
                      and np.all(indices[1:] == indices[:-1]+1))
        selection = slice(lo,hi) if contiguous else indices
        if contiguous and lo==0 and hi==len(points) and len(present)==1:
            return rigid_motion(points,normals,omega,center,translation,time)
        prepared.append((selection,omega,center,translation))
    moved, directions, velocities = np.empty_like(points),np.empty_like(normals),np.empty_like(points)
    for idx,omega,center,translation in prepared:
        moved[idx],directions[idx],velocities[idx] = rigid_motion(points[idx],normals[idx],omega,center,translation,time)
    return moved,directions,velocities
