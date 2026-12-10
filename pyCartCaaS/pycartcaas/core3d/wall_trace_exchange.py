"""Exchange local interpolation traces and density for the Cartesian wall projection."""
from .cartesian_hosts import crosses_host
from dataclasses import dataclass
from functools import lru_cache
from itertools import product
from math import ceil, prod
import os

import numpy as np
import torch
import torch.distributed as dist

from .ib import body_group_pose
from .ib_axis_device import wall_axis_part


_SOURCE=r"""
extern "C" __global__ void trace(int n,int kind,int w,const long long* ix,const long long* iy,const long long* iz,
    const double* wx,const double* wy,const double* wz,const double* normals,const double* q,double* out,
    int x0,int y0,int z0,int nx,int ny,int nz,long long cs,long long zs,long long ys,long long xs,
    double gamma,int* bad
    #if DIRECT_PACKET
    ,const long long* order,long long offset
    #endif
    ) {
    int thread=blockIdx.x*blockDim.x+threadIdx.x,row=thread/32,lane=thread&31;
    if(row>=n) return;
    double sum[5]={0.,0.,0.,0.,0.};
    for(int t=lane;t<w*w*w;t+=32) {
        int a=row*w+t/(w*w),b=row*w+t/w%w,c=row*w+t%w;
        int x=(int)ix[c]-x0,y=(int)iy[b]-y0,z=(int)iz[a]-z0;
        if((unsigned)x>=(unsigned)nx || (unsigned)y>=(unsigned)ny || (unsigned)z>=(unsigned)nz) continue;
        double coeff=(wz[a]*wy[b])*wx[c];
        if(!(coeff>0.)) continue;
        const double* cell=q+xs*x+ys*y+zs*z;
        double r=cell[0],m0=cell[cs],m1=cell[2*cs],m2=cell[3*cs];
        double u=m0/r,v=m1/r,s=m2/r;
        if(kind==0) {
            double e=cell[4*cs],p=(gamma-1.)*(e-.5*((m0*u+m1*v)+m2*s));
            if(!(r>0.) || !(p>0.) || !isfinite(r) || !isfinite(m0) || !isfinite(m1) || !isfinite(m2)
                    || !isfinite(e)) atomicExch(bad,1);
            sum[0]+=coeff*r;sum[1]+=coeff*u;sum[2]+=coeff*v;sum[3]+=coeff*s;sum[4]+=coeff*(gamma*p/r);
        } else {
            if(!(r>0.) || !isfinite(r) || !isfinite(u) || !isfinite(v) || !isfinite(s)) atomicExch(bad,1);
            sum[0]+=coeff*u;sum[1]+=coeff*v;sum[2]+=coeff*s;
        }
    }
    int fields=kind==0?5:3;
    for(int j=0;j<fields;++j)
        for(int d=16;d;d/=2) sum[j]+=__shfl_down_sync(0xffffffffu,sum[j],d);
    if(!lane) {
        if(kind==1) sum[0]=(sum[0]*normals[3LL*row]+sum[1]*normals[3LL*row+1])+sum[2]*normals[3LL*row+2];
        int count=kind==1?1:fields;
        for(int j=0;j<count;++j){
            long long index=(long long)row*count+j;
            #if DIRECT_PACKET
            index=order[offset+index];
            #endif
            out[index]=sum[j];
        }
    }
}
"""


@lru_cache(maxsize=16)
def _trace_kernel(device,direct=False):
    import cupy as cp
    return cp.RawKernel(_SOURCE,'trace',options=('--fmad=false',f'-DDIRECT_PACKET={int(direct)}'))


class LocalTrace:
    def __init__(self,w,kind,section,part,normals):
        self.kind=kind;self.count=section.stop-section.start
        self.fields=(5,1,3)[kind];self.gamma=w.wall_model.config.gamma
        if not self.count:return
        self.width=part['width']
        self.axes=tuple(w.cp.ascontiguousarray(v[section]) for v in (*part['indices'],*part['weights']))
        self.normals=w.cp.asarray(normals, dtype=w.cp.float64, order="C")
        self.bounds=tuple(np.int32(lo) for lo,hi in w.layout.bounds)+tuple(np.int32(hi-lo) for lo,hi in w.layout.bounds)

    def evaluate(self,q,bad,*,packet=None,order=None,offset=0):
        direct=packet is not None
        out=packet if direct else q.new_empty((self.count,self.fields))
        if self.count:
            _trace_kernel(q.device.index,direct)(((self.count+7)//8,),(256,),
                (np.int32(self.count),np.int32(self.kind),np.int32(self.width),*self.axes,self.normals,
                 np.uint64(q.data_ptr()),np.uint64(out.data_ptr()),*self.bounds,*map(np.int64,q.stride()),
                 np.float64(self.gamma),bad,*((np.uint64(order.data_ptr()),np.int64(offset)) if direct else ())))
        return out


def local_traces(w,markers,time):
    # A material ID may contribute to several roles or several surface owners.
    # Its rigid pose is unique. The exact GPU weights still use each role's
    # offset point and are validated together on the same uniform plateau.
    counts=[len(v) for v in markers]
    offsets=np.cumsum([0,*counts])
    slices=[slice(int(a),int(b)) for a,b in zip(offsets,offsets[1:])]
    if not offsets[-1]:return [LocalTrace(w,k,sl,None,None) for k,sl in enumerate(slices)]
    if os.getenv("PCC_WALL_TRACE_DEVICE_POSE")=="1":
        from .wall_model import EquilibriumWallModel
        if type(w.wall_model) is EquilibriumWallModel:
            from .ib_rigid_device import DeviceRigidPose
            if getattr(w,"_trace_material",None) is None:
                labels=w.mesh.wall_marker_ids
                groups=[(np.flatnonzero(labels==i),*motion) for i,motion in enumerate(w.motion)]
                w._trace_material=DeviceRigidPose(w.cp,w.mesh.wall_points,w.mesh.wall_normals,groups)
            indices=w.cp.from_dlpack(torch.cat(markers))
            targets,normals,_=w._trace_material.evaluate(time,w.spacing,w.wall_model.height,w.wall_model.stress_offset,
                                                         markers=indices,ends=offsets[1:3])
            part=wall_axis_part(w.cp,targets,w.axes,w.spacing)
            return [LocalTrace(w,k,sl,part,normals[sl]) for k,sl in enumerate(slices)]
    labels,inverse=np.unique(torch.cat(markers).cpu().numpy(),return_inverse=True)
    body=w.mesh.wall_marker_ids[labels]
    groups=[(np.flatnonzero(body==i),*m) for i,m in enumerate(w.motion)]
    points,normals,_=body_group_pose(w.mesh.wall_points[labels],w.mesh.wall_normals[labels],groups,time)
    targets=[];local_normals=[]
    for k,sl in enumerate(slices):
        ix=inverse[sl];p=points[ix];n=normals[ix]
        if k==0:p=w.wall_model.probe_points(p,n)
        if k==2:p=w.wall_model.stress_points(p,n,(1.5*(np.abs(n)@w.spacing))[:,None])
        targets.append(p);local_normals.append(n)
    part=wall_axis_part(w.cp,np.concatenate(targets),w.axes,w.spacing)
    return [LocalTrace(w,k,sl,part,local_normals[k]) for k,sl in enumerate(slices)]


def _counts(peers,rank,world):
    send=[0]*world;receive=[0]*world
    send[rank]=peers.self_source.stop-peers.self_source.start
    receive[rank]=peers.self_target.stop-peers.self_target.start
    for peer,a,b in peers.packets:
        j=peer if peers.group is None else dist.get_group_rank(peers.group,peer);send[j]=a.stop-a.start if a else 0;receive[j]=b.stop-b.start if b else 0
    return send,receive


@lru_cache(maxsize=16)
def _order_kernel(device):
    import cupy as cp
    return cp.RawKernel(r"""
    extern "C" __global__ void fill(const long long* ranges,long long* order,long long* inverse) {
        const long long* r=ranges+3LL*blockIdx.x;
        for(long long i=threadIdx.x;i<r[2];i+=blockDim.x) {
            order[r[0]+i]=r[1]+i;
            inverse[r[1]+i]=r[0]+i;
        }
    }""","fill")


def _packet_segments(counts,offsets,base):
    # Bound each CTA to 4,096 words so a large one-peer payload still uses many SMs.
    chunks=[];written=0
    for peer,role in np.argwhere(counts.T):
        length=int(counts[role,peer])
        source=int(base[role]+offsets[role,peer])
        for begin in range(0,length,4096):
            chunks.append((written+begin,source+begin,min(4096,length-begin)))
        written+=length
    return np.asarray(chunks,dtype=np.int64).reshape(-1,3)


class PacketOrder:
    """Reorder shape-known role arrays into one contiguous packet per peer."""
    def __init__(self,counts,device):
        self.widths=[int(v) for v in counts.sum(axis=1)]
        offsets=np.concatenate((np.zeros((len(counts),1),int),counts.cumsum(axis=1)),axis=1)
        base=np.cumsum([0,*self.widths[:-1]])
        if torch.device(device).type=="cuda" and os.getenv("PCC_WALL_TRACE_PACKET_INDEX")=="1":
            import cupy as cp
            chunks=_packet_segments(counts,offsets,base)
            self.order=torch.empty(sum(self.widths),dtype=torch.int64,device=device)
            self.inverse=torch.empty_like(self.order)
            if len(chunks):
                with cp.cuda.Device(self.order.device.index), cp.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream):
                    metadata=cp.asarray(chunks)
                    _order_kernel(self.order.device.index)((len(chunks),),(256,),(
                        metadata,np.uint64(self.order.data_ptr()),np.uint64(self.inverse.data_ptr())))
        else:
            ranges=[torch.arange(base[i]+offsets[i,r],base[i]+offsets[i,r+1],device=device)
                    for r in range(counts.shape[1]) for i in range(len(counts)) if counts[i,r]]
            self.order=torch.cat(ranges) if ranges else torch.empty(0,dtype=torch.int64,device=device)
            self.inverse=torch.empty_like(self.order)
            self.inverse.scatter_(0,self.order,torch.arange(self.order.numel(),device=device))
        self.counts=counts.sum(axis=0).tolist()

    def pack(self,arrays):
        return torch.cat([a.reshape(-1) for a in arrays])[self.order]

    def unpack(self,packet):
        return packet[self.inverse].split(self.widths)


@lru_cache(maxsize=16)
def _reduce_received_kernel(device):
    import cupy as cp
    return cp.RawKernel(r"""
    extern "C" __global__ void reduce_received(
        const double* packet, const long long* inverse, int rows, long long writes,
        long long normal_start, long long stress_start,
        const int* ip0, const int* col0, const int* ip1, const int* col1,
        const int* ip2, const int* col2, double* rho, double* probe,
        double* normal, double* stress) {
        const long long row=(long long)blockIdx.x*blockDim.x+threadIdx.x;
        const int role=blockIdx.y;
        if (role==3) {
            if (row<writes) rho[row]=packet[inverse[row]];
            return;
        }
        if (row>=rows) return;
        const int* ptr=role==0 ? ip0 : (role==1 ? ip1 : ip2);
        const int* cols=role==0 ? col0 : (role==1 ? col1 : col2);
        double* out=role==0 ? probe : (role==1 ? normal : stress);
        const long long base=role==0 ? writes : (role==1 ? normal_start : stress_start);
        const int width=role==0 ? 5 : (role==1 ? 1 : 3);
        double sum[5]={};
        for (int j=ptr[row];j<ptr[row+1];++j) {
            const long long start=base+(long long)width*cols[j];
            for (int c=0;c<width;++c) sum[c]+=packet[inverse[start+c]];
        }
        for (int c=0;c<width;++c) out[row*width+c]=sum[c];
    }""","reduce_received")


def _received_fields(cp,order,merge,packet):
    """Accumulate the unit-weight CSR contributions from the rank-major wire packet."""
    if (os.getenv("PCC_WALL_TRACE_ROW_SUM")!="1" or
            any(m.indptr.dtype!=np.int32 or m.indices.dtype!=np.int32 for m in merge)):
        rho,*traces=(cp.from_dlpack(v) for v in order.unpack(packet))
        return (rho,*(m@v.reshape(-1,width) for m,v,width in zip(merge,traces,(5,1,3))))
    rows=merge[0].shape[0]
    writes,probe_words,normal_words,_=order.widths
    outputs=(cp.empty(writes,cp.float64),*(cp.empty((rows,width),cp.float64) for width in (5,1,3)))
    count=max(rows,writes)
    if count:
        _reduce_received_kernel(cp.cuda.Device().id)(((count+127)//128,4),(128,),(
            cp.from_dlpack(packet),cp.from_dlpack(order.inverse),np.int32(rows),np.int64(writes),
            np.int64(writes+probe_words),np.int64(writes+probe_words+normal_words),
            *(a for m in merge for a in (m.indptr,m.indices)),*outputs))
    return outputs



def support_keys(layout, boxes, span=3):
    """Exact (volume owner, material row) hits of three separable delta supports."""
    ends = [torch.bucketize(boxes[:,2*j:2*j+2].contiguous(),
                           boxes.new_tensor(layout.cuts(j)[1:-1]), right=True)
            for j in range(3)]
    rows = torch.arange(len(boxes),device=boxes.device)
    # wall_axis_part has four successive candidate indices. Positive weights
    # form a closed integer interval on each axis, including truncated endpoints.
    offsets = [range(min(layout.partitions[j],1+ceil(span/min(np.diff(layout.cuts(j))))))
               for j in range(3)]
    keys = []
    for offset in product(*offsets):
        parts = [axis[:,0]+delta for axis,delta in zip(ends,offset)]
        if any(offset):
            valid = torch.ones_like(rows,dtype=torch.bool)
            for j,delta in enumerate(offset):
                if delta:valid &= parts[j]<=ends[j][:,1]
            take = torch.nonzero(valid,as_tuple=True)[0]
            peers = layout.rank_at(tuple(part[take] for part in parts))
        else:
            take = rows
            peers = layout.rank_at(tuple(parts))
        keys.append((peers<<32)|take)
    return torch.sort(torch.cat(keys)).values


@dataclass
class MaterialQueries:
    send: object
    receive: object
    markers: object
    merge: object
    item_size: int
    boxes: object
    rows: object = None
    owner_single: object = None
    volume_single: object = None


def _outer_trace_boxes(w,p,margin):
    """Build a conservative candidate and verify every actual support endpoint."""
    if p is None:
        return ()
    from .wall_route_envelope import _kernels
    from .ib_normal_envelope import NormalGraphEnvelope
    cp=w.cp
    n=len(w.marker_indices)
    if n>np.iinfo(np.int32).max//3:
        return None
    targets=p.envelope_targets
    stacked=targets.reshape(-1,3) if hasattr(targets,"__cuda_array_interface__") else np.concatenate(targets)
    xyz=cp.asarray(stacked,dtype=cp.float64,order="C")
    shape=tuple(map(len,w.axes))
    bounds=cp.empty((3*n,6),cp.int32)
    limits=cp.asarray([v for size in shape for v in (size,-1)],dtype=cp.int32)
    find,_,_=_kernels(cp.cuda.Device().id)
    find(((3*n+255)//256,),(256,),(np.int32(3*n),xyz,*(cp.asarray(a,dtype=cp.float64,order="C") for a in w.axes),
         *map(np.int32,shape),*map(np.float64,w.spacing),np.float64(margin),bounds,limits))
    if NormalGraphEnvelope.contains(cp,bounds,cp.concatenate(p.trace_boxes)):
        return bounds
    return None


def _covered_trace_boxes(w,p,cache):
    if cache is None or cache.boxes is None:
        return False
    if p is None:
        return len(cache.boxes)==0
    from .ib_normal_envelope import NormalGraphEnvelope
    return (len(cache.boxes)==3*len(w.marker_indices) and
            NormalGraphEnvelope.contains(w.cp,cache.boxes,w.cp.concatenate(p.trace_boxes)))


def _material_queries(w,p,ids,control,checked,margin):
    from .brick_wall import _exchange
    import cupyx.scipy.sparse as cs
    cp=w.cp
    def material_requests():
        outer=_outer_trace_boxes(w,p,margin) if margin else None
        result=[];counts=[]
        for role,axis in enumerate((1,0,2)):
            if p is None:
                keys=ids[:0]
            elif outer is not None:
                keys=support_keys(w.layout,torch.from_dlpack(outer.reshape(3,-1,6)[axis]),3+ceil(2*margin))
            elif getattr(p,'trace_boxes',None) is not None:
                keys=support_keys(w.layout,torch.from_dlpack(p.trace_boxes[axis]))
            else:
                idx,mat=((p.probe,p.probe_I) if role==0 else (p.normal,p.helper.I) if role==1
                         else (p.stress,p.stress_IT.T.tocsr()))
                cells=w.layout.owners(ids[torch.from_dlpack(idx)])
                nr=mat.shape[0]
                rows=torch.repeat_interleave(torch.arange(nr,device=ids.device),torch.from_dlpack(cp.diff(mat.indptr)),
                                             output_size=mat.nnz)
                keys=torch.unique((cells[torch.from_dlpack(mat.indices)]<<32)|rows)
            result.append(keys&0xffffffff)
            counts.append(torch.bincount(keys>>32,minlength=w.world))
        return result,torch.stack(counts,dim=1),outer
    local_rows,send,outer=checked(material_requests,'wall trace geometry')
    if control is None:
        recv=torch.empty_like(send)
        dist.all_to_all_single(recv,send,group=w.group)
        counts=torch.stack((send,recv)).tolist()
    else:
        counts=control.counts(send)
    tx,rx=(np.asarray(v,dtype=int).T for v in counts)
    tx_query=PacketOrder(tx,ids.device);rx_query=PacketOrder(rx,ids.device)
    marker_ids=torch.as_tensor(w.marker_indices,device=ids.device)
    check_here=os.getenv("PCC_WALL_TRACE_LOCAL_VERIFY")=="1"
    owner_single=volume_single=None
    if check_here:
        from .wall_trace_post import query_markers
        query,owner_single=query_markers(local_rows,marker_ids,len(w.marker_indices))
    else:
        query=[marker_ids[row] for row in local_rows]
    requests=tx_query.pack(query)
    if len(w.mesh.wall_points)<=2**31:
        requests=requests.to(torch.int32)
    if control is None:
        packet=_exchange(requests,tx_query.counts,rx_query.counts,w.group)
    else:
        packet=_exchange(requests.cpu(),tx_query.counts,rx_query.counts,control.group).to(ids.device)
    received=list(rx_query.unpack(packet))
    if check_here:
        volume_single=received[1]<0
        received[1]=torch.where(volume_single,~received[1],received[1])
    merge=[]
    nr=len(w.marker_indices)
    for rows in local_rows:
        r=cp.from_dlpack(rows)
        merge.append(cs.csr_matrix((cp.ones(len(r)),(r,cp.arange(len(r)))),shape=(nr,len(r))) if nr else None)
    return MaterialQueries(tx,rx,received,merge,requests.element_size(),outer,local_rows,owner_single,volume_single)


class TracePlan:
    def __init__(self,w,p,route,time,control=None):
        from .brick_wall import _PeerExchange
        self.route=route;ids=route.global_cells
        checked=w._checked if control is None else lambda fn,name:control.checked(fn,name)[0]
        margin=getattr(w,"_trace_material_margin",0.)
        reused=False
        if margin:
            # The background builder and foreground have independent communicators
            # and CUDA streams. Their cache lifetimes follow the surface assignment.
            slot=control is not None
            cache=w._trace_query_schedules.get(slot)
            ok=checked(lambda:_covered_trace_boxes(w,p,cache),"wall trace membership")
            vote=torch.tensor(int(ok),device="cpu" if control else ids.device,dtype=torch.int32)
            dist.all_reduce(vote,op=dist.ReduceOp.MIN,group=control.group if control else w.group)
            reused=bool(vote.item())
        if not reused:
            cache=_material_queries(w,p,ids,control,checked,margin)
            if margin:
                w._trace_query_schedules[slot]=cache
        if margin:
            w.trace_query_reuses+=int(reused)
            w.trace_query_builds+=int(not reused)
        tx,rx=cache.send,cache.receive
        self.volume=checked(lambda:local_traces(w,cache.markers,time),'wall trace volume support')
        self.merge=cache.merge
        self.setup_counted=False
        write_send,write_recv=_counts(route.return_peers,w.rank,w.world)
        channels=np.array([5,1,3])[:,None]
        self.pack=PacketOrder(np.vstack((write_recv,rx*channels)),ids.device)
        self.unpack=PacketOrder(np.vstack((write_send,tx*channels)),ids.device)
        self.forward=_PeerExchange(self.pack.counts,self.unpack.counts,w.rank,w.group)
        self.post=_PeerExchange(rx[1].tolist(),tx[1].tolist(),w.rank,w.group)
        remote=np.array([crosses_host(w.layout,i) for i in range(w.world)])
        self.setup_bytes=0 if reused else int(np.sum(tx[:,remote])*cache.item_size)
        self.read_bytes=int(np.sum(np.asarray(self.pack.counts)[remote])*8)
        self.post_bytes=int(np.sum(rx[1,remote])*8)
        self.cell_return_bytes=int(np.sum(np.asarray(write_send)[remote])*24)
        self.return_bytes=self.cell_return_bytes
        self.material_return=None
        mode=os.getenv("PCC_WALL_TRACE_MATERIAL_RETURN")
        if mode in ("1","remote","ordered","remote-ordered"):
            from .wall_material_return import MaterialReturn,RemoteMaterialReturn
            from .wall_material_ordered import OrderedMaterialReturn,OrderedRemoteMaterialReturn
            factory={"1":MaterialReturn,"remote":RemoteMaterialReturn,"ordered":OrderedMaterialReturn,
                     "remote-ordered":OrderedRemoteMaterialReturn}[mode]
            self.material_return=checked(lambda:factory(w,route,self.volume,cache),
                                         "wall material return plan")
            self.return_bytes=int(np.sum(np.asarray(self.material_return.tx.counts)[remote])*8)

        self.local_post=None
        if cache.owner_single is not None:
            from .wall_trace_post import LocalPostCheck
            self.local_post=checked(lambda:LocalPostCheck(w,p,cache,route,self.material_return,remote),
                                    "wall singleton post plan")
            self.post_bytes=self.local_post.post_bytes
            self.return_bytes+=self.local_post.piggyback_bytes

    def partials(self,w,q):
        bad=w.cp.zeros(1,w.cp.int32)
        fields=[v.evaluate(q,bad) for v in self.volume]
        if bool(bad[0]):raise FloatingPointError('Nonphysical wall trace predictor')
        return [q[(0,*self.route.write_indices)],*fields]

    def pack_partials(self,w,q):
        if os.getenv("PCC_WALL_TRACE_DIRECT_PACKET")!="1":
            return self.pack.pack(self.partials(w,q))
        bad=w.cp.zeros(1,w.cp.int32)
        packet=q.new_empty(sum(self.pack.widths))
        offset=self.pack.widths[0]
        if offset:
            packet[self.pack.inverse[:offset]]=q[(0,*self.route.write_indices)]
        for trace in self.volume:
            trace.evaluate(q,bad,packet=packet,order=self.pack.inverse,offset=offset)
            offset+=trace.count*trace.fields
        if bool(bad[0]):
            raise FloatingPointError("Nonphysical wall trace predictor")
        return packet

    def accumulate(self,i,v,fields):
        return self.merge[i]@v.reshape(-1,fields)

    def solve(self,w,p,packet,dt,time,weight):
        from .wall_reductions import reductions
        cp=w.cp
        sums=cp.zeros(23+6*len(w.body_names),cp.float64)
        mx=cp.zeros(5,cp.float64);mn=cp.asarray([cp.inf])
        if p is None:
            empty=packet.new_empty(0) if self.material_return is not None else packet.new_empty((0,3))
            return empty,sums,mx,mn,None,None
        rho0,probe,norm,stress=_received_fields(cp,self.unpack,self.merge,packet)
        rho=cp.zeros(len(self.route.global_cells),cp.float64)
        rho[cp.from_dlpack(self.route.write_order)]=rho0
        if not bool(cp.all(cp.isfinite(rho0)&(rho0>0))):raise FloatingPointError('Nonphysical wall trace density')
        probe=torch.from_dlpack(probe)
        n=p.helper.gpu_normals
        tau,tangent,ut,yp,speed=w._shear(probe[:,0],probe[:,1:4],probe[:,4],torch.from_dlpack(n),torch.from_dlpack(p.velocity))
        shear=cp.from_dlpack(-(tau*w.areas*(dt*weight))[:,None]*tangent)
        gs=p.stress_IT@shear
        delta=cp.zeros((len(rho),3),cp.float64);delta[p.stress]=gs/w.volume
        rn=rho[p.normal]
        initial=norm[:,0]
        trace=initial+cp.sum(p.I.apply(delta[p.normal]/rn[:,None])*n,axis=1)
        rhs=cp.sum(n*p.velocity,axis=1)-trace
        history=w.normal_guess_history
        guess=None if history is None else history.candidate(time)
        while True:
            try:lam,res,it=p.helper.solve(rhs,rn,device_output=True,initial_guess=guess)
            except RuntimeError as exc:
                if guess is None or not str(exc).startswith(('Root exact PCG','Root original-operator PCG residual')):raise
                history.cold_retries+=1;guess=None
                continue
            point=lam[:,None]*n
            dm=p.IT.apply(point)
            slip=float(cp.max(cp.abs(trace+cp.sum(n*p.I.apply(dm/rn[:,None]),axis=1)-cp.sum(p.velocity*n,axis=1))))
            if np.isfinite(slip) and slip<=w.tolerance and res<=w.tolerance:break
            if guess is None:raise FloatingPointError('Wall trace original-operator check failed')
            history.cold_retries+=1;guess=None
        delta[p.normal]+=dm
        de=.5*cp.sum(dm*dm,axis=1)/rn
        des=.5*cp.sum(gs*gs,axis=1)/(rho[p.stress]*w.volume*w.volume)
        forces=reductions(w,p,time,dt,point,shear,gs,dm,rn,de,des,ut,tau,yp,speed,slip,res,it,sums,mx,mn)
        sums[12]+=w.volume*cp.dot(lam,trace)/dt
        sums[15]+=cp.sum(shear*stress)/dt
        payload=(self.material_return.pack(lam,shear,torch.from_dlpack(delta)) if self.material_return is not None
                 else torch.from_dlpack(delta))
        return payload,sums,mx,mn,forces,lam


def apply_traces(w,q,p,route,dt,time,weight,mark=None):
    cp=w.cp
    if not hasattr(route,'volume_traces'):
        route.volume_traces=TracePlan(w,p,route,time)
    plan=route.volume_traces
    if not plan.setup_counted:
        w.nic_bytes['trace_setup']+=plan.setup_bytes
        plan.setup_counted=True
    if mark:mark()
    pipeline = os.getenv("PCC_WALL_TRACE_PIPELINE") == "1"
    error = None
    if pipeline:
        try:
            packet=plan.pack_partials(w,q)
        except Exception as exc:
            error=f"trace predictor: {type(exc).__name__}: {exc}"
            packet=q.new_zeros(sum(plan.pack.widths))
    else:
        packet=w._checked(lambda:plan.pack_partials(w,q),'wall volume trace predictor')
    if mark:mark()
    received=plan.forward(packet)
    if mark:mark()
    if pipeline:
        try:
            delta,sums,maxima,minimum,forces,lam=plan.solve(w,p,received,dt,time,weight)
        except Exception as exc:
            error=error or f"trace correction: {type(exc).__name__}: {exc}"
            delta=(q.new_zeros(sum(plan.material_return.tx.counts)) if plan.material_return is not None
                   else q.new_zeros((len(route.global_cells),3)))
            sums=cp.zeros(23+6*len(w.body_names),cp.float64)
            maxima,minimum=cp.zeros(5,cp.float64),cp.asarray([cp.inf])
            forces=lam=None
    else:
        delta,sums,maxima,minimum,forces,lam=w._checked(lambda:plan.solve(w,p,received,dt,time,weight),'wall trace correction')
    if mark:mark()
    bad=cp.zeros(1,cp.int32)
    targets=None
    if plan.local_post is not None:
        tx=delta if plan.material_return is not None else delta[route.write_order]
        received,targets=plan.local_post.return_values(tx)
        changes=(plan.material_return.apply_payload(received,bad) if plan.material_return is not None
                 else received.reshape(-1,3))
    else:
        changes=(plan.material_return.receive_and_spread(delta,bad) if plan.material_return is not None
                 else route.return_peers(delta[route.write_order]))
    if mark:mark()
    # The native Cartesian step supplies a private RK register. A global failure
    # below aborts that register exactly as a failed original stage validation.
    index=route.write_indices
    if w._flow_proof is not None:
        w._flow_proof.before_write(index)
    fused_scatter=os.getenv("PCC_WALL_TRACE_SCATTER")=="1"
    if fused_scatter:
        from .wall_momentum_return import scatter_momentum
        scatter_momentum(q,index,changes,invalid_energy=bad)
    elif len(changes):
        old=q[(slice(1,4),*index)].T
        new=old+changes
        e=q[(4,*index)]+((new-old)*(.5*new+.5*old)).sum(dim=1)/q[(0,*index)]
        q[(slice(1,4),*index)]=new.T;q[(4,*index)]=e
    if mark:mark()
    local=plan.volume[1].evaluate(q,bad)
    post=plan.local_post.post(local,targets) if plan.local_post is not None else plan.post(local)
    if mark:mark()
    def verify():
        if bool(bad[0]):raise FloatingPointError('Invalid corrected wall velocity or energy')
        if plan.local_post is not None:
            slip=plan.local_post.slip(*post)
        elif p is not None:
            normal=plan.accumulate(1,cp.from_dlpack(post),1)[:,0]
            slip=float(cp.max(cp.abs(normal-cp.sum(p.velocity*p.helper.gpu_normals,axis=1))))
        if p is not None or plan.local_post is not None:
            if not np.isfinite(slip) or slip>w.tolerance:raise FloatingPointError(f'Corrected wall-normal slip {slip}')
            maxima[0]=slip
        if not fused_scatter and len(changes) and not bool(q[(4,*index)].isfinite().all()):raise FloatingPointError('Nonfinite corrected wall energy')
    if pipeline:
        try:
            verify()
        except Exception as exc:
            error=error or f"trace post-projection: {type(exc).__name__}: {exc}"
    else:
        w._checked(verify,'wall trace post-projection')
    if mark:mark()
    st,mt,nt=[torch.from_dlpack(a) for a in (sums,maxima,minimum)]
    extrema=torch.cat((mt,-nt,mt.new_tensor([float(error is not None)]))) if pipeline else torch.cat((mt,-nt))
    sw=w._begin_wall_sum(st)
    for key,cost in (('trace_read',plan.read_bytes),('trace_return',plan.return_bytes),('trace_verify',plan.post_bytes)):
        w.nic_bytes[key]+=cost
    if plan.local_post is not None:
        for key,count in (("singleton_normal_checks",plan.local_post.single_local),
                          ("post_stages_without_peers",int(plan.local_post.local_post_no_peer)),
                          ("normal_target_piggyback",plan.local_post.piggyback_bytes)):
            w.nic_bytes[key]=w.nic_bytes.get(key,0)+count
    if plan.material_return is not None:
        w.nic_bytes['material_return_stages']=w.nic_bytes.get('material_return_stages',0)+1
        selected=getattr(plan.material_return,"material_links",None)
        if selected is not None:
            w.nic_bytes['material_remote_packets']=w.nic_bytes.get('material_remote_packets',0)+selected
        w.nic_bytes['material_return_cell_equivalent']=w.nic_bytes.get('material_return_cell_equivalent',0)+plan.cell_return_bytes
    if pipeline and w._defer_stage_verdict:
        if w._pending_stage_verdict is not None:
            raise RuntimeError("A wall stage still has an outstanding validation")
        diagnostic={}
        w._pending_stage_verdict=(st,extrema,sw,error,forces,route.nic_rows,diagnostic)
        if lam is not None and w.normal_guess_history is not None:
            w.normal_guess_history.append(lam,p.helper.last_info,time)
        return diagnostic
    data=w._collect_wall_diagnostics(st,extrema,sw)
    if pipeline:
        if data[-1]:w._raise_collective_error("wall volume trace projection",error)
        data=data[:-1]
    data[-1]=-data[-1]
    if lam is not None and w.normal_guess_history is not None:w.normal_guess_history.append(lam,p.helper.last_info,time)
    return w._finish_projection(data,len(sums),forces,route.nic_rows)
