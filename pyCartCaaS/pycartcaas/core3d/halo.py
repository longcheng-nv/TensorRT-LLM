"""Owned z slabs and nearest-neighbour halos; no global volume collective."""
from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.distributed as dist


@dataclass(frozen=True)
class SlabLayout:
    global_nz: int
    ny: int
    nx: int
    rank: int
    world_size: int
    halo_width: int = 6
    device: str = 'cpu'
    # Optional explicit decomposition: world_size+1 increasing plane boundaries from 0 to
    # global_nz (e.g. a smaller slab for the IB root rank). None = the equal split.
    z_bounds: tuple | None = None

    def __post_init__(self):
        if self.world_size<1 or not 0<=self.rank<self.world_size:
            raise ValueError('Invalid process rank/world size')
        if self.halo_width<6:
            raise ValueError('Three-dimensional viscous DRP needs at least six q halo planes')
        if self.z_bounds is None:
            if self.global_nz//self.world_size<self.halo_width:
                raise ValueError('Every z slab must own at least halo_width cells; use fewer ranks or refine z')
        else:
            bounds=tuple(int(b) for b in self.z_bounds)
            if len(bounds)!=self.world_size+1 or bounds[0]!=0 or bounds[-1]!=self.global_nz:
                raise ValueError('z_bounds must hold world_size+1 plane boundaries from 0 to global_nz')
            if any(b-a<self.halo_width for a,b in zip(bounds[:-1],bounds[1:])):
                raise ValueError('Every z slab must own at least halo_width cells')
            object.__setattr__(self,'z_bounds',bounds)

    @property
    def z_start(self):
        if self.z_bounds is not None:return self.z_bounds[self.rank]
        width,remainder=divmod(self.global_nz,self.world_size)
        return self.rank*width+min(self.rank,remainder)

    @property
    def z_stop(self):
        if self.z_bounds is not None:return self.z_bounds[self.rank+1]
        width,remainder=divmod(self.global_nz,self.world_size)
        return self.z_start+width+(self.rank<remainder)

    @property
    def local_nz(self):return self.z_stop-self.z_start
    @property
    def min_local_nz(self):
        """Smallest owned slab of the whole decomposition (identical on every rank)."""
        if self.z_bounds is not None:
            return min(b-a for a,b in zip(self.z_bounds[:-1],self.z_bounds[1:]))
        return self.global_nz//self.world_size
    @property
    def owned_z_start(self):return self.z_start
    @property
    def owned_z_stop(self):return self.z_stop
    @property
    def owned_slice(self):return slice(self.halo_width,self.halo_width+self.local_nz)
    @property
    def owned_shape(self):return (5,self.local_nz,self.ny,self.nx)
    @property
    def padded_shape(self):return (5,self.local_nz+2*self.halo_width,self.ny,self.nx)


def _halo_mode():
    """Halo transport: 'packed2' (default, original), 'packed1' or 'component' (PCC_HALO_MODE)."""
    import os
    mode=os.environ.get('PCC_HALO_MODE','packed2')
    if mode not in ('packed2','packed1','component'):raise ValueError('PCC_HALO_MODE must be packed2, packed1 or component')
    return mode


def _copy_owned(out,owned_slice,q):
    """out[:,owned_slice] = q.  PCC_HALO_OWNED_COPY=components: five contiguous per-component copies
    (cudaMemcpyAsync each) instead of one strided copy of the (5,n,ny,nx) view, which TensorIterator
    splits into element-wise kernels once the padded buffer exceeds 32-bit indexing.  Same bytes."""
    import os
    mode=os.environ.get('PCC_HALO_OWNED_COPY','strided')
    if mode not in ('strided','components'):raise ValueError('PCC_HALO_OWNED_COPY must be strided or components')
    target=out[:,owned_slice]
    if mode=='components' and q.is_contiguous() and all(target[c].is_contiguous() for c in range(q.shape[0])):
        for c in range(q.shape[0]):target[c].copy_(q[c])
    else:target.copy_(q)


def _global_peer(group,rank):
    return rank if group is None else dist.get_global_rank(group,rank)


class HaloExchange:
    """One pending exchange. Finish/close it before reusing its workspace.

    Both ordered rounds are posted before returning. Independent face buffers
    preserve FIFO matching when two periodic neighbours are the same peer.
    The handle owns the source and requests until completion. A context manager
    drains posted work even when the intervening local computation raises.
    """
    def __init__(self,workspace,q):
        self.workspace=workspace
        self._source=q
        self.requests=[]
        self.copies=[]
        self.finished=False
        self._error=None
        self._begin_stream=None

    def finish(self):
        w=self.workspace
        if self.finished:
            if self._error is not None:raise self._error
            return w.out
        stream=None
        if self._source.is_cuda:
            stream=torch.cuda.current_stream(self._source.device)
            if stream!=self._begin_stream:stream.wait_event(w._ready_event)
        for request in self.requests:
            try:
                if request.wait() is False:raise RuntimeError('Halo request did not complete')
            except BaseException as error:
                if self._error is None or not isinstance(error,Exception):self._error=error
        try:
            if self._error is None:
                for target,receive in self.copies:target.copy_(receive)
        except BaseException as error:
            if self._error is None or not isinstance(error,Exception):self._error=error
        finally:
            if stream is not None:
                # These buffers may have been allocated on a different caller
                # stream. Their reuse/free must follow this finish's copies.
                for tensor in [w.out,*w.sends,*w.receives]:
                    if tensor is not None:tensor.record_stream(stream)
                if w._reuse_event is None:w._reuse_event=torch.cuda.Event(enable_timing=False)
                w._reuse_event.record(stream)
                w._last_finish_stream=stream
            self.finished=True
            self._source=None
            w._active=None
            if self._error is not None:w._poisoned=self._error
        if self._error is not None:raise self._error
        return w.out

    close=finish

    def __enter__(self):return self

    def __exit__(self,kind,error,traceback):
        try:self.finish()
        except BaseException as cleanup_error:
            if error is None or not isinstance(cleanup_error,Exception):raise
            if hasattr(error,'add_note'):error.add_note(f'Halo cleanup also failed: {cleanup_error}')
        if self._error is None:self.workspace.record_output_use()
        return False


class HaloWorkspace:
    """Reusable local padded q and per-neighbour send/receive buffers.

    Interior ranks allocate four faces, physical edge ranks only two. No
    global-volume allocation or auxiliary PML exchange is performed. Pending
    handles must be finished/closed; re-entry and reuse after transport failure
    are rejected rather than silently sharing buffers or falling back.
    """
    def __init__(self,q,layout,*,out=None):
        if not isinstance(q,torch.Tensor):
            raise ValueError('Halo exchange requires a Torch owned-state tensor')
        if tuple(q.shape)!=layout.owned_shape or not q.is_contiguous():
            raise ValueError('Halo exchange requires contiguous owned q[5,nlocal,ny,nx]')
        self.layout=layout
        self.dtype=q.dtype;self.device=q.device
        self.out=q.new_empty(layout.padded_shape) if out is None else out
        self.sends=[None,None];self.receives=[None,None]
        self._active=None;self._poisoned=None
        self._ready_event=None;self._reuse_event=None;self._last_finish_stream=None
        self._validate(q,None,False,require_reference=False)

    @property
    def staging_nbytes(self):
        return sum(v.numel()*v.element_size() for v in (*self.sends,*self.receives) if v is not None)

    @property
    def output_nbytes(self):return self.out.numel()*self.out.element_size()

    def _validate(self,q,reference,periodic,*,require_reference=True):
        l=self.layout
        if not isinstance(q,torch.Tensor) or tuple(q.shape)!=l.owned_shape or not q.is_contiguous():
            raise ValueError('Halo exchange requires contiguous owned q[5,nlocal,ny,nx]')
        if q.dtype!=self.dtype or q.device!=self.device:
            raise ValueError('Halo workspace dtype/device differs from owned q')
        declared=torch.device(l.device)
        if declared.type!=q.device.type or (declared.type!='cpu' and declared.index is not None and declared.index!=q.device.index):
            raise ValueError('Slab layout device differs from owned q')
        if tuple(self.out.shape)!=l.padded_shape:raise ValueError('Incorrect padded buffer shape')
        if self.out.dtype!=q.dtype or self.out.device!=q.device:
            raise ValueError('Padded buffer dtype/device differs from owned q')
        if self.out.untyped_storage().data_ptr()==q.untyped_storage().data_ptr():
            raise ValueError('Padded workspace must not alias the owned q storage')
        physical=not periodic and (l.world_size==1 or l.rank in (0,l.world_size-1))
        if require_reference and physical and reference is None:
            raise ValueError('Nonperiodic halo requires farfield reference')
        if reference is not None:
            shape=(5,l.halo_width,l.ny,l.nx)
            if not isinstance(reference,torch.Tensor) or reference.dtype!=q.dtype or reference.device!=q.device:
                raise ValueError('Farfield reference dtype/device differs from owned q')
            try:valid=torch.broadcast_shapes(tuple(reference.shape),shape)==shape
            except RuntimeError:valid=False
            if not valid:raise ValueError('Farfield reference does not broadcast to a halo face')

    def begin(self,q,*,periodic=False,reference=None,group=None):
        if self._active is not None:raise RuntimeError('Halo workspace already has a pending exchange')
        if self._poisoned is not None:raise RuntimeError('Halo workspace is unusable after a failed exchange') from self._poisoned
        self._validate(q,reference,periodic)
        l=self.layout;g=l.halo_width
        stream=None
        if q.is_cuda:
            stream=torch.cuda.current_stream(q.device)
            if self._reuse_event is not None and stream!=self._last_finish_stream:stream.wait_event(self._reuse_event)
            q.record_stream(stream)
        handle=HaloExchange(self,q);self._active=handle;handle._begin_stream=stream
        try:
            mode=_halo_mode()
            if l.world_size==1:
                _copy_owned(self.out,l.owned_slice,q)
                self.out[:,:g].copy_(q[:,-g:] if periodic else reference)
                self.out[:,-g:].copy_(q[:,:g] if periodic else reference)
            elif mode=='packed2':
                # Original transport: owned copy, then two ordered rounds, each one NCCL group of a
                # packed (5,g,ny,nx) face (measured fastest on 8x H100 PCIe: 32 ms per exchange).
                _copy_owned(self.out,l.owned_slice,q)
                previous=(l.rank-1)%l.world_size if periodic or l.rank>0 else None
                following=(l.rank+1)%l.world_size if periodic or l.rank+1<l.world_size else None
                for index,(send_peer,recv_peer,source,target) in enumerate((
                    (previous,following,q[:,:g],self.out[:,-g:]),
                    (following,previous,q[:,-g:],self.out[:,:g]))):
                    operations=[]
                    if recv_peer is not None:
                        if self.receives[index] is None:self.receives[index]=q.new_empty((5,g,l.ny,l.nx))
                        receive=self.receives[index]
                        operations.append(dist.P2POp(dist.irecv,receive,_global_peer(group,recv_peer),group))
                        handle.copies.append((target,receive))
                    else:target.copy_(reference)
                    if send_peer is not None:
                        if self.sends[index] is None:self.sends[index]=q.new_empty((5,g,l.ny,l.nx))
                        self.sends[index].copy_(source)
                        operations.append(dist.P2POp(dist.isend,self.sends[index],_global_peer(group,send_peer),group))
                    if operations:handle.requests.extend(dist.batch_isend_irecv(operations))
            else:
                previous=(l.rank-1)%l.world_size if periodic or l.rank>0 else None
                following=(l.rank+1)%l.world_size if periodic or l.rank+1<l.world_size else None
                # Opt-in transports (PCC_HALO_MODE): one NCCL group per exchange posted before the
                # owned copy, with packed faces ('packed1') or per-component zero-staging messages
                # ('component', 3x slower than packed2 on 8x H100 PCIe). Posting order keeps FIFO
                # matching when the two neighbours are the same peer (two-rank periodic).
                operations=[]
                for index,(send_peer,recv_peer,source,target) in enumerate((
                    (previous,following,slice(0,g),slice(-g,None)),
                    (following,previous,slice(-g,None),slice(0,g)))):
                    if recv_peer is not None:
                        peer=_global_peer(group,recv_peer)
                        if mode=='component':
                            for c in range(5):
                                operations.append(dist.P2POp(dist.irecv,self.out[c,target],peer,group))
                        else:
                            if self.receives[index] is None:self.receives[index]=q.new_empty((5,g,l.ny,l.nx))
                            operations.append(dist.P2POp(dist.irecv,self.receives[index],peer,group))
                            handle.copies.append((self.out[:,target],self.receives[index]))
                    else:self.out[:,target].copy_(reference)
                    if send_peer is not None:
                        peer=_global_peer(group,send_peer)
                        if mode=='component':
                            for c in range(5):
                                operations.append(dist.P2POp(dist.isend,q[c,source],peer,group))
                        else:
                            if self.sends[index] is None:self.sends[index]=q.new_empty((5,g,l.ny,l.nx))
                            self.sends[index].copy_(q[:,source])
                            operations.append(dist.P2POp(dist.isend,self.sends[index],peer,group))
                if operations:handle.requests.extend(dist.batch_isend_irecv(operations))
                _copy_owned(self.out,l.owned_slice,q)
            if stream is not None:
                if self._ready_event is None:self._ready_event=torch.cuda.Event(enable_timing=False)
                self._ready_event.record(stream)
        except BaseException as error:
            handle._error=error
            try:handle.finish()
            except BaseException as cleanup_error:
                if not isinstance(cleanup_error,Exception) and isinstance(error,Exception):raise
            raise
        return handle

    def close(self):
        return self._active.finish() if self._active is not None else self.out

    def record_output_use(self):
        """Fence already enqueued consumers before a cross-stream buffer reuse.

        Context-managed exchanges call this on exit. Consumers outside that
        context can call it after enqueueing their operations on the caller's
        stream. It records an event, never synchronizes the CPU.
        """
        if self._active is not None:raise RuntimeError('Finish halo work before recording output consumers')
        if self.out.is_cuda:
            stream=torch.cuda.current_stream(self.out.device)
            if self._reuse_event is None:self._reuse_event=torch.cuda.Event(enable_timing=False)
            self._reuse_event.record(stream);self._last_finish_stream=stream


def begin_halo_exchange(q,layout,*,periodic=False,reference=None,group=None,out=None,workspace=None):
    """Post ordered halo work without waiting; use finish or a context manager."""
    if workspace is None:workspace=HaloWorkspace(q,layout,out=out)
    elif workspace.layout!=layout or (out is not None and workspace.out is not out):
        raise ValueError('Halo workspace layout/output differs from requested exchange')
    return workspace.begin(q,periodic=periodic,reference=reference,group=group)


def finish_halo_exchange(handle):return handle.finish()


def exchange_halos(q,layout,*,periodic=False,reference=None,group=None,out=None,workspace=None):
    """Backward-compatible completed exchange, optionally reusing its buffers."""
    return begin_halo_exchange(q,layout,periodic=periodic,reference=reference,
        group=group,out=out,workspace=workspace).finish()


def exchange_face_planes(q,layout,width,*,periodic=False,reference=None,group=None,lower=None,upper=None):
    """Receive ``width`` neighbour planes below/above the owned slab into (5,width,ny,nx) buffers.

    This rank sends its first/last ``width`` owned planes (one packed message per face; posting
    order as in HaloWorkspace.begin); a physical z face takes ``reference``. With the default
    'packed2' transport the two directions are two ordered NCCL groups (one group carrying both
    directions is 2.5-3x slower on 8x H100 PCIe); 'packed1'/'component' post one group.
    No padded copy of the owned state is made. Returns (lower, upper) after a stream-ordered wait.
    """
    l=layout;g=int(width)
    if not 1<=g<=l.local_nz:raise ValueError('face width must be within the owned slab')
    shape=(5,g,l.ny,l.nx)
    if lower is None:lower=q.new_empty(shape)
    if upper is None:upper=q.new_empty(shape)
    if tuple(lower.shape)!=shape or tuple(upper.shape)!=shape:raise ValueError('face buffers must be (5,width,ny,nx)')
    if l.world_size==1:
        lower.copy_(q[:,-g:] if periodic else reference.expand(shape))
        upper.copy_(q[:,:g] if periodic else reference.expand(shape))
        return lower,upper
    previous=(l.rank-1)%l.world_size if periodic or l.rank>0 else None
    following=(l.rank+1)%l.world_size if periodic or l.rank+1<l.world_size else None
    rounds=_halo_mode()=='packed2'
    operations=[];staging=[];requests=[]
    for send_peer,recv_peer,source,target in ((previous,following,slice(0,g),upper),
                                              (following,previous,slice(-g,None),lower)):
        if recv_peer is not None:
            operations.append(dist.P2POp(dist.irecv,target,_global_peer(group,recv_peer),group))
        else:target.copy_(reference.expand(shape))
        if send_peer is not None:
            # One packed message per face: per-component messages are ~3x slower over PCIe NCCL.
            packed=q[:,source].contiguous();staging.append(packed)
            operations.append(dist.P2POp(dist.isend,packed,_global_peer(group,send_peer),group))
        if rounds and operations:
            requests.extend(dist.batch_isend_irecv(operations));operations=[]
    if operations:requests.extend(dist.batch_isend_irecv(operations))
    for request in requests:
        if request.wait() is False:raise RuntimeError('Face-plane request did not complete')
    return lower,upper


class FaceExchange:
    """A posted exchange_face_planes: finish() makes the caller's stream wait for the planes."""
    def __init__(self,lower,upper,requests,staging):
        self.lower,self.upper,self._requests,self._staging=lower,upper,requests,staging

    def finish(self):
        for request in self._requests:
            if request.wait() is False:raise RuntimeError('Face-plane request did not complete')
        self._requests=[];self._staging=[]
        return self.lower,self.upper


def begin_face_planes(q,layout,width,*,periodic=False,reference=None,group=None,lower=None,upper=None):
    """exchange_face_planes without waiting: the sends copy the planes now (packed staging), so
    q may be updated in place afterwards; finish() orders the caller's stream after the
    receives. Same messages, groups and order as exchange_face_planes."""
    l=layout;g=int(width)
    if not 1<=g<=l.local_nz:raise ValueError('face width must be within the owned slab')
    shape=(5,g,l.ny,l.nx)
    if lower is None:lower=q.new_empty(shape)
    if upper is None:upper=q.new_empty(shape)
    if tuple(lower.shape)!=shape or tuple(upper.shape)!=shape:raise ValueError('face buffers must be (5,width,ny,nx)')
    if l.world_size==1:
        lower.copy_(q[:,-g:] if periodic else reference.expand(shape))
        upper.copy_(q[:,:g] if periodic else reference.expand(shape))
        return FaceExchange(lower,upper,[],[])
    previous=(l.rank-1)%l.world_size if periodic or l.rank>0 else None
    following=(l.rank+1)%l.world_size if periodic or l.rank+1<l.world_size else None
    rounds=_halo_mode()=='packed2'
    operations=[];staging=[];requests=[]
    for send_peer,recv_peer,source,target in ((previous,following,slice(0,g),upper),
                                              (following,previous,slice(-g,None),lower)):
        if recv_peer is not None:
            operations.append(dist.P2POp(dist.irecv,target,_global_peer(group,recv_peer),group))
        else:target.copy_(reference.expand(shape))
        if send_peer is not None:
            packed=q[:,source].contiguous();staging.append(packed)
            operations.append(dist.P2POp(dist.isend,packed,_global_peer(group,send_peer),group))
        if rounds and operations:
            requests.extend(dist.batch_isend_irecv(operations));operations=[]
    if operations:requests.extend(dist.batch_isend_irecv(operations))
    return FaceExchange(lower,upper,requests,staging)


def owned_physical_rim(field,layout,periodic_axes=(),*,value=0.,width=3):
    """Set the true global terminal rim on an owned field of any component rank.

    Internal slab faces are ordinary interior cells. Only the global z=0/nz
    faces receive this closure; x/y remain complete on every owned slab.
    This also applies to [direction,conservative,z,y,x] PML auxiliary state.
    """
    if tuple(field.shape[-3:])!=(layout.local_nz,layout.ny,layout.nx):
        raise ValueError('Physical-rim closure requires owned spatial cells')
    def assign(index):
        field[index]=value[index] if getattr(value,'shape',())==field.shape else value
    for axis,name in ((-1,'x'),(-2,'y')):
        if name in periodic_axes:continue
        sl=[slice(None)]*field.ndim;sl[axis]=slice(0,width);assign(tuple(sl))
        sl[axis]=slice(-width,None);assign(tuple(sl))
    if 'z' not in periodic_axes:
        if layout.z_start<width:
            assign((Ellipsis,slice(0,min(width-layout.z_start,layout.local_nz)),slice(None),slice(None)))
        if layout.z_stop>layout.global_nz-width:
            first=max(0,layout.global_nz-width-layout.z_start)
            assign((Ellipsis,slice(first,None),slice(None),slice(None)))
    return field


__all__=['SlabLayout','HaloWorkspace','HaloExchange','begin_halo_exchange',
         'finish_halo_exchange','exchange_halos','exchange_face_planes','begin_face_planes','FaceExchange',
         'owned_physical_rim']
