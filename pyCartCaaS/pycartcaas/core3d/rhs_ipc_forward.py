"""Read original NVLink-owned edge strips into the existing WAN packet offsets."""
import torch


def rectangle_origin(volume,view):
    pos=view.storage_offset()-volume.storage_offset()
    if not 0<=pos<volume.stride(0) or view.stride()!=volume.stride():
        raise ValueError('Invalid source view in a routed halo')
    z,within=divmod(pos,volume.stride(1))
    y,x=divmod(within,volume.stride(2))
    return z,y,x


def forwarded_descriptors(volume,registered,packets):
    faces=[(peer,base,strides,rectangle_origin(volume,dst),dst.shape[1:]) for peer,base,strides,dst in registered]
    result=[];blocks=words=0
    for p in packets:
        for view,target in p.late.parts:
            start=rectangle_origin(volume,view);extent=view.shape[1:]
            if view.shape!=target.shape or not target.is_contiguous():raise ValueError('Invalid routed edge target')
            covers=[(peer,ptr,strides,tuple(a-b for a,b in zip(start,origin))) for peer,ptr,strides,origin,n in faces
                    if all(b<=a and a+v<=b+k for a,b,v,k in zip(start,origin,extent,n))]
            if len(covers)!=1:raise ValueError('Forwarded edge has no unique published local owner rectangle')
            peer,ptr,strides,relative=covers[0]
            offset=sum(d*s for d,s in zip(relative,strides[1:]))
            nz,ny,nx=extent;n=nz*ny*nx;words+=5*n;blocks+=(n+255)//256
            result.append((peer,[blocks,n,nx,ny,ptr+8*offset,*strides[:3],target.data_ptr(),*target.stride()[:3]]))
    return result,words*8


class IpcForwardedEdges:
    @classmethod
    def build(cls,h,route):
        try:return cls(h,route)
        except Exception as exc:
            h.ipc_forward_fallback=str(exc)
            return None

    def __init__(self,h,route):
        ipc=route.local_ipc
        pieces,self.bytes_per_call=forwarded_descriptors(h.out,ipc.forwarding_sources,route.remote)
        if len(pieces)!=route._pre_each or not pieces:raise ValueError('Missing forwarded IPC pieces')
        self.device=h.out.device;self.cp=ipc.cp;self.kernel=ipc.kernel;self.network=route.stream
        self.ready=torch.cuda.Event();self.complete=torch.cuda.Event()
        rows=[row for _,row in pieces];self.blocks=rows[-1][0]
        with ipc.stream():self.table=self.cp.asarray(rows,self.cp.uint64)
        self.calls=0;self.read_bytes=0

    def submit(self):
        # The ordinary IPC ready doorbells just acquired these providers'
        # published owned words. Both the large local copy and our small edge
        # read may now access the provider's original padded volume.
        self.ready.record()
        self.network.wait_event(self.ready)
        with torch.cuda.stream(self.network),self.cp.cuda.Device(self.device.index),self.cp.cuda.ExternalStream(self.network.cuda_stream):
            self.kernel((self.blocks,),(256,),(self.table,))
            self.complete.record(self.network)
        self.calls+=1;self.read_bytes+=self.bytes_per_call

    def protect_provider(self):
        # The receiver's existing done doorbell also releases these reads.
        # The next generation cannot overwrite any provider words before it.
        torch.cuda.current_stream(self.device).wait_event(self.complete)
