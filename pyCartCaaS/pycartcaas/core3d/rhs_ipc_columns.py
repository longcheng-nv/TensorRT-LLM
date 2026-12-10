"""Gather narrow X strips into contiguous publisher-owned CUDA IPC storage."""
from functools import lru_cache
import torch.distributed as dist

from .rhs_ipc_halo import packet_views


@lru_cache(maxsize=16)
def _pack_kernel(index):
    import cupy as cp
    kernel=cp.RawKernel(r'''
    using U=unsigned long long;
    struct __align__(16) Pair { U a,b; };
    extern "C" __global__ void pack_columns(const U* regions) {
        const U* r=regions;int first=0;
        while(blockIdx.x>=r[0]){first=r[0];r+=9;}
        int i=2*((blockIdx.x-first)*blockDim.x+threadIdx.x),cells=r[1];
        if(i>=cells)return;
        int nx=r[2],ny=r[3],x=i%nx,row=i/nx, y=row%ny,z=row/ny;
        U offset=z*r[6]+y*r[7]+x, next=offset+1;
        if(x+1==nx){int nr=row+1;next=(nr/ny)*r[6]+(nr%ny)*r[7];}
        const U* source=reinterpret_cast<const U*>(r[4]); U* packed=reinterpret_cast<U*>(r[8]);
        #pragma unroll
        for(int c=0;c<5;c++){
            const U* src=source+c*r[5];U* dest=packed+c*cells+i;
            if(i+1>=cells){*dest=src[offset];continue;}
            Pair values;
            if(x+1<nx && !(reinterpret_cast<U>(src+offset)&15))values=*reinterpret_cast<const Pair*>(src+offset);
            else {values.a=src[offset];values.b=src[next];}
            if(!(reinterpret_cast<U>(dest)&15))*reinterpret_cast<Pair*>(dest)=values;
            else {dest[0]=values.a;dest[1]=values.b;}
        }
    }''','pack_columns')
    kernel.compile();return kernel


def column_offsets(waves,*,targets=False):
    table=[];capacity=0
    for wave in waves:
        slots={}
        for packet in wave:
            sizes=[]
            for view in packet_views(packet)[int(targets)]:
                if view.shape[-1]<=6:
                    capacity=(capacity+127)//128*128;sizes.append(capacity);capacity+=view.nbytes
                else:sizes.append(None)
            slots[packet.peer]=sizes
        table.append(slots)
    return table,capacity


class IpcColumnPacking:
    @classmethod
    def build(cls,state,halo,waves,info,volumes,*,publish=False):
        cp=state.cp;world=dist.get_world_size();rank=dist.get_rank()
        table,size=column_offsets(waves,targets=publish);memory=handle=error=None
        try:
            if size:
                memory=cp.cuda.Memory(size);handle=cp.cuda.runtime.ipcGetMemHandle(memory.ptr)
        except Exception as exc:error=str(exc)
        metadata=[None]*world;dist.all_gather_object(metadata,(table,handle,error))
        if any(e is not None for _,_,e in metadata):
            halo.ipc_columns_fallback=next(e for _,_,e in metadata if e is not None);return None
        needed={p.peer for wave in waves for p in wave if any(v.shape[-1]<=6 for v in packet_views(p)[0 if publish else 1])}
        imports={};instance=None
        try:
            for peer in sorted(needed):imports[peer]=cp.cuda.runtime.ipcOpenMemHandle(metadata[peer][1])
            instance=cls(state,rank,waves,table,metadata,memory,imports,info,volumes,publish)
        except Exception as exc:error=str(exc)
        errors=[None]*world;dist.all_gather_object(errors,error)
        if any(e is not None for e in errors):
            for addr in imports.values():cp.cuda.runtime.ipcCloseMemHandle(addr)
            dist.barrier(device_ids=[state.device.index])
            halo.ipc_columns_fallback=next(e for e in errors if e is not None);return None
        state.entries=instance.entries
        if publish:state.push_bytes_by_stage=[n for _,_,n in instance.packing]
        return instance

    def __init__(self,state,rank,waves,table,metadata,memory,imports,info,volumes,publish):
        cp=state.cp;self.cp=cp;self.memory=memory;self.imports=imports;self.stream=state.stream
        self.kernel=_pack_kernel(state.device.index);self.packing=[];self.entries=[]
        self.calls=0;self.packed_bytes=0
        with self.stream():
            for phase,wave in enumerate(waves):
                pack=[];read=[];pblocks=rblocks=bytes_to_pack=remote_reads=0
                for packet in wave:
                    peer=packet.peer;sources,targets=packet_views(packet)
                    mine=table[phase][peer];theirs=metadata[peer][0][phase].get(rank,[])
                    send_positions,receive_positions=(theirs,mine) if publish else (mine,theirs)
                    if len(sources)!=len(send_positions):raise ValueError('Narrow IPC sender mismatch')
                    for view,position in zip(sources,send_positions):
                        if position is None:continue
                        if view.shape[-1]>6:raise ValueError('Narrow IPC source shape mismatch')
                        _,nz,ny,nx=view.shape;cells=nz*ny*nx;pblocks+=(cells+255)//256;bytes_to_pack+=view.nbytes
                        # Publication writes the remote, contiguous arena before this
                        # producer signals ready. The consumer's completion signal
                        # protects the same epoch's arena until its local scatter ends.
                        arena=imports[peer] if publish else memory.ptr
                        pack.append([pblocks,cells,nx,ny,view.data_ptr(),*view.stride()[:3],arena+position])
                    original=info[peer][3][phase].get(rank,[])
                    if len(targets)!=len(original) or len(targets)!=len(receive_positions):raise ValueError('Narrow IPC target mismatch')
                    for dest,(_,strides,offset),position in zip(targets,original,receive_positions):
                        _,nz,ny,nx=dest.shape;cells=nz*ny*nx;rblocks+=(cells+255)//256
                        if (position is not None)!=(nx<=6):raise ValueError('Narrow IPC rectangle mismatch')
                        if position is None:source=volumes[peer]+offset
                        else:source=(memory.ptr if publish else imports[peer])+position;strides=(cells,ny*nx,nx,1)
                        if position is None or not publish:remote_reads+=dest.nbytes
                        read.append([rblocks,cells,nx,ny,source,*strides[:3],dest.data_ptr(),*dest.stride()[:3]])
                ready,complete,old_blocks,_,n=state.entries[phase];assert old_blocks==rblocks
                self.entries.append((ready,complete,rblocks,cp.asarray(read,dtype=cp.uint64),remote_reads))
                self.packing.append((pblocks,cp.asarray(pack,dtype=cp.uint64),bytes_to_pack))

    def pack(self,stage):
        blocks,rows,n=self.packing[stage]
        if blocks:
            with self.stream():self.kernel((blocks,),(128,),(rows,))
            self.calls+=1;self.packed_bytes+=n

    def unmap(self):
        for ptr in self.imports.values():self.cp.cuda.runtime.ipcCloseMemHandle(ptr)
        self.imports.clear()
