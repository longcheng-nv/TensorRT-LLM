"""Generation-tagged, system-scope peer doorbells for one physical NVLink node."""

from functools import lru_cache
import os

import numpy as np
import torch
import torch.distributed as dist


@lru_cache(maxsize=16)
def _signal_kernel(device):
    import cupy as cp
    kernel=cp.RawKernel(r'''
    using U = unsigned long long;
    __device__ __forceinline__ U nanoseconds() {
        U t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
    }
    extern "C" __global__ void publish_wait(const U* addresses,int n,U epoch,U timeout) {
        int lane=threadIdx.x;
        U send=lane<n?addresses[2*lane]:0,recv=lane<n?addresses[2*lane+1]:0;
        if(send)asm volatile("st.release.sys.global.u64 [%0], %1;" ::"l"(send),"l"(epoch):"memory");
        // Every neighbor gets its release before a warp starts waiting. The
        // receivers poll their own HBM, not a remote word over NVLink.
        __syncwarp();
        if(recv){
            U start=nanoseconds(),value;
            do {
                asm volatile("ld.acquire.sys.global.u64 %0, [%1];" :"=l"(value):"l"(recv):"memory");
                if(value>=epoch)break;
                if(nanoseconds()-start>timeout)asm volatile("trap;");
                __nanosleep(128);
            } while(true);
        }
    }''','publish_wait')
    kernel.compile()
    return kernel


class IpcSignals:
    @classmethod
    def build(cls,copy,halo):
        import cupy as cp
        rank=dist.get_rank();world=dist.get_world_size();peers=sorted(copy.local_endpoints)
        buffer=None;failure=None;handle=None
        try:
            if len(peers)>32:raise ValueError('More than one warp of local peers')
            size=2*len(copy.entries)*world
            memory=cp.cuda.Memory(8*size)
            buffer=cp.ndarray(size,dtype=cp.uint64,memptr=cp.cuda.MemoryPointer(memory,0))
            with copy.stream():buffer.fill(0)
            torch.cuda.current_stream(copy.device).synchronize()
            handle=cp.cuda.runtime.ipcGetMemHandle(memory.ptr)
        except Exception as exc:
            failure=str(exc)
        info=[None]*world;dist.all_gather_object(info,(handle,failure))
        if any(err is not None for _,err in info):
            halo.ipc_signal_fallback=next(err for _,err in info if err is not None)
            return None
        remote={};result=None
        try:
            for peer in peers:remote[peer]=cp.cuda.runtime.ipcOpenMemHandle(info[peer][0])
            result=cls(copy,rank,world,buffer,remote)
        except Exception as exc:
            failure=str(exc)
        failures=[None]*world;dist.all_gather_object(failures,failure)
        if any(msg is not None for msg in failures):
            for ptr in remote.values():cp.cuda.runtime.ipcCloseMemHandle(ptr)
            dist.barrier(device_ids=[copy.device.index])
            halo.ipc_signal_fallback=next(msg for msg in failures if msg is not None)
            return None
        return result

    def __init__(self,copy,rank,world,buffer,remote):
        self.cp=copy.cp;self.stream=copy.stream;self.buffer=buffer;self.remote=remote
        self.kernel=_signal_kernel(copy.device.index);self.layouts=[]
        self.epochs=[0]*len(copy.entries);self.rounds=0
        self.timeout=np.uint64(1000000*max(100,int(os.getenv('PCC_RHS_IPC_WATCHDOG_MS','60000'))))
        with self.stream():
            for phase,(ready,done,*_) in enumerate(copy.entries):
                for j,rows in enumerate((ready,done)):
                    pos=(2*phase+j)*world
                    addr=[(remote[p]+8*(pos+rank) if tx is not None else 0,
                           buffer.data.ptr+8*(pos+p) if rx is not None else 0) for p,tx,rx in rows]
                    self.layouts.append((len(addr),self.cp.asarray(addr,self.cp.uint64)))

    def publish_wait(self,stage,complete):
        if not complete:self.epochs[stage]+=1
        n,addresses=self.layouts[2*stage+int(complete)]
        if n:
            with self.stream():
                self.kernel((1,),(32,),(addresses,np.int32(n),np.uint64(self.epochs[stage]),self.timeout))
            self.rounds+=1

    def unmap(self):
        for ptr in self.remote.values():self.cp.cuda.runtime.ipcCloseMemHandle(ptr)
        self.remote.clear()
