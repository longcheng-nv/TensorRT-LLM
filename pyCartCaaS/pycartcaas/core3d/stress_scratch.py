"""Private, same-stream Newton stress history for one compiled Cartesian tile."""
from contextlib import contextmanager
from threading import get_ident

import torch


class StressScratch:
    def __init__(self):
        self.owner = None
        self.active = False
        self.key = None
        self.storage = None
        self.fields_key = self.fields_storage = None

    @contextmanager
    def borrow(self, q):
        if not q.is_cuda or torch.cuda.is_current_stream_capturing():
            yield None
            return
        with self.on_stream((get_ident(),q.device,torch.cuda.current_stream(q.device).cuda_stream)) as lease:
            yield lease

    @contextmanager
    def on_stream(self, owner):
        if self.active or (self.owner is not None and self.owner != owner):
            yield None
            return
        self.owner, self.active = owner, True
        try:
            yield self
        except BaseException:
            self.key = self.storage = None
            self.fields_key = self.fields_storage = None
            raise
        finally:
            self.active = False

    def reserve(self,q,tile,dtype,count):
        assert self.active
        dimensions=tuple(q.shape[1:])
        key=q.device,dimensions,tuple(tile),dtype
        volume=q.numel()//5
        if self.key != key:
            blocks=1
            for n,b in zip(reversed(dimensions),tile):
                blocks *= (n+b-1)//b
            self.storage=q.new_empty(6*volume+blocks+1,dtype=dtype)
            # False means the native prepare must establish this block's contents.
            self.storage[6*volume:].zero_()
            self.key=key
        if count:
            self.storage[-1:].zero_()
        view=self.storage[:6*volume].view(6,*dimensions)
        view._pcc_stress_storage=self.storage
        return view

    def reserve_fields(self,q,signature,count):
        assert self.active
        shape=tuple(q.shape)
        key=q.device,shape,signature
        n=q.numel()//5
        if self.fields_key!=key:
            self.fields_storage=q.new_empty(5*n+(n+31)//32+1)
            self.fields_storage[5*n:].fill_(float('nan'))
            self.fields_key=key
        if count:
            self.fields_storage[-1:].zero_()
        view=self.fields_storage[:5*n].view(shape)
        view._pcc_primitive_storage=self.fields_storage
        return view
