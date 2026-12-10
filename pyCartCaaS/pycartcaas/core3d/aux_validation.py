"""Validate a completed compact SSPRK auxiliary register on a separate CUDA stream."""
import torch

from .pml_compact import aux_isfinite_all


class AuxiliaryValidation:
    def __init__(self,device):
        self.stream=torch.cuda.Stream(device=device)
        self.ready=torch.cuda.Event()
        self.register=self.value=None
        self.starts=self.consumed=0

    def start(self,register,finite):
        self.clear()
        if not register.data.numel():
            return
        current=torch.cuda.current_stream(register.data.device)
        self.stream.wait_stream(current)
        with torch.cuda.stream(self.stream):
            register.data.record_stream(self.stream)
            self.value=aux_isfinite_all(register,finite)
            self.ready.record(self.stream)
        self.register=register
        self.starts+=1

    def take(self,register):
        if self.register is not register or self.value is None:
            self.clear()
            return None
        value=self.value
        current=torch.cuda.current_stream(value.device)
        current.wait_event(self.ready)
        value.record_stream(current)
        self.register=self.value=None
        self.consumed+=1
        return value

    def clear(self):
        if self.register is not None:
            torch.cuda.current_stream(self.register.data.device).wait_event(self.ready)
            self.register=self.value=None
