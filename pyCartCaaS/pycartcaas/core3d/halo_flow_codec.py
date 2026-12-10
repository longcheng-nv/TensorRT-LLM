"""Transactional direct-wire halo with an optional two-sided SSPRK flow estimate."""
import os

import cupy as cp

from .halo_final_wire import FinalWireFace
from .halo_flow_predictor import SharedFaceAdvection
from .rhs_cuda_graph import PacketGraphs


class PhysicalFrameGraphs(PacketGraphs):
    prefix = ()

    def run(self,key,work):
        return super().run((self.prefix,key),work)


def enabled(config,like):
    return (config is not None and like.is_cuda and os.getenv('PCC_RHS_FLOW_PREDICTOR')=='mean-z'
            and os.getenv('PCC_RHS_SAME_STATE')=='1' and os.getenv('PCC_RHS_SPARSE_GROUPS')=='1'
            and os.getenv('PCC_RHS_FINAL_WIRE')=='after_counts'
            and os.getenv('PCC_RHS_STAGE_PREDICTOR')!='1'
            and os.getenv('PCC_RHS_ROTATE_SEND') not in ('1','active')
            and os.getenv('PCC_RHS_COMMIT_GHOST')!='1'
            and os.getenv('PCC_RHS_CARTESIAN_SOURCE')!='1'
            and os.getenv('PCC_RHS_NODE_BUNDLE')!='1')


def primary_shape(entries,layout):
    primaries=[(key,v) for key,v,_ in entries if key[0]==1]
    if len(primaries)!=1 or entries[0][0]!=primaries[0][0]:
        return None
    key,v=primaries[0];_,origin,_,direction=key
    nz,ny,nx=v.shape[1:];zcut=layout.cuts(2)
    zlo=zcut[origin[2]+1]-nz if direction[2]>0 else zcut[origin[2]]
    return (nx,ny,nz),direction[2],zlo


def build(send,recv,workspace,halo,tx,rx):
    first=primary_shape(tx,halo.layout);other=primary_shape(rx,halo.layout)
    if first is None or other is None:
        return None
    if first[1]!=-other[1] or (first[1] and first[0]!=other[0]):
        return None
    hz,velocity=halo.flow_mesh
    plans=[SharedFaceAdvection(send,0,0,dims,sign,hz[z:z+dims[2]],velocity)
           for dims,sign,z in (first,other)]
    return PhysicalFlowFace(send,recv,workspace,plans)


class PhysicalFlowFace(FinalWireFace):
    def __init__(self,send,recv,workspace,plans):
        super().__init__(send,recv,workspace,private_receive=True,after_counts=True)
        self.plans=plans
        self.public=self.target
        with cp.cuda.Device(self.device.index),self._stream():
            self.tx_banks=(self.predictor.tx_history,cp.empty_like(self.source),cp.empty_like(self.source))
            self.rx_banks=(cp.zeros_like(self.target),cp.empty_like(self.target),cp.empty_like(self.target))
        self.previous=0
        self.initial=None
        self.last_stage=None
        self.context=None
        self.minimum_duplex_bytes=int(os.getenv('PCC_RHS_FLOW_MIN_DUPLEX_B','0'))
        if self.minimum_duplex_bytes<0:
            raise ValueError('PCC_RHS_FLOW_MIN_DUPLEX_B must be nonnegative')
        self.observed_duplex_bytes=0
        self.predict_this_step=self.minimum_duplex_bytes==0
        self.flow_skipped_calls=0
        self.flow_active_calls=0
        self.accepted_calls=0
        self.target_ready=True

    def begin(self,stage,dt):
        # An unlabelled CFL/early-halo exchange can safely establish a source
        # frame. The RK2 estimate can consume its previous absolute packet.
        # After skipped, additional or retried exchanges use the previous
        # absolute state whenever the required sequence is absent.
        use_flow=(stage==1 and self.last_stage in (0,None) and self.accepted_calls>0
                  or stage==2 and self.last_stage==1 and self.initial is not None)
        effective=stage if use_flow and self.predict_this_step else 0
        self._skipped=use_flow and not self.predict_this_step
        old=self.previous
        base=old if stage==1 or self.initial is None else self.initial
        # Preserve both accepted inputs even when this attempted exchange uses
        # the chronological estimate. A rejected attempt may be followed by
        # a corrected RK frame still requiring the old RK0 anchor.
        work=next(i for i in range(3) if i!=old and i!=self.initial)
        self.context=(stage,effective,dt,old,base,work)
        self.predictor.tx_history=self.tx_banks[work]
        self.predictor.rx_history=self.target=self.rx_banks[work]
        return effective,old,base,work

    def measure(self,cartesian_source=None):
        stage,phase,dt,old,base,work=self.context
        with cp.cuda.Device(self.device.index),self._stream():
            tx,rx=self.tx_banks,self.rx_banks
            if phase:
                self.plans[0].predict(tx[old],rx[old],tx[base],tx[work],phase,dt)
                self.plans[1].predict(rx[old],tx[old],rx[base],rx[work],phase,dt)
            else:
                tx[work][:]=tx[old];rx[work][:]=rx[old]
        return super().measure(cartesian_source)

    def commit_unpack(self,size):
        super().commit_unpack(size)
        # Public packet and Cartesian ghosts receive bytes only after the
        # global per-rank frame-validation barrier accepted all local peers.
        with cp.cuda.Device(self.device.index),self._stream():
            self.public[:]=self.target

    def accept(self):
        stage,phase,_,old,_,work=self.context
        self.flow_active_calls+=bool(phase)
        self.flow_skipped_calls+=bool(self._skipped)
        if stage in (0,None):
            # Each receiver already has both signed body counts. Adding their
            # magnitudes gives one symmetric decision for the next RK pair,
            # including after a CFL exchange or a collective step rejection.
            self.predict_this_step=self.observed_duplex_bytes>=self.minimum_duplex_bytes
        self.accepted_calls+=1
        self.previous=work
        if stage in (0,None):
            self.initial=work
        elif stage==1:
            self.initial=old
        else:
            self.initial=None
        self.last_stage=stage
        self.context=None
