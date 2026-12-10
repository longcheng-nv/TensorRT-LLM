"""Reserve a first lossless frame from the most recent accepted exchange at the same RK phase."""
from .halo_exact_prefix import ExactFrameMixin
from .halo_viscous_ahead import StageAheadViscousFace
from .halo_viscous_predictor import ViscousExactFace


class _PhaseFrame(ExactFrameMixin):
    def __init__(self,send,recv,workspace,layout,axis,side,mesh):
        super().__init__(send,recv,workspace,layout,axis,side,mesh)
        self._setup_frames()
        self._phase_history={}
        self._frame_stage=None

    def begin(self,stage,dt):
        super().begin(stage,dt)
        self._frame_stage=stage
        self._next_capacity_history=None

    def _capacity_seeds(self):
        return self._phase_history.get(self._frame_stage,(self.previous_tx,self.previous_rx))

    def _publish_sizes(self,tx,rx):
        super()._publish_sizes(tx,rx)
        self._phase_history[self._frame_stage]=(tx,rx)


class PhasePrefixViscousFace(_PhaseFrame,ViscousExactFace):
    pass


class PhasePrefixAheadFace(_PhaseFrame,StageAheadViscousFace):
    pass


def phase_face_type(ahead):
    return PhasePrefixAheadFace if ahead else PhasePrefixViscousFace
