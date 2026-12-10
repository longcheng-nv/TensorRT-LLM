"""Prepare the next unforwarded X faces during local/global stage validation."""
import torch


class ValidationXPack:
    def __init__(self, stream, faces):
        self.stream = stream
        self.faces = tuple(faces.items())
        self.ready = None
        self.calls = self.hits = self.drops = self.measured = 0

    @property
    def statistics(self):
        return dict(calls=self.calls, hits=self.hits, drops=self.drops, measured=self.measured)

    def discard(self):
        if self.ready is not None:
            _, _, event = self.ready
            torch.cuda.current_stream(self.stream.device).wait_event(event)
            self.ready = None
            self.drops += 1

    def begin(self, q):
        self.discard()
        try:
            version = q._version
        except RuntimeError:
            return
        main = torch.cuda.current_stream(q.device)
        self.stream.wait_stream(main)
        try:
            with torch.cuda.stream(self.stream):
                q.record_stream(self.stream)
                for side, face in self.faces:
                    face.pack_owned_x(q, side)
                    if face.codec is not None:
                        # Native PredictiveFace.measure reads tx_history. Only pack()
                        # advances it, after the normal stage validation and size exchange.
                        face.codec.measure()
                        self.measured += 1
                self.ready = (q, version, self.stream.record_event())
                self.calls += 1
        except Exception:
            main.wait_stream(self.stream)
            self.ready = None

    def take(self, q):
        if self.ready is None:
            return False
        field, version, event = self.ready
        torch.cuda.current_stream(q.device).wait_event(event)
        self.ready = None
        if field is not q or field._version != version:
            self.drops += 1
            return False
        self.hits += 1
        return True


def prepare(solver, q, mode="x"):
    from .brick_wall import RotorWallOwners
    from .cartesian import CartesianSolver3D
    from .halo_nvcomp import PredictiveFace
    from .rhs_halo import RhsHaloExchange
    halo = solver._volume_halo
    wall = solver.ib
    if (type(solver) is not CartesianSolver3D or type(halo) is not RhsHaloExchange
            or type(wall) is not RotorWallOwners or not q.is_cuda or not q.is_contiguous()
            or q.shape != halo._owned_shape or q.dtype != halo.out.dtype or q.device != halo.out.device
            or q.untyped_storage().data_ptr() == halo.out.untyped_storage().data_ptr()
            or solver._comm_pool is None or halo._face_pipeline is not None
            or solver._local_valid is not solver._standard_local_valid
            or solver._wall_rhs_ahead is not None or solver._active_next_halo is not None
            or getattr(halo, '_reference_faces', None) is not None
            or getattr(halo, '_viscous_faces', None) or getattr(solver, '_projection_stage', None) not in (1, 2)
            or getattr(solver._validate_coupled, '__func__', None) is not CartesianSolver3D._validate_coupled
            or (getattr(wall, '_pending_stage_verdict', None) is not None and wall.stage_scalar_observer is not None
                and not getattr(wall.stage_scalar_observer, 'reads_only_stage_scalars', False))):
        return
    lease = getattr(halo, '_validated_x_pack', None)
    if mode == "xyz-primary":
        from .halo_exact_prefix import ExactPrefixFace
        from .validated_primary import PrimaryLease
        expected = PrimaryLease
    else:
        expected = ValidationXPack
    if lease is not None and type(lease) is not expected:
        lease.discard()
        lease = halo._validated_x_pack = None
    if lease is None:
        if mode == "xyz-primary":
            codecs = [face.codec for faces, _, _ in halo.sweeps for face in faces.values()
                      if face.codec is not None]
            if not codecs or any(type(c) is not ExactPrefixFace or c.chunk != 65536 or
                                 getattr(c, "compact_metadata", False) for c in codecs):
                return
            lease = PrimaryLease(halo)
        else:
            faces = halo.sweeps[0][0]
            if not faces or not any(f.remote for f in faces.values()) or any(
                    f.codec is not None and type(f.codec) is not PredictiveFace for f in faces.values()):
                return
            lease = ValidationXPack(solver._comm_stream, faces)
        halo._validated_x_pack = lease
    lease.begin(q)
