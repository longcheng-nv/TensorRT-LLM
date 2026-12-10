"""Private spatial-input rounding for guarded axial far-field Cartesian tiles."""
from functools import lru_cache
from itertools import combinations
import json
import os
from math import prod
from pathlib import Path

import numpy as np
import torch


def outside_annuli(geometry, bounds):
    axes, annuli = geometry
    (x, u), (y, v), (z, w) = [(a[lo], a[hi-1]) for a, (lo, hi) in zip(axes, bounds)]
    for cx, cy, inner, outer, low, high in annuli:
        nearest = max(x-cx, 0., cx-u)**2 + max(y-cy, 0., cy-v)**2
        farthest = max((x-cx)**2, (u-cx)**2) + max((y-cy)**2, (v-cy)**2)
        if w >= low and z <= high and nearest <= outer**2 and farthest >= inner**2:
            return False
    return True


def _partition(layout, filename):
    """Validate the user-provided rectangles before assigning them to streams."""
    document = json.loads(Path(filename).read_text())
    if (document.get("version") != 1 or tuple(document["shape_xyz"]) != tuple(layout.shape_xyz)
            or tuple(document["grid_xyz"]) != tuple(layout.partitions)):
        raise ValueError("The transverse RHS partition must match the configured global grid")
    record = document["regions"].get(",".join(map(str, layout.coords)))
    if record is None:
        return (tuple(layout.bounds),), ()
    bounds = tuple(map(tuple, record["bounds"]))
    if bounds != tuple(layout.bounds):
        raise ValueError("Transverse RHS partition boundaries differ from this brick")
    leaves = [tuple(map(tuple, leaf)) for leaf in record["leaves"]]
    if not 1 <= len(leaves) <= 16:
        raise ValueError("Expected one to sixteen rectangular RHS subtiles")
    for leaf in leaves:
        if len(leaf) != 3 or any(type(l) is not int or type(h) is not int or h-l < 6
                or not a <= l < h <= b for (l,h),(a,b) in zip(leaf,bounds)):
            raise ValueError("RHS subtiles must stay inside the owned brick")
    if (sum(map(volume,leaves)) != volume(bounds)
            or any(volume(overlap(a,b)) for a,b in combinations(leaves,2))):
        raise ValueError("RHS subtiles must cover the brick exactly once")
    split = record.get("overlap_leaves", ())
    if (not isinstance(split, (list,tuple)) or any(type(i) is not int or not 0 <= i < len(leaves) for i in split)
            or len(set(split)) != len(split)):
        raise ValueError("overlap_leaves must name distinct leaf indices in this brick")
    return leaves, split


def overlap(a, b):
    return tuple((max(l,x),min(h,y)) for (l,h),(x,y) in zip(a,b))


def volume(box):
    return prod(max(0,h-l) for l,h in box)


def partition_tiles(blocks, layout, filename, *, overlap_native=False):
    """Keep selected expensive leaf interiors on the compute stream while halos arrive."""
    leaves, split = _partition(layout, filename)
    if overlap_native:
        regions = list(blocks)
        core = regions[0][1]
        for i, leaf in enumerate(leaves):
            if i in split:
                for index, box in regions:
                    piece = overlap(leaf, box)
                    if volume(piece):
                        yield index, piece
            elif overlap(core, leaf) == leaf:
                yield 0, leaf
            else:
                # A delayed whole leaf can read deep owned cells and more than
                # one neighbour. Its complete extended bounds determine readiness.
                yield -1, leaf
        return
    for index, block in blocks:
        if index:
            yield index, block
        else:
            for leaf in leaves:
                piece = overlap(leaf,block)
                if volume(piece):
                    yield index, piece


@lru_cache(maxsize=1)
def _kernels():
    from . import quiet_transverse_triton
    return quiet_transverse_triton


class QuietTransverseRHS:
    """Prove the complete halo-extended input before replacing its spatial operands."""
    def __init__(self, reference, device):
        ref = np.asarray(reference, dtype=np.float64)
        if ref.shape != (5,) or not np.isfinite(ref).all() or np.any(ref.view(np.int64)[1:3]):
            raise ValueError("Expected positive-zero transverse freestream momentum")
        self.reference = ref.copy()
        self.ref_bits = tuple(map(int, ref.view(np.int64)[[0, 3, 4]]))
        self.evaluators = {}
        self.attempts = self.hits = 0
        self.constant = self.bad = None
        self.joint_hits = 0
        self.operator = {}
        self.certified_current = os.getenv("PCC_RHS_TRANSVERSE_LOADS") == "certified"
        scan = os.getenv("PCC_RHS_TRANSVERSE_SCAN", "flat")
        if scan not in ("flat", "rows"):
            raise ValueError("Expected flat or rows for the transverse-input scan")
        self.scan_rows = scan == "rows"
        self.phase_batch = os.getenv("PCC_RHS_TRANSVERSE_BATCH") == "phase"
        self.phase_groups = self.phase_views = self.phase_used = self.phase_fallback = 0
        self.phase_counts = {}
        self.routed_cert = os.getenv("PCC_RHS_TRANSVERSE_CERTIFICATE") == "routed"
        self.cached_receive_geometry = os.getenv("PCC_RHS_TRANSVERSE_GEOMETRY_CACHE") == "1"
        self.routed_batch = self.routed_cert and os.getenv("PCC_RHS_TRANSVERSE_ROUTED_BATCH") == "1"
        self.routed_checks = self.routed_hits = 0
        self.negative_witnesses = {} if os.getenv("PCC_RHS_TRANSVERSE_CHECK_WITNESS") == "1" else None
        self.witness_rejected = self.witness_recovered = self.witness_full_scans = 0
        self.exact_words = os.getenv("PCC_RHS_TRANSVERSE_INPUT") == "exact-fp64"
        self.exact_copy = os.getenv("PCC_RHS_TRANSVERSE_EXACT_COPY") == "1"
        self.exact_loads = os.getenv("PCC_RHS_TRANSVERSE_EXACT_LOADS", "off")
        if self.exact_loads not in ("off","current","rollback"):
            raise ValueError("Expected off, current, or rollback for exact FP64 RHS loads")
        self.fixed_rollback = os.getenv("PCC_RHS_TRANSVERSE_FIXED_ROLLBACK") == "1" and not self.exact_words
        self.rollback_lease = None
        self.constant_current_calls = self.constant_rollback_calls = 0
        copy_mode = os.getenv("PCC_RHS_TRANSVERSE_COPY_CERTIFICATE", "0")
        self.owned_scan_fused = copy_mode == "fused"
        self.owned_copy_cert = copy_mode == "1" or self.owned_scan_fused
        self.owned_copy_calls = self.owned_bitmap_uses = 0
        self.selective_copy = os.getenv("PCC_RHS_TRANSVERSE_SELECTIVE_COPY") == "1"
        self.validated_owner = os.getenv("PCC_RHS_TRANSVERSE_VALIDATED_OWNER") == "1"
        self.validated_owner_scans = self.validated_owner_fallbacks = self.validated_owner_uses = 0
        self.selective_copies = self.selective_leaf_hits = self.selective_leaf_fallbacks = 0
        self.selective_full_restores = self.selective_omitted_words = self.selective_restored_words = 0
        self.skin_copy = os.getenv("PCC_RHS_TRANSVERSE_SOLO_SKIN") == "1"
        self.skin_copies = self.skin_completed = self.skin_restores = self.skin_saved_words = 0
        self.routed_witness = {} if os.getenv("PCC_RHS_TRANSVERSE_WITNESS") == "1" else None
        self.stream = torch.cuda.current_stream(device).cuda_stream

    def native_operand_proof(self):
        return (type(self) is QuietTransverseRHS and all(
            getattr(getattr(self, method), "__func__", None) is getattr(QuietTransverseRHS, method)
            for method in ("eligible", "scan_to", "joint")))

    @staticmethod
    def scannable(original):
        return (not any(s<0 for s in original.stride()) and original[0].numel()>0
                and sum((n-1)*s for n,s in zip(original.shape,original.stride())) < 2**31)

    def scan_to(self, original, bad):
        n = original[0].numel()
        if self.exact_words:
            from .quiet_exact_triton import certify_words
            certify_words[((n+511)//512,)](original.view(torch.int64),bad,n,*original.shape[-2:],
                *original.stride()[:3],*self.ref_bits,BLOCK=512)
            return
        kernels = _kernels()
        if self.scan_rows and original.shape[1] <= 65535:
            nz, ny, nx = original.shape[1:]
            kernels.certify_rows[(((nx+31)//32)*((ny+7)//8), nz)](
                original, bad, ny, nx, *original.stride()[:3], *self.ref_bits, BX=32, BY=8)
        else:
            kernels.certify[((n+511)//512,)](original, bad, n, *original.shape[-2:],
                *original.stride()[:3], *self.ref_bits, BLOCK=512)

    def eligible(self, original):
        self.attempts += 1
        if not self.scannable(original):
            return False
        if (getattr(self, "negative_witnesses", None) is not None and original.is_cuda and original.dtype == torch.float64
                and original.ndim == 4 and original.shape[0] == 5 and original.stride(-1) == 1
                and 0 < original.shape[1] <= 65535 and original[0].numel() < 2**31
                and not self.phase_batch and not self.routed_batch and not torch.cuda.is_current_stream_capturing()
                and getattr(self.scan_to, "__func__", None) is QuietTransverseRHS.scan_to):
            from .quiet_negative_witness import check
            key = ("complete", tuple(original.shape), original.stride(), original.storage_offset())
            result = check(self, key, original, (0, 0, 0), tuple(reversed(original.shape[1:])), rectangular=True)
            self.hits += int(result)
            return result
        if self.bad is None:
            self.bad = original.new_empty((), dtype=torch.int32)
        self.bad.zero_()
        self.scan_to(original,self.bad)
        if self.bad.item():
            return False
        self.hits += 1
        return True

    def spatial_input(self, original):
        if self.constant is None or self.constant.shape != original.shape:
            ref = original.new_tensor(self.reference)
            self.constant = ref.view(5, 1, 1, 1).expand(original.shape).contiguous()
        return self.constant

    def joint(self, evaluate, view, interior, rhs, out, rollback, stage, rows, *, rollback_proven=False, separate_current=None):
        from . import energy_cute, joint_reference_pml
        if any(r[0] for r in rows) and not joint_reference_pml.independent(rows):
            return False
        cfg,coef=self.operator[evaluate]
        index=self.evaluators[evaluate]
        current=view[index]
        if separate_current is not None:
            # Compact PML indexing and the directional extents still belong to the
            # completed padded geometry. RK reads the matching owned conservative field.
            if (separate_current.shape!=current.shape or separate_current.dtype!=current.dtype
                    or separate_current.device!=current.device or any(v<=0 for v in separate_current.stride())
                    or separate_current.requires_grad or separate_current.stride(-1)!=1):
                return False
            current=separate_current
        xl,xh=interior[-1].start,interior[-1].stop
        yl,yh=interior[-2].start,interior[-2].stop
        xy=xl,xh,yl,yh
        k,_,_,dt=stage
        rk=energy_cute.conservative_epilogue(view,rhs,xy,stage,(None if k==1 else rollback,out))
        dummy=dt.reshape(1)
        params=[]
        for j,(active,partner,pitches) in enumerate(rows):
            beta=float(coef.beta[j]) if active else 0.
            flux=energy_cute._reference_flux(coef.reference,cfg,j) if beta else (0.,)*5
            constants=energy_cute._constants(cfg,j,beta,flux,view.device)
            params.append(dict(zo=current.shape[1],z_off=index[1].start,flat_out=dummy,kappa=dummy,
                constants=constants,beta=bool(beta),sig=coef.sigma[j].reshape(-1),
                a0=active[0][2] if active else dummy,a1=active[-1][2] if active else dummy,
                b0=partner[0][2] if partner else dummy,b1=partner[-1][2] if partner else dummy))
        all_current = self.exact_words and self.exact_loads != "off" and self.native_operand_proof()
        used=joint_reference_pml.run(params,rows,view,rhs,xy,stage,rk,tuple(self.reference),spatial_current=current,
                                     certified_current=2 if all_current else self.certified_current,
                                     certified_rollback=3 if rollback_proven and self.fixed_rollback else rollback_proven)
        self.constant_current_calls += int(used and all_current)
        self.constant_rollback_calls += int(used and rollback_proven)
        self.joint_hits += int(used)
        return used

    def update(self, k, current, base, derivative, dest, dt):
        n = dest[0].numel()
        # The independent native RK destination can itself contain the spatial
        # derivative. Each lane reads that element before publishing its update.
        _kernels().update[((n+255)//256, 5)](
            current, base, derivative, dest, dt, n, *dest.shape[-2:],
            *current.stride()[:3], *base.stride()[:3], *derivative.stride()[:3],
            *dest.stride()[:3], STAGE=k, BLOCK=256)
