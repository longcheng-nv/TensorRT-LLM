"""Transfer the owned bitmap only between the particular halo copy and its completed RHS stage."""
import torch

from . import quiet_copy_certificate as cert
from .quiet_transverse_batch import _version


def overlap(left,right):
    box=tuple((max(a,c),min(b,d)) for (a,b),(c,d) in zip(left,right))
    return None if any(a>=b for a,b in box) else box


class OwnedCopyCertificate:
    def __init__(self,halo,q,stage,quiet,partitions):
        self.halo=halo
        self.q=q
        self.stage=stage
        self.quiet=quiet
        self.version=_version(q)
        self.partitions=partitions
        self.bitmap=None

    def copy_owned(self,halo,q):
        if (halo is not self.halo or q is not self.q or self.bitmap is not None or self.version is None
                or _version(q)!=self.version or torch.cuda.is_current_stream_capturing()):
            return False
        bitmap=cert.allocate(q)
        cert.copy(q,halo.out[(slice(None),*halo.owned)],bitmap,self.quiet.ref_bits,exact=self.quiet.exact_words)
        # A normal Tensor.copy_ on the owned view increments the padded tensor's version.
        torch.autograd.graph.increment_version(halo.out)
        self.bitmap=bitmap
        self.quiet.owned_copy_calls+=1
        return True

    def scan(self,quiet,stage,field,evaluate,flag):
        parts=self.partitions.get(evaluate)
        if (self.stage is not stage or field is not self.halo.out or quiet is not self.quiet
                or self.bitmap is None or parts is None or self.version is None or _version(self.q)!=self.version):
            return False
        self.bitmap.record_stream(torch.cuda.current_stream(field.device))
        if quiet.owned_scan_fused:
            from .quiet_fused_copy import scan
            scan(quiet,field,self.bitmap,parts,flag)
        else:
            cert.scan(quiet,field,self.bitmap,parts,flag)
        quiet.owned_bitmap_uses+=1
        return True


def offer(solver,quiet,stage,q,out,aux,ahead,precalculated):
    from .quiet_routed_certificate import final_phase
    from .rhs_halo import face_regions
    if (quiet is None or not getattr(quiet,'owned_copy_cert',False) or not quiet.routed_cert
            or (getattr(quiet,'exact_words',False) and not quiet.exact_copy)
            or not q.is_contiguous() or q.dtype!=torch.float64 or q.requires_grad or _version(q) is None
            or (not quiet.owned_scan_fused and q[0].numel()<32_000_000)):
        return None
    halo=solver._volume_halo
    if (not hasattr(halo,'out') or q.untyped_storage().data_ptr()==halo.out.untyped_storage().data_ptr()
            or halo.out.numel()>=2**31):
        return None
    proof=final_phase(solver,quiet,stage,halo.out,q,out,aux,ahead,precalculated)
    if proof is None or not proof.candidates:return None
    owned=tuple((s.start,s.stop) for s in reversed(halo.owned))
    published=[]
    for axis,faces in enumerate(halo.sweeps):
        for side in faces[0]:
            for _,recv in face_regions(solver.layout,axis,side):
                published.append(tuple((s.start,s.stop) for s in reversed(recv)))
    partitions={}
    useful=0
    for ev,(view,origin) in proof.candidates.items():
        box=tuple((o+a,o+a+n) for (o,_),a,n in zip(owned,origin,reversed(view.shape[1:])))
        inside,_=cert.pieces(box,owned)
        if inside is None:continue
        shells=tuple(cell for region in published if (cell:=overlap(box,region)) is not None)
        partitions[ev]=(inside,shells)
        useful+=cert.volume(inside)
    # The measured benefit was confined to large, substantially certified owned fields.
    if 2*useful<q[0].numel() or not partitions:return None
    return OwnedCopyCertificate(halo,q,stage,quiet,partitions)
