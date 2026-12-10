"""Recheck a previous failing operand on the current field before scanning the same tile again."""
import torch


def check(quiet, evaluate, view, origin, sizes, *, rectangular=False):
    from .quiet_routed_triton import certify_published
    from .quiet_witness_triton import check_site

    nz, ny, nx = view.shape[1:]
    shape_key = ((nz, ny, nx), tuple(origin), tuple(sizes), quiet.exact_words, quiet.ref_bits)
    entry = quiet.negative_witnesses.get(evaluate)
    if quiet.bad is None:
        quiet.bad = view.new_empty((), dtype=torch.int32)
    if entry is not None and entry[0] == shape_key:
        z, y, x = entry[1]
        offset = z * view.stride(1) + y * view.stride(2) + x
        check_site[(1,)](view, quiet.bad, offset, view.stride(0), *quiet.ref_bits, EXACT=quiet.exact_words)
        if quiet.bad.item():
            quiet.witness_rejected += 1
            return False
        quiet.witness_recovered += 1

    quiet.bad.zero_()
    certify_published[(((nx+31)//32)*((ny+7)//8), nz)](
        view, quiet.bad, ny, nx, *view.stride()[:3], *origin, *sizes, *quiet.ref_bits,
        BX=32, BY=8, EXACT=quiet.exact_words, RECORD=True, RECTANGULAR=rectangular)
    quiet.witness_full_scans += 1
    encoded = quiet.bad.item()
    if encoded:
        z, remainder = divmod(encoded-1, nx*ny)
        y, x = divmod(remainder, nx)
        if len(quiet.negative_witnesses) >= 256 and entry is None:
            quiet.negative_witnesses.pop(next(iter(quiet.negative_witnesses)))
        quiet.negative_witnesses[evaluate] = (shape_key, (z, y, x))
        return False
    quiet.negative_witnesses.pop(evaluate, None)
    return True
