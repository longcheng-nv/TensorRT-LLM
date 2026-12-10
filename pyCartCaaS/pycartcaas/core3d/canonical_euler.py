"""Canonical compile operands for the private, one-dimensional Cartesian direction ABI."""


def exemplars(wrapped, aligns, scalars):
    from cutlass.cute.runtime import make_fake_compact_tensor
    # Each global operand is indexed through a unit-stride pointer. Every
    # actual bound comes from checked runtime integers or the specialized flags.
    # A nontrivial static size prevents CuTe from simplifying a unit extent.
    args = tuple(make_fake_compact_tensor(w.element_type, (65536,), assumed_align=a)
                 for w, a in zip(wrapped, aligns))
    return args, tuple(17 if type(s) is int else 1.25 for s in scalars)


def contract(launcher, tensors, aligns, scalars, direct):
    if not (direct in (2, 3) and getattr(launcher, '_pcc_flat_direction', False)
            and len(tensors) == len(aligns) == 19 and len(scalars) == 26
            and all(t.ndim == 1 and t.stride() == (1,) for t in tensors)
            and all(a in (8, 16) for a in aligns)
            and all(type(s) is int and -(1 << 31) <= s < 1 << 31 for s in scalars)):
        return None
    return dict(schema='pcc-cute-flat-direction-1',
                buffers=[(str(t.dtype), a) for t, a in zip(tensors, aligns)],
                parameters=['i32']*len(scalars))
