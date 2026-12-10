"""Euler side-layer terms for oblique mean flow and prescribed incoming waves.

For the open axis n, Parrish & Hu (2009), eq. 26, transports the scattered
auxiliary a_n with the tangential mean velocity. For a prescribed state I on
the incoming face, write dF = F(Q)-F(I). The total-state equation gains
R_I = I_t + div F(I), and the auxiliary uses -D_n dF. Subtracting the
uniform-reference operator gives the additive terms below (thesis appendix E).
All corrections are local to the two absorbing strips. Compute derivatives
before any in-place SSPRK register update.
"""
from .numerics import spatial_derivative
from .pml import _axis_index, _owned, side_axis, transported_axes
from .pml_compact import is_compact, layer_intervals


def side_rhs(base, q, aux, config, coeff, owned, out, stage):
    cfg = coeff.global_config
    normal = side_axis(cfg)
    tangents = transported_axes(cfg)
    if not tangents and coeff.incident is None:
        return base(q, aux, config, coeff, owned_slice=owned, out=out, stage=stage)

    start = coeff.z_start + (owned.start or 0) if normal == 2 and owned is not None else 0
    stop = start + aux.shape[-1-normal]
    intervals = layer_intervals(cfg, normal, owned_start=start, owned_stop=stop)
    sigma = _owned(coeff.sigma[normal], owned) if normal == 2 else coeff.sigma[normal]
    corrections = []
    for number, (lo, hi) in enumerate(intervals):
        index = _axis_index(normal, lo, hi)
        source = None
        memory = None
        incoming = coeff.incident
        if incoming is not None:
            face = incoming.faces.get(start + lo < cfg.absorbing_cells)
            if face is not None:
                source, memory = face.sources(sigma[index[1:]], coeff.beta[normal])
        if tangents:
            view = aux.direction_boxes(normal)[number][2] if is_compact(aux) else aux[normal][index]
            for j in tangents:
                if j == 2 and owned is not None:
                    if coeff.auxiliary_z_halo is None:
                        raise ValueError("Tangential z transport on a slab needs neighbouring auxiliary planes")
                    gradient = _owned(spatial_derivative(coeff.auxiliary_z_halo(view), config, j), owned)
                else:
                    gradient = spatial_derivative(view, config, j)
                drift = -cfg.velocity[j] * gradient
                memory = drift if memory is None else memory + drift
        corrections.append((number, index, source, memory))

    dq, target = base(q, aux, config, coeff, owned_slice=owned, out=out, stage=stage)
    weight = 1. if stage is None else (1., .25, 2./3)[stage[0]-1] * stage[3]
    for number, index, source, memory in corrections:
        if source is not None:
            dq[index] += source
        if memory is not None:
            view = target.direction_boxes(normal)[number][2] if is_compact(target) else target[normal][index]
            view += weight * memory
    return dq, target
