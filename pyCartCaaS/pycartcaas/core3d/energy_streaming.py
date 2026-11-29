"""Direction-at-a-time execution of the unchanged energy-stable operators.

This module changes materialization and output ownership, not a stencil,
coefficient, constitutive law, PML source or summation order.  The preparation
of :func:`energy_viscosity.prepare_energy_fields` exports 36 full scalar planes
(30 fluxes, five fields and mu).  The shared preparation here exports 18; only
one ten-plane flux pair is live at a time.  High differences remain
materialized before adjoint differences.

The schedule is opt-in (``CaseConfig3D.streamed_energy_rhs``).  Its smaller
explicit working set counts materialized planes; it is not a statement about
the allocator peak or the run time.
"""
from __future__ import annotations

import numpy as np

from .energy_viscosity import D6, _stack, energy_direction, prepare_energy_hyper
from .numerics import spatial_derivative, viscosity
from .state import primitive


def prepare_streamed_energy_fields(q, config, viscous_mask=None):
    """Materialize shared values using the pointwise operation order of :mod:`energy_viscosity`."""
    rho, velocity, pressure = primitive(q, config.gamma)
    temperature = config.gamma * pressure / rho
    mu = viscosity(temperature, config)
    if viscous_mask is not None:
        mu = mu * viscous_mask
    kappa = mu / ((config.gamma - 1) * config.prandtl)
    gradient = [[spatial_derivative(velocity[i], config, j, coefficients=D6)
                 for j in range(3)] for i in range(3)]
    divergence = sum(gradient[i][i] for i in range(3))
    kinetic = .5 * (velocity * velocity).sum(axis=0)
    fields = _stack([velocity[0], velocity[1], velocity[2], kinetic, temperature], q)
    packed_gradient = _stack([_stack(row, q) for row in gradient], q)
    return fields, pressure, mu, packed_gradient, divergence, kappa


def streamed_energy_flux(q, fields, pressure, mu, gradient, divergence, kappa,
                         config, direction):
    """One Euler/positive-viscous flux pair of :mod:`energy_viscosity`, including its D6(T)."""
    velocity = fields[:3]
    j = direction
    euler = q * 0
    euler[0] = q[1 + j]
    euler[1:4] = q[1:4] * velocity[j][None, ...]
    euler[1 + j] += pressure
    euler[4] = (q[4] + pressure) * velocity[j]
    viscous = q * 0
    work = pressure * 0
    for i in range(3):
        stress = mu * (gradient[i, j] + gradient[j, i]
                       - (2 / 3) * divergence * (i == j))
        viscous[1 + i] = stress
        work = work + velocity[i] * stress
    viscous[4] = work + kappa * spatial_derivative(fields[4], config, j, coefficients=D6)
    return euler, viscous


def _owned(value, owned_slice):
    return value if owned_slice is None else value[..., owned_slice, :, :]


def _fresh_memory(aux, like):
    if type(like).__module__.startswith('torch'):
        return like.new_empty(tuple(aux.shape))
    return np.empty(aux.shape, dtype=like.dtype)


def _is_torch(value):
    return type(value).__module__.startswith('torch')


def _same_storage(a, b):
    if a is None or b is None:
        return False
    if _is_torch(a):
        return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()
    return np.shares_memory(a, b)


def check_stage_request(q, aux, owned_slice, out, stage):
    """Validate caller-owned RHS output and fused auxiliary SSPRK3 stage targets.

    ``out`` receives the conservative RHS (owned cells).  ``stage`` is
    ``(k, aux0, aux_out, dt)``; the auxiliary RHS is then never materialized:
    each direction's value updates its stage register with exactly the
    expressions of :mod:`low_memory_rk` (k=1: aux_out=aux+dt*da with
    aux_out distinct from aux; k=2/3: aux_out must BE aux, updated in place
    from the read-only rollback aux0).  Returns the normalized stage index.
    """
    owned_shape = tuple(_owned(q, owned_slice).shape)
    if out is not None:
        if tuple(out.shape) != owned_shape or out.dtype != q.dtype:
            raise ValueError('RHS output buffer must match the owned conservative shape and dtype')
        if _is_torch(out) and (out.device != q.device or not out.is_contiguous()):
            raise ValueError('RHS output buffer must be contiguous on the state device')
        if _same_storage(out, q) or _same_storage(out, aux):
            raise ValueError('RHS output buffer must not alias its inputs')
    if stage is None:
        return None
    if aux is None:
        raise ValueError('A fused auxiliary stage requires the nonlinear-PML auxiliary state')
    if out is None:
        raise ValueError('A fused auxiliary stage writes the conservative RHS into an explicit output buffer')
    k, aux0, aux_out, _ = stage
    if k not in (1, 2, 3):
        raise ValueError('SSPRK3 stage index must be 1, 2 or 3')
    from .pml_compact import is_compact
    if is_compact(aux) and not all(t is None or aux.same_layout(t) for t in (aux0, aux_out)):
        raise ValueError('Compact auxiliary stage registers must share the auxiliary layout')
    if k == 1:
        if aux_out is None or aux_out is aux or _same_storage(aux_out, aux):
            raise ValueError('Stage 1 writes a distinct auxiliary register')
    elif aux_out is not aux or aux0 is None or _same_storage(aux0, aux):
        raise ValueError('Stages 2/3 update the current auxiliary register in place from a distinct rollback state')
    for tensor in (aux_out, aux0):
        if tensor is not None and (tuple(tensor.shape) != tuple(aux.shape) or tensor.dtype != aux.dtype):
            raise ValueError('Auxiliary stage registers must match the auxiliary shape and dtype')
    return k


def stage_auxiliary(k, aux0, current, value, dt):
    """The unchanged low_memory_rk stage expression for one auxiliary direction."""
    if k == 1:
        return current + dt * value
    if k == 2:
        return .75 * aux0 + .25 * (current + dt * value)
    return aux0 / 3 + (2 / 3) * (current + dt * value)


def _accumulate_compact(result, directional, q, aux, config, coefficients, j, owned_slice,
                        inviscid, k, stage, memory):
    """Region-wise ``result += contribution`` with layer-compact a_j (same per-cell sums)."""
    from .pml import _couple_energy_boxes
    boxes = aux.direction_boxes(j)
    regions = _couple_energy_boxes(directional, q, boxes, config, coefficients, j, owned_slice, inviscid)
    for index, contribution, number, value in regions:
        result[index] += contribution
        if number is None:
            continue
        current = boxes[number][2]
        if k is None:
            memory.direction_boxes(j)[number][2].copy_(value)
            continue
        aux0 = None if k == 1 else stage[1].direction_boxes(j)[number][2]
        target = stage[2].direction_boxes(j)[number][2]
        target.copy_(stage_auxiliary(k, aux0, current, value, stage[3]))


def _zero_owned_into(q, owned_slice, out):
    """``out = owned(q)*0`` with the same multiplication as the allocating path (signed zeros kept)."""
    if _is_torch(q):
        import torch
        return torch.mul(_owned(q, owned_slice), 0, out=out)
    return np.multiply(_owned(q, owned_slice), 0, out=out)


def streamed_energy_rhs(q, config, viscous_mask=None, *, coefficients=None,
                        aux=None, owned_slice=None, out=None, stage=None):
    """NumPy/eager-Torch oracle for the same direction-streaming schedule.

    Without ``out``/``stage`` fresh output buffers are allocated per call;
    inputs and previously returned derivatives cannot be modified by a later
    invocation.  With ``out`` the conservative RHS is written into that
    caller-owned buffer; with ``stage`` the auxiliary RHS is consumed
    direction by direction by the SSPRK3 stage update (see
    :func:`check_stage_request`) and ``(out, aux_out)`` is returned.
    """
    if coefficients is not None:
        from .pml import _couple_energy_direction
        if aux is None:
            raise ValueError('PML direction streaming requires auxiliary state')
        viscous_mask = coefficients.viscosity_mask
    elif stage is not None:
        raise ValueError('A fused auxiliary stage requires the nonlinear-PML operator')
    k = check_stage_request(q, aux, owned_slice, out, stage)
    from .pml_compact import is_compact
    compact = is_compact(aux)
    common = prepare_streamed_energy_fields(q, config, viscous_mask)
    fields, _, mu, _, _, _ = common
    result = _owned(q, owned_slice) * 0 if out is None else _zero_owned_into(q, owned_slice, out)
    if coefficients is None or k is not None:
        memory = None
    else:
        memory = aux.empty_like().zero_() if compact else _fresh_memory(aux, q)
    for j in range(3):
        inviscid, viscous = streamed_energy_flux(q, *common, config, j)
        high = prepare_energy_hyper(fields, config, j)
        directional = energy_direction(inviscid, viscous, high, mu, config, j)
        if compact:
            _accumulate_compact(result, directional, q, aux, config, coefficients, j, owned_slice,
                                inviscid, k, stage, memory)
            del inviscid, viscous, high, directional
            continue
        if coefficients is None:
            contribution = directional
        else:
            contribution, value = _couple_energy_direction(
                directional, q, aux[j], config, coefficients, j, owned_slice, inviscid)
            target = memory if k is None else stage[2]
            if k is not None:
                value = stage_auxiliary(k, None if k == 1 else stage[1][j], aux[j], value, stage[3])
            if _is_torch(q):
                target[j].copy_(value)
            else:
                target[j] = value
        # Left-associated zero + x + y + z as in energy_viscosity.energy_rhs, writing only fresh output.
        result += contribution
        del inviscid, viscous, high, directional, contribution
    if coefficients is None:
        return result
    return (result, memory) if k is None else (result, stage[2])


def make_compiled_streamed_energy_rhs(config, viscous_mask=None, *,
                                      coefficients=None, owned_slice=None):
    """Compile each materialization boundary and write fresh owned outputs.

    Directional fluxes and high differences remain separate compiled calls,
    so nested derivatives are never expanded into a single giant stencil.
    No device synchronization, precision reduction or graph fallback is added.
    """
    import torch
    if coefficients is not None:
        from .pml import _couple_energy_direction
        viscous_mask = coefficients.viscosity_mask
    if getattr(config, 'mesh', None) is not None:
        # Stretched mesh: fill the device metric cache before tracing (compiled code only looks it up).
        from .mesh import prepare_mesh_metrics
        prepare_mesh_metrics(config, torch.empty(0, dtype=torch.float64, device=config.device))
    options = ({'cpp.max_horizontal_fusion_size': 1, 'max_fusion_size': 1}
               if str(config.device).startswith('cpu') else None)
    prepare = torch.compile(lambda q: prepare_streamed_energy_fields(q, config, viscous_mask),
                            fullgraph=True)
    # Separate lambda code objects retain the reference's cache discipline.
    fluxes = (
        torch.compile(lambda q,f,p,m,g,d,k: streamed_energy_flux(q,f,p,m,g,d,k,config,0), fullgraph=True, options=options),
        torch.compile(lambda q,f,p,m,g,d,k: streamed_energy_flux(q,f,p,m,g,d,k,config,1), fullgraph=True, options=options),
        torch.compile(lambda q,f,p,m,g,d,k: streamed_energy_flux(q,f,p,m,g,d,k,config,2), fullgraph=True, options=options))
    gradients = (
        torch.compile(lambda f: prepare_energy_hyper(f,config,0), fullgraph=True),
        torch.compile(lambda f: prepare_energy_hyper(f,config,1), fullgraph=True),
        torch.compile(lambda f: prepare_energy_hyper(f,config,2), fullgraph=True))

    def finish(euler, viscous, high, mu, q, auxiliary, output, memory, j):
        directional = energy_direction(euler, viscous, high, mu, config, j)
        if coefficients is None:
            output.add_(directional)
        else:
            contribution, value = _couple_energy_direction(
                directional, q, auxiliary, config, coefficients, j, owned_slice, euler)
            output.add_(contribution)
            memory.copy_(value)

    def finish_stage(euler, viscous, high, mu, q, auxiliary, output, target, aux0, dt, j, k):
        """Fused PML coupling and auxiliary SSPRK3 stage: no auxiliary RHS buffer.

        k=1 writes the distinct register ``target``; k=2/3 update
        ``auxiliary`` in place (each cell reads its old value first).
        """
        directional = energy_direction(euler, viscous, high, mu, config, j)
        contribution, value = _couple_energy_direction(
            directional, q, auxiliary, config, coefficients, j, owned_slice, euler)
        output.add_(contribution)
        updated = stage_auxiliary(k, aux0, auxiliary, value, dt)
        (target if k == 1 else auxiliary).copy_(updated)

    def finish_compact(euler, viscous, high, mu, q, output, views, targets, aux0s, dt, j, k, intervals):
        """Layer-compact a_j: region-wise accumulation and box-local stage/memory writes."""
        from .pml import _couple_energy_boxes
        directional = energy_direction(euler, viscous, high, mu, config, j)
        boxes = [(lo, hi, view) for (lo, hi), view in zip(intervals, views)]
        regions = _couple_energy_boxes(directional, q, boxes, config, coefficients, j, owned_slice, euler)
        for index, contribution, number, value in regions:
            output[index].add_(contribution)
            if number is None:
                continue
            if k is None:
                targets[number].copy_(value)
            elif k == 1:
                targets[number].copy_(stage_auxiliary(1, None, views[number], value, dt))
            else:
                views[number].copy_(stage_auxiliary(k, aux0s[number], views[number], value, dt))

    finishes = (
        torch.compile(lambda e,v,g,m,q,a,o,d: finish(e,v,g,m,q,a,o,d,0), fullgraph=True, options=options),
        torch.compile(lambda e,v,g,m,q,a,o,d: finish(e,v,g,m,q,a,o,d,1), fullgraph=True, options=options),
        torch.compile(lambda e,v,g,m,q,a,o,d: finish(e,v,g,m,q,a,o,d,2), fullgraph=True, options=options))
    compact_finishes = None if coefficients is None else (
        torch.compile(lambda e,v,g,m,q,o,w,t,a0,dt,k,iv: finish_compact(e,v,g,m,q,o,w,t,a0,dt,0,k,iv), fullgraph=True, options=options),
        torch.compile(lambda e,v,g,m,q,o,w,t,a0,dt,k,iv: finish_compact(e,v,g,m,q,o,w,t,a0,dt,1,k,iv), fullgraph=True, options=options),
        torch.compile(lambda e,v,g,m,q,o,w,t,a0,dt,k,iv: finish_compact(e,v,g,m,q,o,w,t,a0,dt,2,k,iv), fullgraph=True, options=options))
    # Stage index k is a Python int: Dynamo specializes one graph per stage.
    stage_finishes = None if coefficients is None else (
        torch.compile(lambda e,v,g,m,q,a,o,t,a0,dt,k: finish_stage(e,v,g,m,q,a,o,t,a0,dt,0,k), fullgraph=True, options=options),
        torch.compile(lambda e,v,g,m,q,a,o,t,a0,dt,k: finish_stage(e,v,g,m,q,a,o,t,a0,dt,1,k), fullgraph=True, options=options),
        torch.compile(lambda e,v,g,m,q,a,o,t,a0,dt,k: finish_stage(e,v,g,m,q,a,o,t,a0,dt,2,k), fullgraph=True, options=options))

    fused = bool(getattr(config, 'fused_energy_kernels', False))
    fused_prepare = prepare
    cute_init = False
    if fused:
        if getattr(config, 'energy_kernel_backend', 'triton') == 'cute_dsl':
            # CuTe DSL: shared-field preparation and direction kernels (core3d/prepare_cute.py,
            # core3d/energy_cute.py); same operators, FMA-level round-off differences only.
            from .energy_cute import fused_energy_direction
            from .prepare_cute import prepare_streamed_energy_fields_cute
            # strain=True: the prepare writes the symmetric strain S_ij = G_ij + G_ji (6 planes) that the CuTe
            # direction kernels consume instead of the 9-plane gradient (same bits, fewer bytes both ways).
            from . import energy_cute as _energy_cute
            from .prepare_cute import prepare_mode

            def _lean():
                # lean: the K and kappa planes are dead stores when every direction / slab type of the energy
                # schedule forms them in-kernel (letters U and A); the split prepare then skips them.
                table = _energy_cute._schedule_table()
                return prepare_mode() == 'split' and all('U' in e and 'A' in e for entries in table.values()
                                                         for e in entries)

            fused_prepare = lambda q: prepare_streamed_energy_fields_cute(q, config, viscous_mask,  # noqa: E731
                                                                          strain=True, lean=_lean())
            # The x kernel forms out = owned(q) * 0 itself (init=True; bit-identical, one pass fewer).
            cute_init = True
        else:
            from .energy_triton import fused_energy_direction

    def boxes_of(state, j, compact):
        """(lo, hi, view) boxes of one auxiliary direction; a dense direction is one box."""
        if state is None:
            return None
        if compact:
            return state.direction_boxes(j)
        view = state[j]
        return [(0, view.shape[3 - j], view)]

    def evaluate_fused(q, aux, output, memory, stage, k, compact):
        common = fused_prepare(q)
        for j in range(3):
            pml = None
            if coefficients is not None:
                pml = {'sigma': coefficients.sigma[j], 'beta': float(coefficients.beta[j]),
                       'reference': coefficients.reference, 'aux': boxes_of(aux, j, compact)}
                if k is None:
                    pml['memory'] = boxes_of(memory, j, compact)
                elif k == 1:
                    pml['stage'] = (1, None, boxes_of(stage[2], j, compact), stage[3])
                else:
                    pml['stage'] = (k, boxes_of(stage[1], j, compact), None, stage[3])
            if cute_init and j == 0:
                fused_energy_direction(q, common, config, j, owned_slice=owned_slice, out=output, pml=pml,
                                       check_layout=False, init=True)
            else:
                fused_energy_direction(q, common, config, j, owned_slice=owned_slice, out=output, pml=pml,
                                       check_layout=False)

    def evaluate(q, aux=None, *, out=None, stage=None):
        if stage is not None and coefficients is None:
            raise ValueError('A fused auxiliary stage requires the nonlinear-PML operator')
        k = check_stage_request(q, aux, owned_slice, out, stage)
        from .pml_compact import is_compact
        compact = is_compact(aux)
        if fused and cute_init:
            # Contents are overwritten by the first (x) direction kernel: out = owned(q) * 0 + contribution.
            if out is None:
                import torch
                output = torch.empty_like(_owned(q, owned_slice), memory_format=torch.contiguous_format)
            else:
                output = out
        else:
            output = _owned(q, owned_slice) * 0 if out is None else _zero_owned_into(q, owned_slice, out)
        if coefficients is None or k is not None:
            memory = None
        else:
            memory = aux.empty_like().zero_() if compact else _fresh_memory(aux, q).zero_()
        if fused:
            evaluate_fused(q, aux, output, memory, stage, k, compact)
            if coefficients is None:
                return output
            return (output, memory) if k is None else (output, stage[2])
        common = prepare(q)
        fields, _, mu, _, _, _ = common
        for j in range(3):
            euler, viscous = fluxes[j](q, *common)
            high = gradients[j](fields)
            if compact:
                boxes = aux.direction_boxes(j)
                intervals = tuple((lo, hi) for lo, hi, _ in boxes)
                views = [view for _, _, view in boxes]
                if k is None:
                    targets = [view for _, _, view in memory.direction_boxes(j)]
                elif k == 1:
                    targets = [view for _, _, view in stage[2].direction_boxes(j)]
                else:
                    targets = None
                aux0s = None if k in (None, 1) else [view for _, _, view in stage[1].direction_boxes(j)]
                compact_finishes[j](euler, viscous, high, mu, q, output, views, targets, aux0s,
                                    None if k is None else stage[3], k, intervals)
            elif k is None:
                finishes[j](euler, viscous, high, mu, q,
                            None if aux is None else aux[j], output,
                            None if memory is None else memory[j])
            else:
                stage_finishes[j](euler, viscous, high, mu, q, aux[j], output,
                                  stage[2][j] if k == 1 else None,
                                  None if k == 1 else stage[1][j], stage[3], k)
            del euler, viscous, high
        if coefficients is None:
            return output
        return (output, memory) if k is None else (output, stage[2])

    evaluate.supports_fused_stage = coefficients is not None
    return evaluate
