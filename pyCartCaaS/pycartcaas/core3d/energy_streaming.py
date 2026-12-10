"""Direction-at-a-time execution of the unchanged energy-stable operators.

This module changes materialization and output ownership, not a stencil,
coefficient, constitutive law, PML source or summation order.  The historical
preparation exports 36 full scalar planes (30 fluxes, five fields and mu).
The shared preparation here exports 18; only one ten-plane flux pair is live
at a time.  High differences remain materialized before adjoint differences.

The schedule is opt-in and has not been performance-qualified on GPUs.  A
smaller explicit working set is not a measurement of allocator peak/speedup.
"""
from __future__ import annotations

import numpy as np

from .energy_viscosity import D6, _stack, energy_direction, prepare_energy_hyper
from .numerics import spatial_derivative, viscosity
from .state import primitive


def prepare_streamed_energy_fields(q, config, viscous_mask=None):
    """Materialize shared values using the original pointwise operation order."""
    rho, velocity, pressure = primitive(q, config.gamma)
    temperature = config.gamma * pressure / rho
    mu = viscosity(temperature, config)
    if viscous_mask is not None:
        mu = mu * viscous_mask
    kappa = mu / ((config.gamma - 1) * config.prandtl)
    gradient = [[spatial_derivative(velocity[i], config, j, coefficients=D6)
                 for j in range(3)] for i in range(3)]
    if getattr(config, 'les_model', 'none') != 'none':
        # Explicit LES: mu_eff = mu + mu_t (masked like mu), kappa_eff = mu_eff / ((gamma - 1) Pr).
        from .sgs import effective_viscosity
        mu, kappa = effective_viscosity(rho, mu, gradient, config, viscous_mask)
    divergence = sum(gradient[i][i] for i in range(3))
    kinetic = .5 * (velocity * velocity).sum(axis=0)
    fields = _stack([velocity[0], velocity[1], velocity[2], kinetic, temperature], q)
    packed_gradient = _stack([_stack(row, q) for row in gradient], q)
    return fields, pressure, mu, packed_gradient, divergence, kappa


def streamed_energy_flux(q, fields, pressure, mu, gradient, divergence, kappa,
                         config, direction):
    """One original Euler/positive-viscous pair, including the original D6(T)."""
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


def _field_pitched(out):
    """The three spatial axes are packed; only the stride between fields may include a gap."""
    _, z, y, x = out.shape
    return out.stride()[1:] == (y*x, x, 1) and out.stride(0) >= z*y*x


def check_stage_request(q, aux, owned_slice, out, stage, *, allow_field_pitch=False):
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
        if _is_torch(out) and (out.device != q.device or not (
                out.is_contiguous() or (allow_field_pitch and _field_pitched(out)))):
            raise ValueError('RHS output buffer must have a supported contiguous layout on the state device')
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
    """``out = owned(q)*0`` with the original operation (signed zeros kept)."""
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
    k = check_stage_request(q, aux, owned_slice, out, stage, allow_field_pitch=True)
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
        # Original left-associated zero + x + y + z, writing only fresh output.
        result += contribution
        del inviscid, viscous, high, directional, contribution
    if coefficients is None:
        return result
    return (result, memory) if k is None else (result, stage[2])


def make_compiled_streamed_energy_rhs(config, viscous_mask=None, *,
                                      coefficients=None, owned_slice=None, owned_xy=None):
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
            from .sgs import les_active
            import os

            def _lean():
                # lean: the K and kappa planes are dead stores when every direction / slab type of the energy
                # schedule forms them in-kernel (letters U and A); the split prepare then skips them.
                table = _energy_cute._schedule_table()
                return prepare_mode() == 'split' and all('U' in e and 'A' in e for entries in table.values()
                                                         for e in entries)

            def fused_prepare(q, input_source=None, reference_proof=False, private_tile=False, private_unit=False, stress_lease=None, host_joint=False, material_mode=None, stress_footprint=()):
                split = les_active(config) or prepare_mode() == 'split'
                omit_pressure = split and os.getenv('PCC_CUTE_PRESSURE_RECOMPUTE', '0') == '1'
                stress = split and os.getenv('PCC_CUTE_STORED_STRESS', '0') == '1'
                lean=_lean()
                compact_fields=(os.getenv('PCC_CUTE_PRIMITIVE_STORAGE')=='centered_fp32' and lean and
                                stress and omit_pressure and not reference_proof and not private_unit)
                return prepare_streamed_energy_fields_cute(q, config, viscous_mask, strain=True, lean=lean,
                                                           compact_fields=compact_fields,
                                                           omit_pressure=omit_pressure, stress=stress, _stress_lease=stress_lease, _private_stress_footprint=stress_footprint,
                                                           compact_stress=stress and os.getenv('PCC_CUTE_STRESS_STORAGE')=='fp32',
                                                           input_source=input_source, reference_proof=reference_proof,
                                                           _private_reference_tile=private_tile, _private_unit_velocity=private_unit,
                                                           _host_joint=host_joint, _private_material_mode=material_mode, _private_mu_tag=os.getenv('PCC_CUTE_EFFECTIVE_MU_TAG')=='1')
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

    from .stress_scratch import StressScratch
    stress_scratch=StressScratch()
    from .reference_tile_policy import ReferenceTilePolicy
    reference_policy=ReferenceTilePolicy()
    def evaluate_fused(q, aux, output, memory, stage, k, compact, conservative_rk, owned_aux=None,
                       input_source=None, policy_admission=None):
        if (cute_init and stage is not None and owned_xy is not None
                and (os.getenv('PCC_CUTE_REFERENCE_STRESS_REUSE')=='1' or os.getenv('PCC_CUTE_REFERENCE_PRIMITIVE_REUSE')=='1')):
            with stress_scratch.borrow(q) as lease:
                return evaluate_fused_body(q,aux,output,memory,stage,k,compact,conservative_rk,owned_aux,input_source,lease,policy_admission)
        return evaluate_fused_body(q,aux,output,memory,stage,k,compact,conservative_rk,owned_aux,input_source,None,policy_admission)

    def evaluate_fused_body(q,aux,output,memory,stage,k,compact,conservative_rk,owned_aux,input_source,stress_lease,policy_admission):
        from .nvtx import nvtx_range
        # Only private Cartesian RK tile calls consume a restricted rectangle.
        launch_window = {'owned_xy': owned_xy} if cute_init and stage is not None and owned_xy is not None else {}
        proof = 0
        if cute_init and stage is not None and owned_xy is not None and coefficients is not None:
            proof = {'1': 1, '2': 2, '3': 3, '4': 4}.get(os.environ.get('PCC_CUTE_REFERENCE_PROOF'), 0)
            if proof:
                from .pml import transported_axes
                if coefficients.incident is not None or transported_axes(coefficients.global_config):
                    proof = 0
                elif (os.environ.get('PCC_CUTE_REFERENCE_OUTSIDE_PML') != '1'
                      and os.environ.get('PCC_CUTE_REFERENCE_PML') != '1' and compact
                      and all((owned_aux[j][0] if owned_aux is not None else aux.boxes[j]) for j in range(3))):
                    proof = 0
                if proof and os.getenv('PCC_CUTE_REFERENCE_BOUNDARY_AXES') in ('1','2','3'):
                    # Restrict only attempts at proving freestream. Every stored
                    # word, material and halo still has to pass the device test.
                    spans=(owned_xy[:2],owned_xy[2:],(0,output.shape[1]))
                    if owned_aux is not None:
                        rows=tuple(row[0] for row in owned_aux)
                    elif compact:
                        rows=tuple(tuple((b.lo,b.hi) for b in boxes) for boxes in aux.boxes)
                    else:
                        rows=()
                    axes=sum(any(lo<end and hi>start for lo,hi,*_ in boxes)
                             for boxes,(start,end) in zip(rows,spans))
                    if axes<int(os.environ['PCC_CUTE_REFERENCE_BOUNDARY_AXES']):
                        proof=0
        # Only this immediate sequence of all three native directions may leave
        # the omitted stress/gradient outputs uninitialized on a proven tile.
        policy_mode=os.getenv('PCC_CUTE_REFERENCE_TILE_POLICY') if proof else None
        sampled=(proof and os.getenv('PCC_CUTE_REFERENCE_CTA_MAP')=='1' and (
                 policy_mode=='tiered' or (policy_mode=='sampled' and os.getenv('PCC_CUTE_REFERENCE_TILE')!='1')))
        if sampled and not (reference_policy.admit(q) if policy_admission is None else policy_admission):
            proof=0
        private_tile = False
        if (proof and os.getenv('PCC_CUTE_REFERENCE_TILE')=='1' and os.getenv('PCC_CUTE_REFERENCE_PML')=='1'
                and (policy_mode!='tiered' or reference_policy.whole)
                and (not _energy_cute.fast_division_active() or os.getenv('PCC_CUTE_REFERENCE_TILE_ACTIVE')=='1')):
            # This reduction includes every Q/material word, all ghost rows and all
            # physical metrics. The whole tile therefore satisfies the same ordinary
            # bounds as each full-CTA native reference vote, including clipped lanes.
            private_tile = all(set('BUA').issubset(entry) for modes in _energy_cute._schedule_table().values()
                               for entry in modes)
            if (private_tile and os.getenv('PCC_CUTE_REFERENCE_ANCHOR')=='1'
                    and os.getenv('PCC_CUTE_REFERENCE_SPARSE_XY')=='1'
                    and os.getenv('PCC_CUTE_REFERENCE_PRECHECK')=='1'):
                # This private set of three sparse epilogues derives velocity
                # and pressure from the same proved Q anchor without A's fields.
                private_tile=2
        private_unit = ({'1':1,'2':2}.get(os.getenv('PCC_CUTE_UNIT_VELOCITY'),0)
                        if cute_init and stage is not None and owned_xy is not None and input_source is None else 0)
        if (cute_init and stage is not None and owned_xy is not None and input_source is None and not proof
                and os.getenv('PCC_CUTE_DENSITY_STAGING') in ('pointer','pointer_temp')):
            private_unit=2
        if (cute_init and stage is not None and owned_xy is not None and input_source is None
                and not proof and not private_unit and os.getenv('PCC_CUTE_TRANSVERSE_STAGING') in ('all','yz','y','z')
                and (os.getenv('PCC_CUTE_TRANSVERSE_BULK')!='1' or
                     min(owned_xy[1]-owned_xy[0],owned_xy[3]-owned_xy[2],output.shape[1])>=24)):
            private_unit=(4 if os.getenv('PCC_CUTE_TRANSVERSE_VELOCITY')=='compact'
                          and os.getenv('PCC_CUTE_DENSITY_STAGING','0') in ('','0') else 3)
        joint_allowed=(private_tile==2 and proof in (1,3) and owned_aux is not None
                       and os.environ.get('PCC_CUTE_REFERENCE_JOINT_PML')=='1')
        if joint_allowed:
            from . import joint_reference_pml
            joint_allowed=joint_reference_pml.independent(owned_aux)
        if joint_allowed and input_source is not None and os.getenv('PCC_CUTE_REFERENCE_STRIDED_SCAN')=='1':
            from .prepare_cute import _PackedInput
            # Only this solver-owned temporary may be left at five anchor
            # words. Public dense inputs and borrowed views retain every word.
            if type(input_source) is _PackedInput and input_source.dense is q:
                private_tile=3
        host_joint=joint_allowed and os.getenv('PCC_CUTE_REFERENCE_JOINT_DISPATCH')=='host'
        with nvtx_range("fluid:prepare"):
            footprint=()
            if (os.getenv('PCC_CUTE_STRESS_FOOTPRINT')=='1' and cute_init and stage is not None
                    and conservative_rk is not None and owned_xy is not None and not proof and not private_unit
                    and input_source is None and os.getenv('PCC_CUDA_MATERIAL_POOL','0') in ('','0')
                    and os.getenv('PCC_CUTE_DIRECTION_BRICKS','0') in ('','0')
                    and os.getenv('PCC_CUTE_DIRECTION_TMA','0') in ('','0')):
                from .stress_footprint import native_window
                footprint=native_window(q,owned_xy,owned_slice)
            if footprint:
                common=fused_prepare(q,input_source,proof,private_tile,private_unit,stress_lease,stress_footprint=footprint)
            else:
                material_mode=(os.getenv('PCC_CUDA_MATERIAL_POOL') if cute_init and stage is not None
                               and owned_xy is not None and q.numel() >= (1 << 20) else None)
                if material_mode in ('plain','compressed'):
                    common=fused_prepare(q,input_source,proof,private_tile,private_unit,stress_lease,host_joint,material_mode)
                else:
                    common = (fused_prepare(q, input_source, proof, private_tile,private_unit,stress_lease,host_joint) if cute_init else fused_prepare(q))
        if sampled and proof:
            reference_policy.record(q,common,whole=bool(private_tile))
        if (private_tile and getattr(common[0], '_pcc_reference_tile', False)
                and (os.getenv('PCC_CUTE_REFERENCE_SPARSE_XY')=='1' or getattr(common[0],'_pcc_host_joint_proven',False))):
            # X/Y partial values are private until Z finishes the complete sum.
            # Per-axis PML coordinates match the native auxiliary box checks.
            rows = [owned_aux[j][0] if owned_aux is not None else boxes_of(aux,j,compact) for j in (0,1)]
            common[0]._pcc_reference_xy_boxes = tuple(tuple((lo,hi) for lo,hi,_ in row) for row in rows)
        if (cute_init and stage is not None and owned_xy is not None and not proof
                and common[4] is None and common[1] is None and getattr(common[0], '_pcc_primitive_centers',None) is None
                and ((not private_unit and os.getenv('PCC_CUTE_DENSITY_STAGING') in ('1','density_temp')) or
                     (getattr(common[0],'_pcc_unit_velocity_mode',0)==2 and os.getenv('PCC_CUTE_DENSITY_STAGING') in ('pointer','pointer_temp')))):
            # These four fields were just prepared from this exact private Q; public callers may supply
            # independent flux inputs and continue to consume those fields verbatim.
            from weakref import ref
            common[0]._pcc_density_staging_q=ref(q)
            kind=2 if private_unit==2 else 1
            if (config.gamma-1.)+1.==config.gamma and os.getenv('PCC_CUTE_DENSITY_STAGING') in ('density_temp','pointer_temp'):
                kind+=2
            common[0]._pcc_density_staging_kind=kind
        if (cute_init and stage is not None and owned_xy is not None and not proof
                and os.getenv('PCC_CUTE_COUPLED_LAPLACE') in ('y','z','yz','xyz')):
            from weakref import ref
            common[0]._pcc_coupled_laplacian_q=ref(q)
        brick_schedule=os.getenv('PCC_CUTE_DIRECTION_BRICKS')
        if (brick_schedule and brick_schedule!='0' and cute_init and owned_xy is not None and conservative_rk is not None
                and not proof and compact and coefficients is not None and coefficients.incident is None
                and not hasattr(output,'_pcc_partial_destination')):
            # Nonempty current or rollback PML boxes need their original three ordered updates.
            from . import direction_bricks
            if direction_bricks.has_empty_auxiliary(aux,stage,owned_aux):
                if direction_bricks.run(_energy_cute,q,common,config,output,owned_slice,owned_xy,conservative_rk,
                                     brick_schedule,os.getenv('PCC_CUTE_SHARED_ARGS'),nvtx_range):
                    return
        if cute_init:
            if proof:
                launch_window['_reference_proof'] = proof
            shared_mode = os.environ.get('PCC_CUTE_SHARED_ARGS')
            partial = hasattr(output,'_pcc_partial_destination')
            if shared_mode in ('1','2') or partial:
                launch_window['_shared'] = _energy_cute._common_launch(q, common, owned_slice, output,
                                                                     cache_runtime=(shared_mode == '2'),private_partial=partial)
        joint=None
        if (joint_allowed and getattr(common[0],'_pcc_prechecked',False)
                and getattr(common[0],'_pcc_reference_xy_boxes',None)):
            joint=[]
            launch_window['_joint_reference']=joint
        for j in range(3):
            pml = None
            if coefficients is not None:
                current = boxes_of(aux, j, compact) if owned_aux is None else owned_aux[j][0]
                pml = {'sigma': coefficients.sigma[j], 'beta': float(coefficients.beta[j]),
                       'reference': coefficients.reference, 'aux': current}
                if owned_aux is not None:
                    partner, pitches = owned_aux[j][1:]
                    pml['_row_pitches'] = pitches
                    pml['stage'] = (k, None if k == 1 else partner, partner if k == 1 else None, stage[3])
                elif k is None:
                    pml['memory'] = boxes_of(memory, j, compact)
                elif k == 1:
                    pml['stage'] = (1, None, boxes_of(stage[2], j, compact), stage[3])
                else:
                    pml['stage'] = (k, boxes_of(stage[1], j, compact), None, stage[3])
            with nvtx_range(f"fluid:direction_{'xyz'[j]}"):
                if j == 2 and conservative_rk is not None:
                    launch_window['conservative_rk'] = conservative_rk
                if cute_init and j == 0:
                    fused_energy_direction(q, common, config, j, owned_slice=owned_slice, out=output, pml=pml,
                                           check_layout=False, init=True, **launch_window)
                else:
                    fused_energy_direction(q, common, config, j, owned_slice=owned_slice, out=output, pml=pml,
                                           check_layout=False, **launch_window)
        if joint is not None:
            reference=None
            if os.getenv('PCC_CUTE_REFERENCE_PML_FLUX_TABLE')=='1':
                from .pml import reference_vector
                reference=tuple(map(float,reference_vector(config)))
            joint_reference_pml.run(joint,owned_aux,q,output,owned_xy,stage,conservative_rk,reference)

    def evaluate(q, aux=None, *, out=None, stage=None, rk_output=None, owned_aux=None, input_source=None, _cartesian_graph=None, _private_rhs_partial=False):
        if stage is not None and coefficients is None:
            raise ValueError('A fused auxiliary stage requires the nonlinear-PML operator')
        k = check_stage_request(q, aux, owned_slice, out, stage, allow_field_pitch=(not fused or cute_init))
        conservative_rk = None
        if rk_output is not None:
            if not cute_init or k is None or out is None:
                raise ValueError('Conservative RK output needs a CuTe fused stage and partial RHS')
            if any(_same_storage(rk_output[1], a) for a in (aux,stage[1],stage[2]) if a is not None):
                raise ValueError('The conservative destination must be independent of PML registers')
            from .energy_cute import conservative_epilogue
            conservative_rk = conservative_epilogue(q, out, owned_xy, stage, rk_output)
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
        if owned_aux is not None and not (cute_init and k is not None and compact and owned_xy is not None):
            raise ValueError('Strided rank PML requires a private owned CuTe stage')
        if input_source is not None:
            if k is None or not cute_init:
                raise ValueError('Fused Cartesian tile packing needs a native lean CuTe stage')
            registers = [out, aux, *stage[1:], *(rk_output or ())]
            for current, partner, _ in owned_aux or ():
                registers.extend(view for _, _, view in (*current, *partner))
            if any(_same_storage(q, value) for value in registers):
                raise ValueError('The dense packed tile must be independent of all stage registers')
        if (_private_rhs_partial and cute_init and conservative_rk is not None and _cartesian_graph is None
                and os.getenv('PCC_CUTE_RHS_PARTIAL') in ('fp32','highword','signed-zero')
                and os.getenv('PCC_CUTE_REFERENCE_PROOF','0')=='0'):
            # Exclusive direct Cartesian stage: external callers still receive native FP64 RHS.
            # Only Z publishes the flow; its FP64 destination temporarily holds any exceptional partial.
            import torch
            partial_kind=os.getenv('PCC_CUTE_RHS_PARTIAL')
            output=q.new_empty(output.shape,dtype=torch.uint8 if partial_kind=='signed-zero' else torch.float32)
            output._pcc_partial_destination = conservative_rk
            output._pcc_partial_mode = {'fp32':1,'highword':2,'signed-zero':3}[partial_kind]
        if fused:
            policy_admission=None
            graph_tier=None
            if (_cartesian_graph is not None and cute_init and
                    os.getenv('PCC_CUTE_REFERENCE_GRAPH_TIER') in ('whole','stable') and
                    os.getenv('PCC_CUTE_REFERENCE_TILE_POLICY')=='tiered'):
                include_low=os.environ['PCC_CUTE_REFERENCE_GRAPH_TIER']=='stable'
                policy_admission, persistent_schedule=reference_policy.admit_graph(q,include_low=include_low)
                if persistent_schedule and include_low:
                    graph_tier='whole' if policy_admission else 'low'
                if not persistent_schedule:
                    _cartesian_graph=None
            if _cartesian_graph is None:
                evaluate_fused(q, aux, output, memory, stage, k, compact, conservative_rk, owned_aux,
                               input_source, policy_admission)
            else:
                def run():
                    evaluate_fused(q,aux,output,memory,stage,k,compact,conservative_rk,owned_aux,
                                   input_source,policy_admission)
                extra=(input_source,) if input_source is not None else ()
                options={'policy_tier':graph_tier} if graph_tier is not None else {}
                if not _cartesian_graph.run(run,q,output,aux,stage,conservative_rk,owned_aux,owned_xy,*extra,**options):
                    run()
            if conservative_rk is not None:
                return rk_output[1], stage[2]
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
    evaluate.supports_conservative_rk = cute_init and coefficients is not None
    evaluate.input_pack_available = lambda: bool(cute_init and coefficients is not None and _lean())
    return evaluate
