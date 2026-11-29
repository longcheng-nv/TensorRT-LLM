"""2D single-rank body motion: prescribed oscillation (``body_moving_flag=1``) and spring-coupled
motion driven by the force coefficients (``body_moving_flag=2``)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .config import CaseConfig2D
from .ib import IBData, begin_step_force, surface_geometry


@dataclass
class BodyMovingState:
    initial_points: np.ndarray
    position: np.ndarray = field(default_factory=lambda: np.zeros(3))
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    acceleration: np.ndarray = field(default_factory=lambda: np.zeros(3))
    start_flag: int = 0


def initialize_body_motion(ib: IBData) -> BodyMovingState:
    return BodyMovingState(initial_points=ib.points.copy())


def apply_body_moving(
    ib: IBData,
    motion: BodyMovingState,
    config: CaseConfig2D,
    *,
    time: float,
    dt: float,
    cl: float,
    cd: float,
) -> tuple[float, float]:
    """Update shapes/normals/surface velocity for ``body_moving_flag`` 1 or 2.

    Also the per-step host hook of the IB chain: the eager solver calls it at
    the start of EVERY step (moving body or not), so the per-point force
    accumulation of ``ib.step_force_x/y`` is opened (zeroed) here. The
    CUDA-graph replay path never reaches this function; see
    ``ib.begin_step_force``.
    """

    begin_step_force(ib)
    inertial_x = 0.0
    inertial_y = 0.0
    if config.body_moving_flag == 0 or time < config.body_start_time:
        return inertial_x, inertial_y

    if config.body_moving_flag == 1:
        omega = 2.0 * np.pi * config.fratio * config.f0
        phase_time = time - config.body_start_time
        displacement = config.aratio * np.sin(omega * phase_time)
        velocity_y = config.aratio * omega * np.cos(omega * phase_time)
        ib.points[:, :] = motion.initial_points
        ib.points[:, 1] = motion.initial_points[:, 1] + displacement
        ib.surf_uvw[:, :] = 0.0
        ib.surf_uvw[:, 1] = velocity_y
        motion.position[:] = 0.0
        motion.velocity[:] = 0.0
        motion.acceleration[:] = 0.0
        motion.position[1] = displacement
        motion.velocity[1] = velocity_y
        if config.mach != 0.0:
            # Inertia of the fictitious interior fluid displaced with the body:
            # inertial_y = -A * omega**2 * aratio * sin(omega t') * 2/Ma**2 with
            # omega = 2 pi fratio f0, t' = time - body_start_time and the
            # area A. Default ("legacy" convention, ``ib.inertial_area`` None):
            # A = 0.25*pi, the area of the D=1 cylinder, for every body.
            # Opt-in (``ib.inertial_area``,
            # e.g. ``config.inertial_area="geometric"``): the displaced area of
            # the actual body - pi R^2 for other radii, the shoelace area of a
            # shape file (1.0 for the thesis's oscillating square cylinder of
            # side 1, thesis case D3).
            if ib.inertial_area is None:
                inertial_y = -0.25 * np.pi * omega * omega * config.aratio * np.sin(omega * phase_time) * 2.0 / config.mach**2
            else:
                inertial_y = -ib.inertial_area * omega * omega * config.aratio * np.sin(omega * phase_time) * 2.0 / config.mach**2
    else:
        dt0 = dt * config.mach
        if dt0 == 0.0:
            return inertial_x, inertial_y
        # The spring-coupled motion genuinely depends on the previous step's
        # forces; this is the one place the deferred backend force scalars
        # must be materialized on the host.
        cl = float(cl)
        cd = float(cd)
        fnx = 1.0 / config.ux_reduced
        fny = 1.0 / config.uy_reduced
        k_coeff = np.array([(2.0 * np.pi * fnx) ** 2, (2.0 * np.pi * fny) ** 2])
        c_coeff = np.array([4.0 * np.pi * fnx * config.cx_sigma, 4.0 * np.pi * fny * config.cy_sigma])
        r_coeff = np.array([2.0 * cd / (np.pi * config.m_ratio), 2.0 * cl / (np.pi * config.m_ratio)])
        if motion.start_flag == 0:
            motion.acceleration[:2] = r_coeff - c_coeff * motion.velocity[:2] - k_coeff * motion.position[:2]
            motion.start_flag = 1
        accel_new = (
            r_coeff
            - k_coeff * motion.position[:2]
            - (c_coeff + dt0 * k_coeff) * motion.velocity[:2]
            - (0.5 * c_coeff * dt0 + dt0 * dt0 * k_coeff / 4.0) * motion.acceleration[:2]
        ) / (1.0 + 0.5 * c_coeff * dt0 + k_coeff * dt0 * dt0 / 4.0)
        velocity_new = motion.velocity[:2] + (motion.acceleration[:2] + accel_new) * dt0 / 2.0
        position_new = (
            motion.position[:2]
            + dt0 * motion.velocity[:2]
            + (motion.acceleration[:2] + accel_new) * dt0 * dt0 / 4.0
        )
        motion.acceleration[:2] = accel_new
        motion.velocity[:2] = velocity_new
        motion.position[:2] = position_new
        ib.points[:, :2] = motion.initial_points[:, :2] + motion.position[:2]
        ib.surf_uvw[:, :] = 0.0
        ib.surf_uvw[:, 0] = motion.velocity[0] * config.mach
        ib.surf_uvw[:, 1] = motion.velocity[1] * config.mach

    _refresh_geometry(ib, config)
    # The boundary moved, so the cached spreading operator (assembled from the
    # previous point positions) and the device-side normals/surface-velocity
    # copies are stale. Invalidate both so the next forcing call rebuilds them
    # from the current geometry: the weights always match the moved points.
    ib.spread = None
    ib.spread_t = None
    ib.dev.clear()
    return float(inertial_x), float(inertial_y)


def _refresh_geometry(ib: IBData, config: CaseConfig2D) -> None:
    """Recompute normals/cell lengths from the moved points (the
    ``ib.surface_geometry`` step shared with ``ib.models_2d``).
    ``config.shape_closed=False`` (zero-thickness shapes such as the thesis
    flat plates) selects the open-curve end-point treatment; see
    ``ib.surface_geometry`` for the geometry and for why the Euler
    normal-only solve is invariant to the sign of the normals."""

    surface_geometry(
        ib.points,
        ib.points_per_body,
        closed=bool(config.shape_closed),
        normals=ib.normals,
        cell_s=ib.cell_s,
    )
