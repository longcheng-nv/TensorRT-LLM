"""Case configuration of the strict single-rank 2D solver path (``CaseConfig2D``)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


MeshMode = Literal["uniform", "stretched"]


@dataclass(frozen=True)
class CaseConfig2D:
    """Immutable case configuration of the strict 2D solver (``Solver2D``).

    ``nx`` and ``ny`` are the full array sizes including the PML zones
    (``npml`` nodes on each side), so the physical non-PML region is
    ``npml:nx-npml`` and ``npml:ny-npml`` in zero-based Python slices
    (``physical_slice``). Option values are validated in ``__post_init__``.
    """

    nx: int = 216
    ny: int = 152
    na: int = 4
    npml: int = 24
    length_x: float = 6.0
    length_y: float = 4.0
    # Explicit computational-space grid spacing. ``config.delta`` serves
    # three roles at once (DRP/derivative scaling, dt via CFL, IB delta-kernel
    # width); for generated meshes it is derived from length_x/length_y, but a
    # custom mesh injected via ``Solver2D.initialize(mesh=...)`` should
    # state it directly here instead of faking length_x/length_y to steer the
    # derivation. None (default) = derived; must be positive when given.
    delta_override: float | None = None
    mesh_mode: MeshMode = "uniform"
    mesh_smoothing_enabled: bool = False
    mesh_smoothing_basis_flag: int = 1
    q0: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
        (1.008, 1.008),
        (1.008, 1.008),
        (1.0, 1.0),
    )
    uniform_grid_ratio: tuple[float, float, float] = (1.0, 1.0, 0.0)
    solid_relative_position: tuple[float, float, float] = (0.5, 0.5, 0.0)
    l_ref: tuple[float, float, float] = (2.0, 2.0, 0.0)
    total_steps: int = 2100
    save_every: int = 35
    cfl: float = 0.04
    lddrk_stages: int = 5
    # True (default): the LDDRK pair alternates every step -- the 6-stage
    # member on odd steps (1st, 3rd, ...), the 5-stage member on even steps.
    # The 5/6 pair is designed so dissipation/dispersion errors cancel across
    # consecutive steps (4th-order); False runs the single member
    # ``lddrk_stages`` (5 or 6) every step, which is lower order.
    lddrk_alternate: bool = True
    gamma: float = 1.4
    mach: float = 0.0
    # Viscous Navier-Stokes branch: 0 = Euler (default), 1 = N-S with
    # Sutherland viscosity, viscous stress/heat fluxes, and the no-slip
    # two-component IB forcing (wall-temperature source: ``ib_heat_flag``).
    # ns_flag=1 needs reynolds > 0 and mach > 0 (viscosity scales with Ma/Re).
    ns_flag: int = 0
    reynolds: float = 200.0
    prandtl: float = 0.7                      # Prandtl number of the viscous heat flux
    t_ref0: float = 288.0                     # reference temperature (K) of Sutherland's law
    wall_temp_ratio: float = 1.1              # Dirichlet wall temperature T_wall / T_inlet (ib_heat_flag=1)
    # Variable artificial selective damping (``core2d/vsad.py``): 1 adds
    # background damping stencils to S2/S3/S5 scaled by 1/(grid_re*delta);
    # 0 = off (default). grid_re defaults to 3.333333 (= 1/0.3).
    vsad_flag: int = 0
    grid_re: float = 3.333333
    # IB forcing cadence: 0 = once per step after the LDDRK update (default);
    # 1 = fully coupled, i.e. additionally inside every LDDRK sub-stage but
    # the last (the in-stage forces are added to cl/cd).
    coupled_flag: int = 0
    # Far-field boundary type: 0 = free space (PML on all sides, default).
    # 1 (periodic y) would need a y-PML-free mesh layout and is not
    # implemented (raises NotImplementedError).
    bc_flag: int = 0
    pml_alpha: float = 4.0
    # PML absorption profile sigma = sigma0 * (d / d_pml)**pml_alpha, with d
    # the distance from the inner PML edge and d_pml the layer thickness
    # (defaults: pml_alpha = 4, sigma0 = 20).
    sigma0: float = 20.0
    filter_enabled: bool = True
    coupled_filter_enabled: bool = False
    filter_interval: int = 2
    filter_stencil_flag: int = 2
    filter_sigma: float = 0.2
    filter_start_time: float = 100.0
    distri_flag: int = 105
    body_force_solver_flag: int = 1
    body_moving_flag: int = 0
    aratio: float = 0.0
    fratio: float = 0.0
    f0: float = 0.0
    body_start_time: float = 0.0
    m_ratio: float = 1.0
    cx_sigma: float = 0.0
    cy_sigma: float = 0.0
    ux_reduced: float = 1.0
    uy_reduced: float = 1.0
    cylinder_radius: float = 0.22
    cylinder_points: int = 96
    shape_file: str | None = None
    aoa_degrees: float = 0.0
    centre: tuple[float, float, float] = (0.0, 0.0, 0.0)
    source_amplitude: float = 2.0e-5
    source_flag: int = 1
    perturbation_flag: int = 0
    total_time: float = 0.0
    source_frequency: float = 8.0
    source_t0: float = 0.28
    source_width: float = 0.12
    source_x: float = -1.8
    source_y: float = 0.0
    source_phase: float = 0.0
    gif_fps: int = 12
    backend: str = "numpy"
    device: str = "cpu"
    # Capture whole solver steps as CUDA graphs (torch+cuda only,
    # stationary bodies only; silently ignored otherwise). Off by default so
    # the eager path stays the behavioral reference.
    use_cuda_graphs: bool = False
    # Fused LDDRK stage kernel implementation. "auto" (default) picks the
    # Triton kernel on torch+CUDA (NVIDIA-first default) and the reference
    # stacked ops everywhere else; "reference"/"triton"/"cute_dsl" force one.
    stage_kernel: str = "auto"

    # ------------------------------------------------------------------
    # Filter form and schedule, interior damping, IB thermal source,
    # immersed-body switch and viscous PML mask
    # ------------------------------------------------------------------
    # True (default): the selective filter acts on U = Q/J (metric-consistent)
    # and scales the increment back by J; False: it filters the
    # Jacobian-weighted Q = J*U directly (the J*Q form). The two forms are
    # bit-identical on uniform meshes (J == 1); on stretched meshes the J*Q
    # form turns every metric kink (block junctions, PML entrance,
    # mesh-smoothing anchors) into a permanent spurious source (3e-4 in p for
    # an abrupt 1.02 stretch, 2e-6 on a smoothed axis, 0 with the
    # metric-consistent form).
    filter_metric_consistent: bool = True
    # Filter strength after ``filter_start_time`` (T0); up to T0 it is
    # ``filter_sigma``. ``filter_schedule``: "ramp" (default) =
    # max(floor, sigma*exp(-((T0-t)/T0)^2)), a smooth decay towards the floor;
    # "step" = the floor right after T0. ``filter_sigma_floor`` (in [0, 1],
    # default 0.3) is that floor.
    filter_sigma_floor: float = 0.3
    filter_schedule: str = "ramp"
    # Interior (solid) momentum damping for closed IB bodies, 0 = off
    # (default), 1 = on: Brinkman-type relaxation (a volume-penalisation
    # source with a smooth ramp) S2 += sigma_s*(Q2 - Q1*u_body),
    # S3 += sigma_s*(Q3 - Q1*v_body) inside the body. Without it the fluid
    # trapped inside a delta-function IB body rings at the cavity eigenmodes
    # (radius-0.5 cylinder: periods 1.71 (1,1), 0.82 (0,1)) and radiates
    # through the smeared wall. sigma_s = sigma * ((d - d_in)/(d_max - d_in))^alpha
    # for the inward distance d to the surface, d_in = margin cells and d_max
    # the deepest interior point; zero outside the body and within d_in of
    # the surface (see ``core2d/solid_damping.py``).
    solid_damping_flag: int = 0
    solid_damping_sigma: float = 20.0
    solid_damping_alpha: float = 2.0
    solid_damping_margin: float = 3.0
    # Count the interior-damping momentum sink as part of the body force
    # reported in ``cl``/``cd`` (default True). The delta-function IB
    # transmits part of the wall shear through the smeared band into the
    # interior fluid, where the damping removes it; that momentum is exchanged
    # with the body and is part of the drag/lift (first order in h, growing
    # towards low Ma: cylinder at Re=150, dx=0.01: C_D +0.10/+0.07/+0.06 at
    # Ma 0.1/0.2/0.3, half of it at dx=0.005; Re=1000, dx=0.003: +0.023).
    # ``False`` reports the Lagrangian IB force alone in ``cl``/``cd``;
    # ``cl_ib/cd_ib`` and ``cl_damp/cd_damp`` are always available on the
    # solver. With ``solid_damping_flag=0`` the sink is zero and the option
    # has no effect.
    force_includes_damping: bool = True
    # N-S immersed-boundary thermal source: 0 (default) = body force only, no
    # heat source (the wall temperature floats); 1 = Dirichlet wall-temperature
    # source T_wall = wall_temp_ratio*T_inlet (``wall_temp_bc_flag=0``).
    # ``wall_temp_bc_flag=1`` (Neumann wall heat flux) is not implemented:
    # wall_temp_bc_flag=1 with ib_heat_flag=1 raises NotImplementedError.
    ib_heat_flag: int = 0
    wall_temp_bc_flag: int = 0
    # Immersed body on/off. ``ib_flag=0`` runs the strict path with
    # no body at all (pure mesh/PML/filter/viscous numerics: vortex
    # convection, pulse propagation, sponge/stretch benchmarks): no IB
    # forcing, no interior damping, no body motion (``body_moving_flag``
    # must be 0), cl = cd = 0. 1 (default) = immersed body present.
    ib_flag: int = 1
    # True (default): all viscous stresses/heat fluxes are zeroed over the
    # PML frame so the PML stays the inviscid Hu/Li layer and the beta term
    # never sees viscous F. The band is symmetric (x < npml or
    # x >= nx-npml, same in y). False keeps the viscous terms in the PML.
    viscous_pml_mask: bool = True

    # ------------------------------------------------------------------
    # Thesis chapter 3 options (Cheng Long, BUAA PhD thesis,
    # "高阶CFD/CAA并行数值平台", sections 3.2.3 and 3.4.3)
    # ------------------------------------------------------------------
    # Adaptive discontinuity-capturing filter (ADCF): thesis eqs (3.7)-(3.12)
    # after Bogey, de Cacqueray & Bailly (JCP 2009); 0 = off (default),
    # 1 = on. It runs right after the two background filter passes (x, y): a
    # conservative second-order filter on Q1..Q5 whose strength sigma^DC in
    # [0, 1) is exactly zero where the detector r stays below ``dc_threshold``
    # and tends to one across strong jumps (shocks, the leading/trailing-edge
    # singularities of the thesis flat-plate demo, Fig. 31). See
    # ``core2d/dc_filter.py``.
    # Cadence: it is part of ``filter.apply_filter_xy`` and so runs ONLY on
    # background-filter applications -- post-step every ``filter_interval``
    # steps while ``filter_enabled``, plus inside every LDDRK stage when
    # ``coupled_filter_enabled``; ``dc_filter_flag=1`` with
    # ``filter_enabled=False`` is rejected by the validation below instead of
    # silently doing nothing. (The thesis, Table 5, always pairs the ADCF
    # with the sigma_sf = 1 background filter.)
    dc_filter_flag: int = 0
    # Detector: 0 = pressure (default), thesis (3.11)-(3.12)
    # r_i = Dp^magn_i / p_i^2 with Dp_i = (-p_{i-1} + 2 p_i - p_{i+1})/4;
    # 1 = dilatation (not used by the thesis): the same detector applied to
    # div = u_xi xi_x + v_eta eta_y computed with SECOND-ORDER CENTRAL
    # DIFFERENCES (not the 7-point DRP stencil), r = Dmagn(div) delta^2 /
    # |c0^2| with c0^2 = gamma p / rho (the modulus keeps sigma in [0, 1) at
    # a negative pressure).
    dc_sensor_flag: int = 0
    # Filter stencil c_j of thesis (3.8) (tables ``dc_filter.DC_STENCILS``):
    # 0 = standard 2-point (1/4, -1/4) [j = 0, 1] (Bogey 2009); 1 = standard
    # 4-point (-1/16, 3/16, -3/16, 1/16) [j = -1..2]; 2 (default) = optimised
    # 4-point (-0.039617, 0.210383, -0.210383, 0.039617) = thesis (3.9).
    dc_stencil_flag: int = 2
    # Detector threshold r_th of thesis (3.10), positive, default 1e-5: Bogey
    # et al. recommend 1e-5 and the thesis Fig. 31 demo uses it; the thesis
    # notes it must be tested per problem (typical values 1e-6 .. 1e-4).
    dc_threshold: float = 1.0e-5
    # Regularisation epsilon (positive) added to r so a perfectly uniform
    # field gives sigma = 0 instead of 0/0.
    dc_epsilon: float = 1.0e-16
    # Immersed-boundary body-force model of thesis 3.4.3 / appendix A (Fig. 50,
    # Table 13): "imm" (default) = BF2-1, the influence-matrix
    # (predictor-corrector) forcing of ``core2d/ib.py``;
    # "feedback" = BF1-1 Goldstein feedback forcing (A36)
    # F(X) = alpha_BF int (rho V_fw - rho V_w) dt + beta_BF (rho V_fw - rho V_w);
    # "direct" = BF1-2 direct/differential forcing (A37)
    # F(X) = gamma_BF (rho V_w - rho V_fw) / dt; "penalization" = BF3 volume
    # penalisation (A38)-(A39) f(x) = chi (rho V_w - rho V_fw) / mu_BF inside
    # the body. Coefficients of thesis (3.29): alpha_BF = -10, beta_BF = 0,
    # gamma_BF = 1, mu_BF = 0.005 (chosen so that CFL 0.5 stays stable). The
    # non-"imm" models are implemented by the body-force module, not here.
    body_force_model: str = "imm"
    bf_alpha: float = -10.0
    bf_beta: float = 0.0
    bf_gamma: float = 1.0
    bf_mu: float = 0.005
    # Shape-file topology. True (default) = closed polygon (cylinder, square
    # cylinder: the point list and cell_s wrap around). False = open polyline
    # such as a zero-thickness flat plate (thesis Fig. 31 / cascade cases): the
    # end-point normals come from the one-sided edge and the last cell_s from
    # the previous point.
    shape_closed: bool = True

    def __post_init__(self) -> None:
        if self.nx <= 2 * self.npml or self.ny <= 2 * self.npml:
            raise ValueError("nx and ny must include a non-empty physical zone after PML")
        if self.na < 3:
            raise ValueError("DRP7 requires at least three auxiliary cells")
        if self.lddrk_stages not in {5, 6}:
            raise ValueError("lddrk_stages must be 5 or 6")
        if self.gamma <= 1.0:
            raise ValueError("gamma must be greater than one")
        if self.mach < 0.0:
            raise ValueError("mach must be non-negative")
        if self.ns_flag not in {0, 1}:
            raise ValueError("ns_flag must be 0 (Euler) or 1 (Navier-Stokes)")
        if self.ns_flag == 1 and self.reynolds <= 0.0:
            raise ValueError("reynolds must be positive for the N-S branch")
        if self.ns_flag == 1 and self.mach <= 0.0:
            raise ValueError(
                "the N-S nondimensionalization scales viscosity by Ma/Re; "
                "mach must be positive when ns_flag=1"
            )
        if self.bc_flag not in {0, 1}:
            raise ValueError("bc_flag must be 0 (free space) or 1 (periodic y)")
        if self.bc_flag == 1:
            raise NotImplementedError(
                "bc_flag=1 periodic-y boundaries are not implemented yet; the mesh "
                "layout needs a y-PML-free variant"
            )
        if self.ib_flag not in {0, 1}:
            raise ValueError("ib_flag must be 0 (no immersed body) or 1 (immersed body present)")
        if self.ib_flag == 1 and self.cylinder_points <= 2:
            raise ValueError("cylinder_points must be greater than two")
        if self.ib_flag == 0 and self.body_moving_flag != 0:
            raise ValueError("body_moving_flag requires an immersed body (ib_flag=1)")
        if self.mesh_mode not in {"uniform", "stretched"}:
            raise ValueError(f"unsupported mesh_mode: {self.mesh_mode}")
        if self.delta_override is not None and self.delta_override <= 0.0:
            raise ValueError("delta_override must be positive")
        if self.mesh_smoothing_basis_flag not in {1, 2, 3, 4}:
            raise ValueError("mesh_smoothing_basis_flag must be 1, 2, 3, or 4")
        if self.filter_interval <= 0:
            raise ValueError("filter_interval must be positive")
        if self.filter_stencil_flag not in {1, 2, 3}:
            raise ValueError("filter_stencil_flag must be 1, 2, or 3")
        if not (0.0 <= self.filter_sigma <= 1.0):
            raise ValueError("filter_sigma must be in [0, 1]")
        if self.backend not in {"numpy", "torch"}:
            raise ValueError(f"unsupported backend: {self.backend}")
        if self.stage_kernel not in {"auto", "reference", "triton", "cute_dsl"}:
            raise ValueError(f"unsupported stage_kernel: {self.stage_kernel}")
        if not (0.0 <= self.filter_sigma_floor <= 1.0):
            raise ValueError("filter_sigma_floor must be in [0, 1]")
        if self.filter_schedule not in {"ramp", "step"}:
            raise ValueError("filter_schedule must be 'ramp' or 'step'")
        if self.solid_damping_flag not in {0, 1}:
            raise ValueError("solid_damping_flag must be 0 or 1")
        if self.solid_damping_sigma < 0.0 or self.solid_damping_alpha < 0.0 or self.solid_damping_margin < 0.0:
            raise ValueError("solid_damping_sigma/alpha/margin must be non-negative")
        if self.ib_heat_flag not in {0, 1}:
            raise ValueError("ib_heat_flag must be 0 (no IB heat source) or 1 (Dirichlet wall temperature)")
        if self.wall_temp_bc_flag not in {0, 1}:
            raise ValueError("wall_temp_bc_flag must be 0 (Dirichlet) or 1 (Neumann)")
        if self.ib_heat_flag == 1 and self.wall_temp_bc_flag == 1:
            raise NotImplementedError(
                "wall_temp_bc_flag=1 (Neumann wall heat flux) is not "
                "implemented; use ib_heat_flag=0 (no heat source, the default) or "
                "wall_temp_bc_flag=0 (Dirichlet T_wall = wall_temp_ratio*T_inlet)"
            )
        if self.dc_filter_flag not in {0, 1}:
            raise ValueError("dc_filter_flag must be 0 (off) or 1 (adaptive discontinuity-capturing filter)")
        if self.dc_filter_flag == 1 and not self.filter_enabled:
            raise ValueError(
                "dc_filter_flag=1 requires filter_enabled=True: the adaptive discontinuity-capturing "
                "filter runs only on background-filter applications (filter_interval / "
                "coupled_filter_enabled) and would be inert otherwise"
            )
        if self.dc_sensor_flag not in {0, 1}:
            raise ValueError("dc_sensor_flag must be 0 (pressure detector) or 1 (dilatation detector)")
        if self.dc_stencil_flag not in {0, 1, 2}:
            raise ValueError(
                "dc_stencil_flag must be 0 (2-point stencil), 1 (standard 4-point stencil) "
                "or 2 (optimised 4-point stencil, thesis (3.9))"
            )
        if self.dc_threshold <= 0.0:
            raise ValueError("dc_threshold (r_th of thesis (3.10)) must be positive")
        if self.dc_epsilon <= 0.0:
            raise ValueError("dc_epsilon (regularisation epsilon of the detector) must be positive")
        if self.body_force_model not in {"imm", "feedback", "direct", "penalization"}:
            raise ValueError(
                f"unsupported body_force_model: {self.body_force_model!r} (choices: 'imm' = influence-matrix "
                "BF2-1, 'feedback' = BF1-1 (A36), 'direct' = BF1-2 (A37), 'penalization' = BF3 (A38)-(A39))"
            )
        if self.bf_mu <= 0.0:
            raise ValueError("bf_mu (volume-penalisation time scale mu_BF, thesis (3.29)) must be positive")
        if self.lddrk_stages == 6 and not self.lddrk_alternate:
            import warnings

            warnings.warn(
                "lddrk_stages=6 with lddrk_alternate=False is linearly unstable on its own "
                "(the 6-stage member only works inside the 6/5 alternating pair)",
                RuntimeWarning,
                stacklevel=2,
            )

    @property
    def dx(self) -> float:
        return self.length_x / (self.nx - 2 * self.npml)

    @property
    def dy(self) -> float:
        return self.length_y / (self.ny - 2 * self.npml)

    @property
    def delta(self) -> float:
        if self.delta_override is not None:
            return self.delta_override
        if self.mesh_mode == "stretched":
            return 2.0 * 3.141592653589793 * self.cylinder_radius / self.cylinder_points
        if abs(self.dx - self.dy) > 1.0e-12:
            # All operators use one scalar spacing: the smaller of dx and dy.
            return min(self.dx, self.dy)
        return self.dx

    @property
    def dt(self) -> float:
        return self.cfl * self.delta / (1.0 + self.mach)

    @property
    def source_gaussian_b(self) -> float:
        return -0.5 / (self.source_width * self.source_width)

    @property
    def p_inlet(self) -> float:
        # Nondimensional inflow pressure p / (rho_ref c_ref^2) = 1/gamma.
        return 1.0 / self.gamma

    @property
    def rho_inlet(self) -> float:
        return 1.0

    @property
    def pml_beta(self) -> float:
        if self.mach == 0.0:
            return 0.0
        return self.mach / (1.0 - self.mach**2)

    @property
    def physical_slice(self) -> tuple[slice, slice]:
        return (
            slice(self.npml, self.ny - self.npml),
            slice(self.npml, self.nx - self.npml),
        )
