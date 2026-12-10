"""Explicit, nondimensional configuration for the three-dimensional reference solver."""
from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class CaseConfig3D:
    """Uniform cell-centred Cartesian grid; sound speed, density and length are 1.

    ``reference_velocity / reynolds`` sets the kinematic reference viscosity.
    If omitted, reference_velocity is the freestream speed (``mach``). Rotors
    in otherwise still air must supply their tip speed explicitly.
    Nonperiodic axes use the nonlinear Euler-form PML in thesis appendix D.
    In N-S runs the physical interior retains stresses/heat conduction, while
    the PML is inviscid, as selected in section 3.2.1 of the thesis. The outer
    three cells terminate the attenuated layer at the uniform reference state.
    ``sponge`` remains an explicit option for reproducing historical results.
    """
    nx: int = 48
    ny: int = 40
    nz: int = 40
    length_x: float = 8.0
    length_y: float = 6.0
    length_z: float = 6.0
    origin: tuple[float, float, float] | None = None
    gamma: float = 1.4
    mach: float = 0.15
    freestream_velocity: tuple[float, float, float] | None = None
    ns_flag: int = 0
    reynolds: float = 300.0
    reference_velocity: float | None = None
    reference_length: float = 1.0
    prandtl: float = 0.7
    viscosity_law: str = "sutherland"
    viscous_scheme: str = "composed"
    temperature_ref: float = 288.0
    sutherland_temperature: float = 124.0
    cfl: float = 0.25
    dt_max: float | None = None
    periodic_axes: tuple[str, ...] = ()
    boundary_condition: str = "nonlinear_pml"
    pml_cells: int | None = None
    pml_sigma_max: float = 20.0
    pml_exponent: float = 4.0
    pml_formulation: str = "euler"
    sponge_cells: int = 6
    sponge_strength: float = 4.0
    filter_sigma: float = 0.02
    channel_wall_planes: tuple[str, float, float] | None = None
    wall_refinement: str | dict | bool | None = None
    dc_filter_enabled: bool = False
    dc_filter_threshold: float = 1.0e-5
    dc_filter_scale: float = 1.0
    backend: str = "numpy"
    device: str = "cpu"
    compile_rhs: bool = False
    low_memory_rk: bool = False
    # Execution schedules only: all spatial and temporal operators stay fixed.
    # These candidates remain opt-in until qualified on the target GPUs.
    overlap_halo: bool = False
    streamed_energy_rhs: bool = False
    # Low-memory SSPRK3 registers (requires low_memory_rk): one fresh stage
    # register per step plus one persistent conservative-RHS buffer, updated
    # in place; with the streamed energy-stable PML operator the auxiliary RHS
    # is consumed by its stage update and never stored. Same stage expressions.
    persistent_rk_buffers: bool = False
    # Store each nonlinear-PML auxiliary direction only on its own absorbing
    # layer (it is identically zero elsewhere). Same values; storage only.
    compact_pml_aux: bool = False
    # Fused Triton kernel per direction for the streamed energy-stable RHS:
    # Euler/viscous fluxes, B4/B5/B6 differences and the PML coupling/stage
    # update are evaluated on the fly instead of materialized (FMA-level
    # round-off differences only).
    fused_energy_kernels: bool = False
    # Implementation of the fused energy-direction kernel: "triton" (the
    # qualified default) or "cute_dsl" (core3d/energy_cute.py: same operators,
    # shared-memory tiles; FMA-level round-off differences only).
    energy_kernel_backend: str = "triton"
    # Adaptive DC filter passes of the distributed solver: "torch" (compiled
    # reference passes) or "cute_dsl" (core3d/dc_filter_cute.py: in-place,
    # sensor-gated passes on the halo workspace; same operator).
    dc_filter_backend: str = "torch"
    # Background (sixth-difference) filter of the distributed solver: "torch" (compiled x/y/z
    # passes on the 6-plane padded slab) or "cute_dsl" (core3d/filter_cute.py: one fused kernel
    # from a 3-plane raw face exchange; same operator, FMA-level round-off differences only).
    filter_backend: str = "torch"
    total_steps: int = 100
    # Thesis 3.2.2 smooth stretched mesh (core3d/mesh.py), canonical JSON text;
    # None keeps the uniform grid and every historical operator unchanged.
    mesh: str | None = None
    # Explicit LES (core3d/sgs.py, docs/LES_3D.md): subgrid eddy viscosity added to the molecular viscosity of
    # the energy-stable N-S operator. "none" keeps every operator unchanged; "smagorinsky", "wale" or "vreman";
    # les_constant None takes the model default (0.17, 0.5, 2.5 * 0.17^2).
    les_model: str = "none"
    les_constant: float | None = None
    # Steps between evaluations of the eddy-viscosity part of the explicit time-step limit (one velocity-gradient
    # pass); the last value is reused in between, never below the current molecular limit. 1 evaluates every step.
    les_dt_interval: int = 10
    # Constant body force per unit mass (an acceleration, e.g. the mean pressure gradient driving a periodic channel)
    # added to the momentum RHS as rho f and to the energy RHS as m . f; body_force_bounds = (x0, x1, y0, y1, z0, z1)
    # restricts it to cell centres inside that box (None: everywhere). None keeps every operator unchanged.
    body_force: tuple[float, float, float] | None = None
    body_force_bounds: tuple[float, float, float, float, float, float] | None = None
    # Molecular and eddy viscosity only for cell centres inside this box (x0, x1, y0, y1, z0, z1); zero outside
    # (energy-stable operator). For wall-modelled immersed walls: the wall model supplies the wall shear, so no
    # viscous / subgrid flux may cross the wall band into fictitious fluid behind it. None: viscosity everywhere.
    viscous_bounds: tuple[float, float, float, float, float, float] | None = None

    def __post_init__(self):
        if self.wall_refinement is not None:
            from ..wall_refinement import request
            object.__setattr__(self,"wall_refinement",request(self.wall_refinement,"xyz"))
        if self.channel_wall_planes is not None:
            planes=tuple(self.channel_wall_planes)
            if (len(planes)!=3 or planes[0] not in self.periodic_axes or
                    not all(isinstance(v,(int,float)) and math.isfinite(v) for v in planes[1:]) or planes[1]>=planes[2]):
                raise ValueError("channel_wall_planes needs a periodic direction and ordered finite wall face coordinates")
            object.__setattr__(self,"channel_wall_planes",(planes[0],float(planes[1]),float(planes[2])))
        if self.mesh is not None:
            from .mesh import normalize_mesh_spec
            object.__setattr__(self, "mesh", normalize_mesh_spec(self.mesh))
            self._check_mesh()
        if min(self.nx, self.ny, self.nz) < 8:
            raise ValueError("Every 3D axis needs at least eight cells")
        vals = (self.length_x,self.length_y,self.length_z,self.gamma,self.reynolds,
                self.reference_length,self.prandtl,self.cfl,self.temperature_ref)
        if not all(math.isfinite(x) and x > 0 for x in vals) or self.gamma <= 1:
            raise ValueError("Lengths, Re, Pr, CFL and temperature must be positive; gamma > 1")
        if self.ns_flag not in (0,1) or self.backend not in ("numpy","torch"):
            raise ValueError("ns_flag must be 0/1 and backend numpy/torch")
        if self.compile_rhs and self.backend!="torch":
            raise ValueError("compile_rhs requires the torch backend")
        if type(self.low_memory_rk) is not bool:
            raise ValueError("low_memory_rk must be a boolean")
        if type(self.overlap_halo) is not bool or type(self.streamed_energy_rhs) is not bool:
            raise ValueError("overlap_halo and streamed_energy_rhs must be booleans")
        if self.overlap_halo and self.backend != "torch":
            raise ValueError("overlap_halo requires the torch backend")
        if self.streamed_energy_rhs and (self.ns_flag != 1 or self.viscous_scheme != "energy_stable"):
            raise ValueError("streamed_energy_rhs requires energy_stable Navier-Stokes")
        if type(self.persistent_rk_buffers) is not bool:
            raise ValueError("persistent_rk_buffers must be a boolean")
        if self.persistent_rk_buffers and (not self.low_memory_rk or self.backend != "torch"):
            raise ValueError("persistent_rk_buffers requires low_memory_rk and the torch backend")
        if type(self.compact_pml_aux) is not bool:
            raise ValueError("compact_pml_aux must be a boolean")
        if self.compact_pml_aux and not (self.persistent_rk_buffers and self.streamed_energy_rhs):
            raise ValueError("compact_pml_aux requires persistent_rk_buffers and streamed_energy_rhs "
                             "(fused auxiliary stages)")
        if type(self.fused_energy_kernels) is not bool:
            raise ValueError("fused_energy_kernels must be a boolean")
        if self.fused_energy_kernels and not (self.streamed_energy_rhs and self.compile_rhs):
            raise ValueError("fused_energy_kernels requires streamed_energy_rhs and compile_rhs")
        if self.energy_kernel_backend not in ("triton", "cute_dsl"):
            raise ValueError("energy_kernel_backend must be triton or cute_dsl")
        if self.energy_kernel_backend != "triton" and not self.fused_energy_kernels:
            raise ValueError("energy_kernel_backend selects the fused_energy_kernels implementation")
        if self.dc_filter_backend not in ("torch", "cute_dsl"):
            raise ValueError("dc_filter_backend must be torch or cute_dsl")
        if self.filter_backend not in ("torch", "cute_dsl"):
            raise ValueError("filter_backend must be torch or cute_dsl")
        if self.viscosity_law not in ("constant","sutherland"):
            raise ValueError("viscosity_law must be constant or sutherland")
        if self.viscous_scheme not in ("composed","direct_laplacian","energy_stable"):
            raise ValueError("viscous_scheme must be composed, direct_laplacian or energy_stable")
        if self.les_model not in ("none", "smagorinsky", "wale", "vreman"):
            raise ValueError("les_model must be none, smagorinsky, wale or vreman")
        if self.les_model != "none" and (self.ns_flag != 1 or self.viscous_scheme != "energy_stable"):
            raise ValueError("les_model requires energy_stable Navier-Stokes (ns_flag=1)")
        if self.les_constant is not None and not (math.isfinite(self.les_constant) and self.les_constant > 0):
            raise ValueError("les_constant must be positive (or None for the model default)")
        if isinstance(self.les_dt_interval, bool) or int(self.les_dt_interval) != self.les_dt_interval or self.les_dt_interval < 1:
            raise ValueError("les_dt_interval must be a positive integer")
        if self.body_force is not None:
            if len(self.body_force) != 3 or not all(math.isfinite(float(v)) for v in self.body_force):
                raise ValueError("body_force must contain three finite components")
        if self.viscous_bounds is not None:
            vb = tuple(float(v) for v in self.viscous_bounds)
            if len(vb) != 6 or any(not vb[2 * i] < vb[2 * i + 1] for i in range(3)):
                raise ValueError("viscous_bounds must be (x0, x1, y0, y1, z0, z1) with lower < upper")
            if not (self.ns_flag == 1 and self.viscous_scheme == "energy_stable"):
                raise ValueError("viscous_bounds requires the energy-stable Navier-Stokes operator")
        if self.body_force_bounds is not None:
            b = tuple(float(v) for v in self.body_force_bounds)
            if len(b) != 6 or any(math.isnan(v) for v in b) or not all(b[2 * i] < b[2 * i + 1] for i in range(3)):
                raise ValueError("body_force_bounds must be (x0, x1, y0, y1, z0, z1) with lower < upper")
        if any(a not in ("x","y","z") for a in self.periodic_axes):
            raise ValueError("periodic_axes must contain x, y, z")
        if len(set(self.periodic_axes)) != len(self.periodic_axes):
            raise ValueError("Repeated periodic axis")
        if self.boundary_condition not in ("nonlinear_pml", "sponge", "farfield"):
            raise ValueError("boundary_condition must be nonlinear_pml, sponge or farfield")
        if self.pml_formulation != "euler":
            raise ValueError("Only the thesis Euler-form nonlinear PML is implemented")
        if self.pml_cells is not None and (isinstance(self.pml_cells,bool) or not isinstance(self.pml_cells,int) or self.pml_cells < 0):
            raise ValueError("pml_cells must be a nonnegative integer or None")
        if not math.isfinite(self.pml_sigma_max) or self.pml_sigma_max < 0 or not math.isfinite(self.pml_exponent) or self.pml_exponent < 1:
            raise ValueError("PML sigma must be finite/nonnegative and exponent >= 1")
        if self.sponge_cells < 0 or not math.isfinite(self.sponge_strength) or self.sponge_strength < 0:
            raise ValueError("Sponge parameters must be nonnegative")
        if not 0 <= self.filter_sigma <= 0.2:
            raise ValueError("filter_sigma must be between 0 and 0.2")
        if not math.isfinite(self.dc_filter_threshold) or self.dc_filter_threshold<=0:
            raise ValueError("dc_filter_threshold must be positive and finite")
        if not math.isfinite(self.dc_filter_scale) or not 0<=self.dc_filter_scale<=1:
            raise ValueError("dc_filter_scale must be between zero and one")
        if self.dt_max is not None and (not math.isfinite(self.dt_max) or self.dt_max <= 0):
            raise ValueError("dt_max must be positive")
        if self.ns_flag and self.viscosity_velocity <= 0:
            raise ValueError("N-S needs positive reference_velocity, including still-air rotor cases")
        if self.origin is not None and (len(self.origin)!=3 or not all(math.isfinite(v) for v in self.origin)):
            raise ValueError("origin must contain three finite coordinates")
        if len(self.velocity)!=3 or not all(math.isfinite(v) for v in self.velocity):
            raise ValueError("freestream_velocity must contain three finite velocities")
        if self.boundary_condition == "nonlinear_pml" and self.absorbing_cells and len(self.periodic_axes)<3:
            speed2=sum(v*v for v in self.velocity)
            if speed2 >= 1:
                raise ValueError("Thesis nonlinear PML requires a subsonic reference flow")
            if sum(abs(v)>1.e-14 for v in self.velocity)>1 and len(self.periodic_axes)!=2:
                raise ValueError("The oblique-flow side PML requires one open axis and two periodic axes; "
                                 "intersecting oblique PML faces require corner equations")

    @property
    def absorbing_cells(self):
        """Layer width; None preserves the historical constructor's width.

        New case files always write pml_cells explicitly. Legacy checkpoint
        readers explicitly select sponge, rather than changing their PDE.
        """
        if self.boundary_condition == "farfield":return 0
        if self.boundary_condition == "sponge":return self.sponge_cells
        return self.sponge_cells if self.pml_cells is None else self.pml_cells

    @classmethod
    def from_dict(cls, values, *, legacy=False, **overrides):
        """New cases default to PML; old checkpoints and explicit sponge-only inputs retain sponge."""
        values=dict(values)
        sponge_only = any(k in values for k in ("sponge_cells", "sponge_strength")) and not any(
            k.startswith("pml_") for k in values)
        if legacy or sponge_only:
            values.setdefault("boundary_condition","sponge")
        values.update(overrides)
        for name in ("origin","periodic_axes","freestream_velocity","body_force","body_force_bounds","viscous_bounds"):
            if values.get(name) is not None:values[name]=tuple(values[name])
        return cls(**values)

    def _check_mesh(self):
        """A stretched mesh fixes the cell counts, extents and origin; validate them."""
        from .mesh import build_mesh, computational_spacing, periodic_names
        computational_spacing(self.mesh)
        slab = getattr(self, "global_nz", 0)
        # Only 'periodic_cells' axes are periodic; a z slab also indexes its padded planes periodically.
        uniform, periodic = set(periodic_names(self.mesh)), set(self.periodic_axes)
        if slab:
            consistent = (periodic - {"z"} == uniform - {"z"} and
                          bool(getattr(self, "global_z_periodic", False)) == ("z" in uniform))
        else:
            consistent = periodic == uniform
        if not consistent:
            raise ValueError(f"periodic_axes must be the mesh's periodic_cells axes {sorted(uniform)}")
        from .mesh import is_wall_mesh
        wall_grid=is_wall_mesh(self.mesh)
        if not wall_grid and (self.boundary_condition != "nonlinear_pml" or not self.pml_cells):
            raise ValueError("A stretched mesh requires boundary_condition='nonlinear_pml' and explicit pml_cells")
        if self.ns_flag and self.viscous_scheme != "energy_stable":
            if not (wall_grid and self.viscous_scheme=="composed"):
                raise ValueError("A stretched mesh supports the energy_stable viscous scheme; wall bands also support composed gradients")
        axes = build_mesh(self.mesh, self.pml_cells)
        counts = (self.nx, self.ny, slab or self.nz)
        if tuple(a.n for a in axes) != counts:
            raise ValueError(f"stretched mesh has {tuple(a.n for a in axes)} cells, config {counts}")
        if not slab:
            lengths = (self.length_x, self.length_y, self.length_z)
            origin = self.origin or tuple(-v / 2 for v in lengths)
            for a, length, start in zip(axes, lengths, origin):
                span = float(a.faces[-1] - a.faces[0])
                if abs(length - span) > 1e-9 * span or abs(start - a.faces[0]) > 1e-9 * span:
                    raise ValueError(f"mesh {a.name}: length/origin must be {span!r}/{float(a.faces[0])!r}")

    @classmethod
    def with_mesh(cls, mesh, pml_cells, **values):
        """Configuration whose counts, extents and origin are those of the stretched mesh."""
        from .mesh import build_mesh
        axes = build_mesh(mesh, pml_cells)
        from .mesh import periodic_names, normalize_mesh_spec
        values.setdefault("periodic_axes", periodic_names(normalize_mesh_spec(mesh)))
        values.update(nx=axes[0].n, ny=axes[1].n, nz=axes[2].n, pml_cells=int(pml_cells),
                      length_x=float(axes[0].faces[-1] - axes[0].faces[0]),
                      length_y=float(axes[1].faces[-1] - axes[1].faces[0]),
                      length_z=float(axes[2].faces[-1] - axes[2].faces[0]),
                      origin=tuple(float(a.faces[0]) for a in axes), mesh=mesh,
                      boundary_condition="nonlinear_pml")
        return cls(**values)

    @property
    def spacing(self):
        """Uniform cell size; for a stretched mesh, the computational spacing h of its uniform block.

        Stretched cells are larger (metric dx/dxi >= 1), so h stays the CFL/IB scale.
        Derivatives apply the per-cell metric through core3d.mesh.metric_spacing.
        """
        if self.mesh is not None:
            from .mesh import computational_spacing
            h = computational_spacing(self.mesh)
            return (h, h, h)
        return (self.length_x/self.nx,self.length_y/self.ny,self.length_z/self.nz)

    @property
    def velocity(self):
        return self.freestream_velocity if self.freestream_velocity is not None else (self.mach,0.0,0.0)

    @property
    def viscosity_velocity(self):
        return self.reference_velocity if self.reference_velocity is not None else math.sqrt(sum(v*v for v in self.velocity))

    @property
    def viscosity(self):
        return self.viscosity_velocity*self.reference_length/self.reynolds if self.ns_flag else 0.0

    @property
    def shape(self):
        return (self.nz,self.ny,self.nx)

