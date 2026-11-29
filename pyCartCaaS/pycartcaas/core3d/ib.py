"""Sparse three-dimensional influence-matrix immersed boundaries.

This is the xyz extension of ``core2d.ib`` and thesis sections 2.4.1--2.4.2:
interpolate momentum/density, solve the coupled influence system, and correct
momentum while retaining internal energy.  The default ``density_mode='momentum'``
uses the same locally constant-density approximation as the 2D implementation:
its wall velocity is ``I(rho*u)/I(rho)``.  Explicit opt-in ``density_mode='exact'``
retains the density inside the influence operator (thesis Eq.2.19/2.26), imposing
``I(u)`` directly with ``A = I diag(1/rho) I.T``.

``I[l,j] = delta_h(x_j-X_l) dV`` is dimensionless.  A surface element has the
regularized volume ``w_l = dS_l * h``, with ``h = dV**(1/3)``.  Physical spreading
is ``S = I.T diag(w/dV)``.  Solving for integrated point impulses eliminates
these positive quadrature weights and gives the symmetric Gram system
``(I I.T) g = rho_wall*u_wall - I(momentum)``.  The fluid momentum increment is
``I.T g`` and the integrated point impulse is ``g*dV``.  For Euler, dot products
of the surface normals multiply the Gram entries and the correction acts in
the normal direction.  No penalty force, diagonal approximation, or implicit
regularization is substituted if the influence solve fails.

Only the cells in compact delta support participate in host sparse solves.
NumPy and torch states share exactly this reference IB algorithm; for CUDA
states compact support values cross the host/device boundary each call.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from collections import OrderedDict
import math
from typing import Any

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import LinearOperator, cg, splu

from ..core2d.ib import distribution_1d


_SUPPORT = {2: 1.0, 3: 1.5, 4: 2.0, 5: 2.0, 105: 2.5}


def rotation_matrix(omega, time: float) -> np.ndarray:
    """Rodrigues rotation for a constant angular-velocity vector (rad/time)."""
    vector = np.asarray(omega, dtype=float)
    speed = float(np.linalg.norm(vector))
    if speed == 0:
        return np.eye(3)
    axis = vector / speed
    x, y, z = axis
    cross = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    angle = speed * float(time)
    return np.eye(3) + math.sin(angle)*cross + (1-math.cos(angle))*(cross@cross)


@dataclass
class DeltaOperators3D:
    """Compact operators; columns index ``active_indices``.

    Builder-owned interpolation CSR buffers are immutable so their transpose
    can be reused safely. Manually constructed mutable operators stay live.
    """
    interpolation: sparse.csr_matrix
    spreading: sparse.csr_matrix
    active_indices: np.ndarray
    active_coordinates: np.ndarray
    cell_volume: float
    surface_volumes: np.ndarray
    shape: tuple[int, int, int]
    _transpose: sparse.csr_matrix | None = field(default=None, init=False, repr=False)
    _immutable_source: tuple | None = field(default=None, init=False, repr=False)
    _immutable_transpose_source: tuple | None = field(default=None, init=False, repr=False)

    @property
    def interpolation_transpose(self):
        """Reuse a builder-owned immutable transpose; mutable inputs stay live.

        Directly constructed operators retain their original mutable-matrix
        semantics. The builder seals its CSR buffers before caching a second
        representation; replacement or unsealing is rejected, never stale.
        """
        if self._immutable_source is None:
            return self.interpolation.T.tocsr()
        current = (self.interpolation, self.interpolation.data,
                   self.interpolation.indices, self.interpolation.indptr)
        if (any(a is not b for a, b in zip(current, self._immutable_source))
                or any(a.flags.writeable for a in current[1:])):
            raise RuntimeError("An immutable cached delta interpolation was replaced or unsealed")
        transpose = (self._transpose, self._transpose.data,
                     self._transpose.indices, self._transpose.indptr)
        if (any(a is not b for a, b in zip(transpose, self._immutable_transpose_source))
                or any(a.flags.writeable for a in transpose[1:])):
            raise RuntimeError("An immutable cached delta transpose was replaced or unsealed")
        return self._transpose

    @property
    def gram(self):
        return (self.interpolation @ self.interpolation_transpose).tocsr()

    @property
    def partition_error(self):
        return float(np.max(np.abs(np.asarray(self.interpolation.sum(axis=1)).ravel()-1)))


def _support_columns(indices, weights, nonzero, shape):
    """``np.unique(column[nonzero], return_inverse=True)`` for the flattened support cells.

    The kept cells lie in the bounding box of the kept per-axis indices. Marking them in a box
    bitmap gives the sorted distinct cells (box order is the global z,y,x order) and their ranks
    without sorting every support entry; both arrays equal np.unique's exactly. A box much
    larger than the support (e.g. wrapped periodic supports) uses np.unique itself.
    """
    nz, ny, nx = shape
    iz, iy, ix = indices[2][:,:,None,None], indices[1][:,None,:,None], indices[0][:,None,None,:]
    bounds = []
    for axis in (2, 1, 0):
        kept = indices[axis][weights[axis] > 0]
        bounds.append((int(kept.min()), int(kept.max())) if kept.size else (0, 0))
    (z0, z1), (y0, y1), (x0, x1) = bounds
    bz, by, bx = z1 - z0 + 1, y1 - y0 + 1, x1 - x0 + 1
    count = int(np.count_nonzero(nonzero))
    if count == 0 or bz * by * bx > max(4 * count, 1 << 22):
        column = (iz*ny+iy)*nx+ix
        return np.unique(column[nonzero], return_inverse=True)
    local = (((iz - z0) * by + (iy - y0)) * bx + (ix - x0))[nonzero]
    mask = np.zeros(bz * by * bx, dtype=bool)
    mask[local] = True
    rank = np.cumsum(mask, dtype=np.int64)
    compact = rank[local] - 1
    cells = np.flatnonzero(mask)
    lz, remainder = np.divmod(cells, by * bx)
    ly, lx = np.divmod(remainder, bx)
    active = ((lz + z0) * ny + (ly + y0)) * nx + (lx + x0)
    return active.astype(np.int64, copy=False), compact


def build_delta_operators(points, axes, areas, *, distribution_flag: int = 105,
                          periodic_axes=()) -> DeltaOperators3D:
    """Assemble tensor-product compact delta operators on a uniform xyz grid.

    Unsupported truncated support is rejected rather than renormalized.  A
    periodic axis wraps compact indices; all other axes need the complete
    delta support inside the supplied grid.  No full-grid dense matrix exists.
    """
    if distribution_flag not in _SUPPORT:
        raise ValueError(f"Unsupported distribution_flag {distribution_flag}")
    pts = np.asarray(points, dtype=np.float64)
    darea = np.asarray(areas, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) == 0 or not np.isfinite(pts).all():
        raise ValueError("Boundary points must be a finite nonempty (N,3) array")
    if darea.shape != (len(pts),) or not np.isfinite(darea).all() or np.any(darea <= 0):
        raise ValueError("Each boundary point needs a positive finite surface area")
    xyz = tuple(np.asarray(a, dtype=np.float64) for a in axes)
    if len(xyz) != 3:
        raise ValueError("axes must contain x,y,z arrays")
    spacing = []
    for axis in xyz:
        if axis.ndim != 1 or len(axis) < 6 or not np.isfinite(axis).all():
            raise ValueError("IB axes must be finite one-dimensional arrays with >=6 cells")
        steps = np.diff(axis)
        if steps[0] <= 0 or not np.allclose(steps,steps[0],rtol=1e-10,atol=1e-13):
            raise ValueError("The 3D reference IB requires uniform increasing xyz axes")
        spacing.append(float(steps[0]))
    if any(name not in ("x","y","z") for name in periodic_axes):
        raise ValueError("periodic_axes must contain x,y,z")
    support = _SUPPORT[distribution_flag]
    nx, ny, nz = map(len,xyz)
    # Vectorize over markers as well as compact support.  A fixed window can
    # contain one extra endpoint; its zero phi is discarded below.  Remaining
    # entries retain the scalar implementation's marker,z,y,x flatten order
    # and the same left-associated phi_z*phi_y*phi_x arithmetic exactly.
    width = math.ceil(2*support)+1
    offsets = np.arange(width,dtype=np.int64)
    indices, weights = [], []
    for dim,(axis,h,name) in enumerate(zip(xyz,spacing,("x","y","z"))):
        coordinate = (pts[:,dim]-axis[0])/h
        if not np.isfinite(coordinate).all() or np.any(np.abs(coordinate)>np.iinfo(np.int64).max//2):
            raise ValueError("Boundary coordinates exceed the supported grid-index range")
        ind = np.ceil(coordinate-support).astype(np.int64)[:,None]+offsets[None,:]
        phi = distribution_1d(np.abs(ind-coordinate[:,None]),distribution_flag)
        keep = phi > 1e-15
        if name in periodic_axes:
            ind = ind % len(axis)
        else:
            outside = keep & ((ind<0)|(ind>=len(axis)))
            if outside.any():
                row=int(np.flatnonzero(np.any(outside,axis=1))[0])
                raise ValueError(f"Boundary point {row} delta support crosses the {name} grid edge; enlarge the domain")
        indices.append(ind)
        weights.append(np.where(keep,phi,0.))
    iz,iy,ix = indices[2][:,:,None,None],indices[1][:,None,:,None],indices[0][:,None,None,:]
    weight = weights[2][:,:,None,None]*weights[1][:,None,:,None]*weights[0][:,None,None,:]
    nonzero = weight>0
    values = weight[nonzero]
    active, compact = _support_columns(indices, weights, nonzero, (nz, ny, nx))
    # Marker,z,y,x flattening already groups each row. A support window has
    # no repeated cells (all axes have >=6 cells and the widest window is6),
    # so COO row construction and duplicate reduction are unnecessary.
    counts = nonzero.reshape(len(pts), -1).sum(axis=1)
    indptr = np.empty(len(pts) + 1, dtype=np.int64)
    indptr[0] = 0; np.cumsum(counts, out=indptr[1:])
    interpolation = sparse.csr_matrix((values, compact, indptr), shape=(len(pts),len(active)))
    # Wrapping a periodic support may disturb column order, but never weights.
    interpolation.sort_indices()
    dvol = float(np.prod(spacing))
    surface_volumes = darea*np.cbrt(dvol)
    transpose = interpolation.T.tocsr()
    spreading = transpose.copy()
    spreading.data *= (surface_volumes/dvol)[spreading.indices]
    iz, iy, ix = np.unravel_index(active,(nz,ny,nx))
    coordinates = np.column_stack((xyz[0][ix],xyz[1][iy],xyz[2][iz]))
    ops = DeltaOperators3D(interpolation,spreading,active,coordinates,dvol,surface_volumes,(nz,ny,nx))
    if ops.partition_error > 1e-10:
        raise ValueError(f"Delta interpolation does not preserve a constant: error {ops.partition_error:.3e}")
    # A cached transpose must never survive a silently edited interpolation.
    for array in (interpolation.data, interpolation.indices, interpolation.indptr,
                  transpose.data, transpose.indices, transpose.indptr):
        array.flags.writeable = False
    ops._transpose = transpose
    ops._immutable_source = (interpolation, interpolation.data, interpolation.indices, interpolation.indptr)
    ops._immutable_transpose_source = (transpose, transpose.data, transpose.indices, transpose.indptr)
    return ops


class ImmersedBoundary3D:
    """Rigid surface, compact interpolation and exact coupled IMM correction.

    ``mesh`` provides ``vertex_quadrature()`` or triangle centroids/normals/areas.
    Vertex quadrature is the default: using every triangle centroid typically
    oversamples the smooth delta kernel and makes the influence matrix stiff.
    Choose geometry edge lengths at least comparable to the Cartesian spacing.
    ``linear_solver='direct'`` caches a sparse LU factorization for stationary
    geometry.  ``'cg'`` uses a Jacobi-preconditioned coupled solve.  Both verify
    the achieved residual and raise on failure without changing the problem.

    The opt-in ``density_mode='exact'`` retains ``1/rho`` inside the influence
    operator (thesis Eq.2.26).  Its default is matrix-free PCG with a cached
    geometry-LU preconditioner.  Explicit ``linear_solver='torch_exact'``
    instead assembles and factors the same density-dependent operator on CUDA;
    it requires a contiguous float64 CUDA state and never switches to CPU or
    regularizes a failed solve.  Both impose the ordinary interpolated velocity.
    For stationary walls this projection decreases discrete kinetic energy;
    moving-wall work equals point-force work minus projection dissipation.

    The energy increment is exactly the change in cell kinetic energy.  It
    preserves pressure/internal energy during forcing, as in the thesis and
    2D code.  ``work_rate`` records that increment separately from surface
    force dotted with wall velocity; they need not agree for a smeared wall.
    """
    def __init__(self, mesh: Any, axes, *, ns_flag: int = 1, omega=(0.,0.,0.),
                 rotation_center=None, translation_velocity=(0.,0.,0.),
                 distribution_flag: int = 105, tolerance: float = 1e-9,
                 max_iterations: int = 5000, linear_solver: str = "direct",
                 quadrature: str = "vertex", periodic_axes=(),density_mode: str = "momentum",
                 solve_device: str | None = None):
        if ns_flag not in (0,1):
            raise ValueError("ns_flag must be 0 (Euler normal slip) or 1 (N-S no slip)")
        if not 0 < tolerance < 1 or max_iterations < 1:
            raise ValueError("A positive solver tolerance <1 and iteration budget are required")
        if linear_solver not in ("direct","cg","torch","torch_exact"):
            raise ValueError("linear_solver must be direct, cg, torch or torch_exact")
        if density_mode not in ("momentum","exact"):
            raise ValueError("density_mode must be momentum or exact")
        if linear_solver=="torch_exact" and density_mode!="exact":
            raise ValueError("linear_solver='torch_exact' requires density_mode='exact'")
        if quadrature == "vertex":
            points,normals,areas = mesh.vertex_quadrature()
        elif quadrature == "triangle":
            points,normals,areas = mesh.centroids,mesh.normals,mesh.areas
        else:
            raise ValueError("quadrature must be vertex or triangle")
        self.mesh = mesh
        self.reference_points = np.asarray(points,dtype=np.float64).copy()
        self.reference_normals = np.asarray(normals,dtype=np.float64).copy()
        self.areas = np.asarray(areas,dtype=np.float64).copy()
        nlength = np.linalg.norm(self.reference_normals,axis=1)
        if self.reference_normals.shape != self.reference_points.shape or not np.isfinite(nlength).all() or np.any(nlength < 1e-14):
            raise ValueError("Surface quadrature normals must be finite and nonzero")
        self.reference_normals /= nlength[:,None]
        self.axes = tuple(np.asarray(a,dtype=np.float64) for a in axes)
        metadata = getattr(mesh,"metadata",{})
        self.rotation_center = self._vector(rotation_center if rotation_center is not None else metadata.get("center",(0.,0.,0.)),"rotation_center")
        self.omega = self._vector(omega,"omega")
        self.translation_velocity = self._vector(translation_velocity,"translation_velocity")
        self.ns_flag, self.distribution_flag = ns_flag,distribution_flag
        self.tolerance,self.max_iterations,self.linear_solver = tolerance,max_iterations,linear_solver
        self.density_mode = density_mode
        self.solve_device = str(solve_device) if solve_device is not None else None
        self._active_solve_device = self.solve_device or "cpu"
        self.periodic_axes = tuple(periodic_axes)
        self.quadrature = quadrature
        self.moving = bool(np.any(self.omega) or np.any(self.translation_velocity))
        self._operator_time = None
        self._factor = None
        self._torch_solver = None
        self._torch_solver_device = None
        self._torch_exact_projector = None
        self._torch_exact_projector_device = None
        self._operator_cache = OrderedDict()
        self.operator_builds = 0
        self.factorizations = 0
        self._torch_indices = {}
        self.last_diagnostics = {}
        self.last_point_force = np.zeros_like(self.reference_points)
        self._update_operators(0.)

    @staticmethod
    def _vector(value,name):
        out = np.asarray(value,dtype=np.float64)
        if out.shape != (3,) or not np.isfinite(out).all():
            raise ValueError(f"{name} must contain three finite coordinates")
        return out.copy()

    def geometry(self,time):
        """Return surface points, outward/unit normals and rigid wall velocity."""
        if not math.isfinite(time):
            raise ValueError("Boundary time must be finite")
        rotation = rotation_matrix(self.omega,time)
        radius = (self.reference_points-self.rotation_center) @ rotation.T
        center = self.rotation_center+self.translation_velocity*time
        points = radius+center
        normals = self.reference_normals@rotation.T
        velocity = np.cross(self.omega,radius)+self.translation_velocity
        return points,normals,velocity

    wall_geometry = geometry
    geometry_at = geometry

    def maximum_wall_speed(self,time=0.):
        return float(np.linalg.norm(self.geometry(time)[2],axis=1).max())

    @property
    def max_wall_speed(self):
        return self.maximum_wall_speed(0.)

    def _update_operators(self,time):
        if self._operator_time is not None and (not self.moving or time == self._operator_time):
            return
        if time in self._operator_cache:
            entry = self._operator_cache.pop(time)
            self._operator_cache[time] = entry
            for name,value in entry.items():
                setattr(self,name,value)
            self._operator_time = time
            return
        self.points,self.normals,self.wall_velocity = self.geometry(time)
        self.operators = build_delta_operators(self.points,self.axes,self.areas,
                                             distribution_flag=self.distribution_flag,
                                             periodic_axes=self.periodic_axes)
        self.interpolation = self.operators.interpolation
        self.spreading = self.operators.spreading
        gram = self.operators.gram
        if self.ns_flag:
            self.matrix = gram
        else:
            self.matrix = sum(sparse.diags(self.normals[:,i])@gram@sparse.diags(self.normals[:,i]) for i in range(3)).tocsr()
        self.matrix.eliminate_zeros()
        if np.any(self.matrix.diagonal() <= 0):
            raise ValueError("The immersed boundary influence matrix has a nonpositive diagonal")
        self._factor = None
        self._torch_solver = None
        self._torch_solver_device = None
        self._torch_exact_projector = None
        self._torch_exact_projector_device = None
        self._operator_time = time
        self._torch_indices = {}
        self.operator_builds += 1
        # SSPRK3 visits t+dt, t+dt/2, t+dt.  Retain two exact poses so the
        # last projection reuses both sparse operators and their LU factor.
        # The bound keeps rotating-body memory independent of run duration.
        names=("points","normals","wall_velocity","operators","interpolation",
               "spreading","matrix","_factor","_torch_indices","_torch_solver","_torch_solver_device",
               "_torch_exact_projector","_torch_exact_projector_device")
        self._operator_cache[time] = {name:getattr(self,name) for name in names}
        while len(self._operator_cache)>2:
            self._operator_cache.popitem(last=False)

    def _ensure_factor(self):
        if self._factor is None:
            try:
                self._factor = splu(self.matrix.tocsc(),permc_spec="MMD_AT_PLUS_A")
                self.factorizations += 1
                self._operator_cache[self._operator_time]["_factor"] = self._factor
            except RuntimeError as error:
                raise RuntimeError("Singular 3D influence matrix: increase surface point spacing or repair duplicate points") from error
        return self._factor

    def _ensure_torch_solver(self):
        if self._torch_solver is None or self._torch_solver_device!=self._active_solve_device:
            from .ib_gpu import TorchInfluenceSolve
            self._torch_solver=TorchInfluenceSolve(self.matrix,device=self._active_solve_device,tolerance=self.tolerance)
            self._torch_solver_device=self._active_solve_device
            self.factorizations+=1
            entry=self._operator_cache[self._operator_time]
            entry["_torch_solver"]=self._torch_solver
            entry["_torch_solver_device"]=self._torch_solver_device
        return self._torch_solver

    def _apply_torch_exact(self,q,dt,time):
        """Opt-in same-operator CUDA projection, with per-pose device caching."""
        import torch
        if not isinstance(q,torch.Tensor) or not q.is_cuda or q.dtype!=torch.float64 or not q.is_contiguous():
            raise ValueError("torch_exact requires a contiguous float64 CUDA state; no CPU fallback is used")
        device=q.device
        if self.solve_device is not None:
            requested=torch.device(self.solve_device)
            if requested.type!="cuda" or (requested.index is not None and requested!=device):
                raise ValueError("torch_exact solve_device must match the CUDA state device")
        key=str(device)
        if self._torch_exact_projector is None or self._torch_exact_projector_device!=key:
            from .ib_gpu_exact import TorchExactIBProjector
            # Explicit CSR assembly: unsupported execution is an error rather
            # than an unrecorded fallback. This path was benchmarked on B200.
            self._torch_exact_projector=TorchExactIBProjector(self.operators,self.normals,self.ns_flag,
                device,tolerance=self.tolerance,points=self.points,gram_backend="sparse")
            self._torch_exact_projector_device=key
            entry=self._operator_cache[self._operator_time]
            entry["_torch_exact_projector"]=self._torch_exact_projector
            entry["_torch_exact_projector_device"]=key
        helper=self._torch_exact_projector
        previous=helper.factorizations
        center=self.rotation_center+self.translation_velocity*time
        diagnostic,point_force=helper.apply(q,dt,self.wall_velocity,center)
        self.factorizations+=helper.factorizations-previous
        diagnostic.update(time=float(time),operator_builds=self.operator_builds,
            pose_density_factorizations=helper.factorizations,density_factorizations=self.factorizations,
            factorizations=self.factorizations)
        self.last_point_force=point_force
        self.last_point_force_density=point_force/self.operators.surface_volumes[:,None]
        self.last_diagnostics=diagnostic
        return diagnostic

    def _solve(self,rhs):
        if not np.isfinite(rhs).all():
            raise FloatingPointError("Nonfinite immersed-boundary predictor")
        if np.max(np.abs(rhs)) == 0:
            return np.zeros_like(rhs),0.,0
        if self.linear_solver=="torch":
            return self._ensure_torch_solver().solve(rhs)
        iterations = 0
        if self.linear_solver == "direct":
            factor = self._ensure_factor()
            solution = factor.solve(rhs)
            # Iterative refinement changes neither the operator nor the force model.
            for _ in range(3):
                residual = rhs-self.matrix@solution
                relative = float(np.linalg.norm(residual)/np.linalg.norm(rhs))
                if relative <= self.tolerance:
                    break
                solution += self._factor.solve(residual)
                iterations += 1
        else:
            preconditioner = LinearOperator(self.matrix.shape,matvec=lambda v:v/self.matrix.diagonal())
            rhs2 = rhs[:,None] if rhs.ndim == 1 else rhs
            solutions = []
            for column in rhs2.T:
                count = [0]
                def callback(_):
                    count[0] += 1
                result,status = cg(self.matrix,column,M=preconditioner,rtol=self.tolerance*.1,
                                   atol=0.,maxiter=self.max_iterations,callback=callback)
                if status != 0:
                    raise RuntimeError(f"3D influence CG failed with status {status}; coarsen surface points or increase max_iterations")
                iterations += count[0]
                solutions.append(result)
            solution = np.column_stack(solutions)
            if rhs.ndim == 1:
                solution = solution[:,0]
        relative = float(np.linalg.norm(self.matrix@solution-rhs)/np.linalg.norm(rhs))
        if not np.isfinite(relative) or relative > self.tolerance:
            raise RuntimeError(f"3D influence solve residual {relative:.3e} exceeds {self.tolerance:.3e}; inspect surface/grid spacing")
        return solution,relative,iterations

    def _solve_exact(self,rhs,rho):
        """Matrix-free exact-density PCG; cached geometry Gram is preconditioner.

        ``I diag(1/rho) I.T`` is symmetric positive definite for positive rho
        and independent interpolation rows.  The constant-density Gram has
        the same nullspace and is a natural SPD preconditioner.  Its cached
        sparse LU applies the inverse without rebuilding/factoring the
        density-dependent operator.  No alternative model is used on failure.
        """
        if not np.isfinite(rhs).all():
            raise FloatingPointError("Nonfinite exact-density IB predictor")
        if np.max(np.abs(rhs)) == 0:
            return np.zeros_like(rhs),0.,0
        I=self.interpolation
        transpose=self.operators.interpolation_transpose
        invrho=1/rho
        if self.ns_flag:
            def matvec(v):
                return I@((transpose@v)*invrho)
        else:
            def matvec(v):
                source=transpose@(self.normals*v[:,None])
                trace=I@(source*invrho[:,None])
                return np.einsum("ij,ij->i",trace,self.normals)
        operator=LinearOperator(self.matrix.shape,matvec=matvec,dtype=np.float64)
        if self.linear_solver=="torch":
            gpu_factor=self._ensure_torch_solver()
            inverse=lambda value:gpu_factor.solve(value)[0]
        else:
            inverse=self._ensure_factor().solve
        preconditioner=LinearOperator(self.matrix.shape,matvec=inverse,dtype=np.float64)
        rhs2=rhs[:,None] if rhs.ndim==1 else rhs
        solutions=[];iterations=0;residual_squared=0.
        for column in rhs2.T:
            count=[0]
            def callback(_):
                count[0]+=1
            solution,status=cg(operator,column,M=preconditioner,rtol=self.tolerance*.1,
                atol=0.,maxiter=self.max_iterations,callback=callback)
            if status!=0:
                raise RuntimeError(f"Exact-density 3D influence PCG failed with status {status}; inspect geometry/grid conditioning")
            residual=matvec(solution)-column
            residual_squared+=float(np.dot(residual,residual))
            iterations+=count[0];solutions.append(solution)
        relative=math.sqrt(residual_squared)/float(np.linalg.norm(rhs))
        if not math.isfinite(relative) or relative>self.tolerance:
            raise RuntimeError(f"Exact-density 3D influence residual {relative:.3e} exceeds {self.tolerance:.3e}")
        answer=np.column_stack(solutions)
        return (answer[:,0] if rhs.ndim==1 else answer),relative,iterations

    def apply(self,q,dt: float,time: float):
        """Correct conservative ``q[5,nz,ny,nx]`` in place at physical ``time``.

        Returned force and torque act on the body, with signs opposite the
        measured fluid momentum increment.  For SSPRK3 stage projections the
        step's net correction has impulse weights ``1/6, 2/3, 1``; the solver
        applies these weights to the three returned force/work diagnostics.
        """
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("IB projection requires positive finite dt")
        self._update_operators(float(time))
        ops = self.operators
        if tuple(q.shape) != (5,)+ops.shape:
            raise ValueError(f"Expected q shape {(5,)+ops.shape}, got {tuple(q.shape)}")
        if self.linear_solver=="torch_exact":
            return self._apply_torch_exact(q,dt,float(time))
        is_torch = type(q).__module__.startswith("torch")
        self._active_solve_device=self.solve_device or (str(q.device) if is_torch else "cpu")
        flat = q.reshape(5,-1)
        if is_torch:
            import torch
            key = str(q.device)
            indices = self._torch_indices.get(key)
            if indices is None:
                indices = torch.as_tensor(ops.active_indices,device=q.device,dtype=torch.long)
                self._torch_indices[key] = indices
            active = flat[:,indices].detach().cpu().numpy().astype(np.float64,copy=True)
        else:
            indices = ops.active_indices
            active = np.asarray(flat[:,indices],dtype=np.float64).copy()
        rho = active[0]
        if not np.isfinite(active).all() or np.any(rho <= 0):
            raise FloatingPointError("IB predictor has nonfinite state or nonpositive density")
        momentum = active[1:4].T
        rho_boundary = self.interpolation@rho
        momentum_boundary = self.interpolation@momentum
        if self.density_mode=="exact":
            mismatch=self.wall_velocity-self.interpolation@(momentum/rho[:,None])
            solve=lambda value:self._solve_exact(value,rho)
        else:
            mismatch = rho_boundary[:,None]*self.wall_velocity-momentum_boundary
            solve=self._solve
        if self.ns_flag:
            point_impulse_scaled,residual,iterations = solve(mismatch)
        else:
            normal_mismatch = np.einsum("ij,ij->i",mismatch,self.normals)
            normal_impulse,residual,iterations = solve(normal_mismatch)
            point_impulse_scaled = normal_impulse[:,None]*self.normals
        delta_momentum = self.operators.interpolation_transpose@point_impulse_scaled
        new_momentum = momentum+delta_momentum
        delta_energy = (np.sum(new_momentum*new_momentum,axis=1)-np.sum(momentum*momentum,axis=1))/(2*rho)
        active[1:4] = new_momentum.T
        active[4] += delta_energy
        if is_torch:
            flat[:,indices] = torch.as_tensor(active,device=q.device,dtype=q.dtype)
        else:
            flat[:,indices] = active
        momentum_trace = (self.interpolation@new_momentum)/rho_boundary[:,None]
        velocity_trace = self.interpolation@(new_momentum/rho[:,None])
        achieved_velocity = velocity_trace if self.density_mode=="exact" else momentum_trace
        slip = achieved_velocity-self.wall_velocity
        normal_slip = np.einsum("ij,ij->i",slip,self.normals)
        measure = np.linalg.norm(slip,axis=1) if self.ns_flag else np.abs(normal_slip)
        point_impulse = point_impulse_scaled*ops.cell_volume
        self.last_point_force = point_impulse/dt
        self.last_point_force_density = self.last_point_force/ops.surface_volumes[:,None]
        grid_impulse = delta_momentum*ops.cell_volume
        force = -grid_impulse.sum(axis=0)/dt
        center = self.rotation_center+self.translation_velocity*time
        torque = -np.cross(ops.active_coordinates-center,grid_impulse).sum(axis=0)/dt
        point_torque = -np.cross(self.points-center,point_impulse).sum(axis=0)/dt
        work_rate=float(np.sum(delta_energy)*ops.cell_volume/dt)
        surface_work_rate=float(np.sum(point_impulse*self.wall_velocity)/dt)
        projection_dissipation=float(.5*np.sum(delta_momentum*delta_momentum/rho[:,None])*ops.cell_volume/dt)
        trace_error=lambda trace:np.linalg.norm(trace-self.wall_velocity,axis=1) if self.ns_flag else abs(np.einsum("ij,ij->i",trace-self.wall_velocity,self.normals))
        diagnostics = {
            "time":float(time),"force":force.tolist(),"torque":torque.tolist(),
            "force_on_body":force.tolist(),"torque_on_body":torque.tolist(),
            "wall_slip_linf":float(measure.max()),
            "wall_slip_rms":float(np.sqrt(np.mean(measure*measure))),
            "normal_slip_linf":float(np.max(np.abs(normal_slip))),
            "tangential_slip_linf":float(np.linalg.norm(slip-normal_slip[:,None]*self.normals,axis=1).max()),
            "solve_relative_residual":residual,"linear_iterations":iterations,
            "wall_error_max":float(measure.max()),"linear_relative_residual":residual,
            "work_rate":work_rate,"surface_work_rate":surface_work_rate,
            "projection_dissipation_rate":projection_dissipation,
            "exact_energy_identity_error":abs(work_rate-surface_work_rate+projection_dissipation),
            "momentum_trace_wall_error":float(np.max(trace_error(momentum_trace))),
            "velocity_trace_wall_error":float(np.max(trace_error(velocity_trace))),
            "force_balance_error":float(np.linalg.norm(grid_impulse.sum(axis=0)-point_impulse.sum(axis=0))),
            "torque_balance_error":float(np.linalg.norm(torque-point_torque)),
            "delta_partition_error":ops.partition_error,
            "lagrangian_points":int(len(self.points)),"active_cells":int(len(ops.active_indices)),
            "matrix_nnz":int(self.matrix.nnz),
            "linear_solver":("matrix_free_pcg_geometry_torch_lu" if self.linear_solver=="torch" else "matrix_free_pcg_geometry_lu") if self.density_mode=="exact" else self.linear_solver,
            "density_mode":self.density_mode,
            "operator_builds":self.operator_builds,"factorizations":self.factorizations,
            "forcing_energy_convention":"preserve_internal_energy",
        }
        self.last_diagnostics = diagnostics
        return diagnostics

    def diagnostics(self):
        return dict(self.last_diagnostics)


__all__ = ["ImmersedBoundary3D","DeltaOperators3D","build_delta_operators","rotation_matrix"]
