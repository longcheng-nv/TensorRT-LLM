"""Explicit root-only GPU execution of the exact-density influence solve.

Small surfaces use the original density-weighted Gram and float64 Cholesky.
Large surfaces use exact-density PCG with spatial block
Jacobi: Morton ordering, principal geometry-Gram blocks, and their unshifted
Cholesky factors. Large GPU normal solves can assemble a bounded sparse matrix
for each stage. The final residual uses the original matrix-free operator.
Only the bounded principal blocks are dense. No global dense surface
matrix is allocated for the large strategy. Both paths validate the original
operator and never regularize or switch strategy following a numerical failure.
"""
from __future__ import annotations

import math
import os
import numpy as np


def _morton_order(points):
    points = np.asarray(points, dtype=np.float64)
    extent = np.maximum(np.ptp(points, axis=0), np.finfo(float).eps)
    integer = np.floor((points-points.min(axis=0))/extent*(2**15-1)).astype(np.uint64)
    code = np.zeros(len(points), dtype=np.uint64)
    for bit in range(15):
        for direction in range(3):
            code |= ((integer[:, direction] >> bit) & 1) << (3*bit+direction)
    return np.argsort(code, kind="stable")


class RootGPUInfluenceSolve:
    """One pose's exact influence solver, allocated on the designated root only.

    Strategy is selected *before solving* by the explicit ``small_dense_limit``
    (default2048 markers). It is recorded in ``last_info``. A failed factor or
    original-operator residual raises; there is no fallback. CuPy CUDA13 is an
    optional dependency of the large strategy, not of small Torch Cholesky.
    ``solve`` accepts NumPy arrays and returns ``(solution,residual,iterations)``.
    ``coalesced_blocks=True`` is an explicit large-NS graph8 storage candidate:
    a second FP64 transposed-factor payload is charged to max_block_bytes.
    It changes factor addresses only, retaining the per-RHS j-ordered sums.
    ``geometry_matrix`` may borrow an existing pose's unweighted NS I I.T
    solely for principal-block slicing. The corresponding normal-projected
    Gram can be supplied explicitly as ``normal_geometry_matrix``.
    """

    def __init__(self, operators, normals, ns_flag, device, *, tolerance=1e-9,
                 max_iterations=5000, small_dense_limit=2048, block_size=256,
                 max_block_bytes=512*1024**2, graph_batch_size=0, coalesced_blocks=False,
                 geometry_matrix=None, precomputed_blocks=None, normal_geometry_matrix=None):
        if ns_flag not in (0, 1) or not math.isfinite(tolerance) or not 0<tolerance<1:
            raise ValueError("ns_flag must be0/1 and tolerance must be finite in(0,1)")
        if not isinstance(max_iterations, int) or max_iterations<1:
            raise ValueError("max_iterations must be positive")
        if not isinstance(small_dense_limit, int) or small_dense_limit<0:
            raise ValueError("small_dense_limit must be nonnegative")
        if not isinstance(block_size, int) or block_size<1:
            raise ValueError("block_size must be positive")
        if not isinstance(max_block_bytes, int) or max_block_bytes<1:
            raise ValueError("max_block_bytes must be positive")
        if type(graph_batch_size) is not int or graph_batch_size not in (0,8):
            raise ValueError("graph_batch_size must be0 (original execution) or8")
        if type(coalesced_blocks) is not bool:
            raise ValueError("coalesced_blocks must be a bool")
        if geometry_matrix is not None and not ns_flag:
            raise ValueError("geometry_matrix reuse is supported only for NS")
        if normal_geometry_matrix is not None and ns_flag:
            raise ValueError("normal_geometry_matrix requires a normal projection")
        self.operators = operators
        self.geometry_matrix = geometry_matrix if ns_flag else normal_geometry_matrix
        self.normals = np.asarray(normals, dtype=np.float64)
        self.ns_flag, self.tolerance, self.max_iterations = ns_flag, tolerance, max_iterations
        # Large geometry LU often attains much better than its nominal CG
        # tolerance. Keep the GPU recurrence comparably accurate so its larger
        # iteration count does not introduce a new projection-noise floor.
        self.inner_rtol = min(.1*tolerance,1e-12)
        self.count, self.active_count = operators.interpolation.shape
        if self.normals.shape!=(self.count,3) or not np.isfinite(self.normals).all() or not np.allclose(np.linalg.norm(self.normals,axis=1),1.,atol=1e-10):
            raise ValueError("Finite unit normals with shape(marker_count,3) required")
        self.device = str(device)
        if not self.device.startswith("cuda"):
            raise ValueError("root_gpu requires an explicit CUDA root device")
        self.device_index = int(self.device.split(":",1)[1]) if ":" in self.device else 0
        self.factorizations = 0
        self.last_info = {}
        self.strategy = "small_dense" if self.count<=small_dense_limit else "spatial_block_pcg"
        if graph_batch_size and (self.strategy!="spatial_block_pcg" or ns_flag!=1):
            raise ValueError("graph_batch_size8 requires the large NS strategy; small dense and Euler graph requests are unsupported")
        if coalesced_blocks and (self.strategy!="spatial_block_pcg" or ns_flag!=1 or graph_batch_size!=8):
            raise ValueError("coalesced_blocks requires the large NS graph_batch_size8 strategy")
        self.graph_batch_size=graph_batch_size
        self.coalesced_blocks=coalesced_blocks
        self._graph_execution=None
        self.block_size = block_size
        self.block_storage_bytes = 0
        self.block_mirror_bytes = 0
        self.geometry_matrix_reused=False
        if self.strategy=="small_dense":
            from .ib_gpu_exact import TorchExactIBProjector
            self.small = TorchExactIBProjector(operators,self.normals,ns_flag,self.device,
                tolerance=tolerance,gram_backend="sparse")
            self.preconditioner_setups = 0
        else:
            self._setup_blocks(max_block_bytes, precomputed_blocks)
            self.preconditioner_setups = 1

    def _setup_blocks(self, max_block_bytes, precomputed=None):
        from .ib_root_gpu_blocks import block_layout,interpolation_csr,_assemble_principal_blocks,principal_blocks_from_matrix
        # Reject a prohibited allocation before any sparse Gram, dense blocks
        # or optional CUDA imports. Keep the immutable pose's CSR buffers intact.
        block_layout(self.count,self.block_size,max_block_bytes,mirror=self.coalesced_blocks)
        if precomputed is not None:
            # Same interpolation CSR and principal geometry blocks, built off the main thread
            # by the pose builder (ib_geometry_prefetch._root_preparation), or on the device
            # (ib_gpu_kernels.device_root_preparation: bitwise the same blocks, CuPy arrays).
            I,prepared=precomputed
            if self.geometry_matrix is None and not getattr(prepared,'device_resident',False):
                raise ValueError('precomputed host blocks require the matching geometry matrix')
            self.geometry_matrix_reused=True
        else:
            I=interpolation_csr(self.operators.interpolation)
            points=I@self.operators.active_coordinates
            order=_morton_order(points)
        if precomputed is not None:
            pass
        elif self.geometry_matrix is None:
            prepared=_assemble_principal_blocks(I,self.normals,self.ns_flag,order,
                block_size=self.block_size,max_block_bytes=max_block_bytes)
        else:
            if getattr(self.geometry_matrix,'shape',None)!=(self.count,self.count):
                raise ValueError('Geometry matrix shape must match marker count')
            prepared=principal_blocks_from_matrix(self.geometry_matrix,order,
                block_size=self.block_size,max_block_bytes=max_block_bytes)
            self.geometry_matrix_reused=True
        try:
            import cupy as cp
            import cupyx
            import cupyx.scipy.sparse as cs
        except ImportError as exc:
            raise ImportError("Large root_gpu requires optional cupy-cuda13x; no CPU/dense fallback is used") from exc
        self.cp = cp
        # Interpolation first moments recover physical marker locations except
        # at a periodic seam. Either ordering is a preconditioner only; the
        # unchanged original operator determines every accepted solution.
        bs,blocks_count=prepared.block_size,prepared.block_count
        self.block_storage_bytes=prepared.storage_bytes
        self.block_mirror_bytes=prepared.storage_bytes if self.coalesced_blocks else 0
        with cp.cuda.Device(self.device_index):
            self.I = cs.csr_matrix(I)
            self.IT = self.I.T.tocsr()
            self.gpu_normals = cp.asarray(self.normals)
            self.index = cp.asarray(prepared.index)
            self.valid = cp.asarray(prepared.valid)
            self.inverse_order = cp.asarray(prepared.inverse_order)
            # Every nonpadding block is an original SPD principal submatrix.
            # Padding is a separate identity block, used only for zero RHS
            # slots. No original matrix entry or diagonal is changed.
            with cupyx.errstate(linalg="raise"):
                factors = cp.linalg.cholesky(cp.asarray(prepared.blocks))
                identity = cp.broadcast_to(cp.eye(bs),(blocks_count,bs,bs)).copy()
                self.inverse_lower = cp.linalg.solve(factors,identity)
            if not bool(cp.isfinite(self.inverse_lower).all()):
                raise RuntimeError("Nonfinite spatial block Cholesky inverse; no regularization applied")
        self.block_count = blocks_count
        self.normal_pattern = getattr(prepared, "normal_pattern", None)

    def _precondition(self, residual):
        cp = self.cp
        selected = residual[self.index]*self.valid
        lower = cp.matmul(self.inverse_lower,selected)
        result = cp.matmul(self.inverse_lower.swapaxes(1,2),lower).reshape(-1,residual.shape[1])[:self.count]
        return result[self.inverse_order]

    def _operator(self, value, invrho, spread=None):
        cp = self.cp
        if self.ns_flag:
            return self.I@((self.IT@value)*invrho[:,None])
        source = self.IT@(self.gpu_normals*value)
        if spread is not None:
            spread.append(source)
        trace = self.I@(source*invrho[:,None])
        return cp.sum(trace*self.gpu_normals,axis=1,keepdims=True)

    def _small_solve(self, rhs, rho):
        import torch
        helper = self.small
        with torch.no_grad():
            b = torch.as_tensor(rhs,device=self.device,dtype=torch.float64)
            invrho = torch.as_tensor(1/rho,device=self.device,dtype=torch.float64)
            gram = helper._weighted_gram(invrho)
            factor,info = torch.linalg.cholesky_ex(gram,check_errors=False)
            if int(info.item())!=0:
                raise RuntimeError(f"Root exact Cholesky failed at minor{int(info.item())}; no regularization applied")
            self.factorizations += 1
            x = torch.cholesky_solve(b,factor)
            norm = torch.linalg.vector_norm(b,dim=0)
            safe = torch.where(norm>0,norm,torch.ones_like(norm))
            for refinement in range(4):
                residual = b-helper._operator(x,invrho)
                columns = torch.linalg.vector_norm(residual,dim=0)/safe
                if bool((torch.isfinite(columns)&(columns<=self.tolerance)).all().item()):
                    break
                if refinement==3:
                    raise RuntimeError(f"Root original-operator Cholesky residual exceeds{self.tolerance}; no fallback")
                x += torch.cholesky_solve(residual,factor)
            relative = float((torch.linalg.vector_norm(residual)/torch.where(torch.linalg.vector_norm(b)>0,torch.linalg.vector_norm(b),b.new_ones(()))).item())
            self.last_info = {"root_gpu_strategy":self.strategy,"root_gpu_dense_matrix_bytes":self.count*self.count*8,
                "root_gpu_dependency":"torch "+torch.__version__,
                "root_gpu_block_factor_bytes":0,"root_gpu_column_residuals":columns.cpu().tolist(),
                "root_gpu_parallel_iterations":refinement,"root_gpu_density_factorizations":self.factorizations,
                "root_gpu_original_operator_residual":relative}
            return x.cpu().numpy(),relative,refinement

    def _large_solve(self, rhs, rho, device_output=False, initial_guess=None, force_factor=False, input_flags=None, normal_spread=None):
        cp = self.cp
        if self.graph_batch_size and not device_output:
            with cp.cuda.Device(self.device_index):
                if self._graph_execution is None:
                    from .ib_root_gpu_graph import GraphPCGExecution
                    self._graph_execution=GraphPCGExecution(self,self.graph_batch_size)
                solution,relative,iterations,info=self._graph_execution.solve(rhs,rho)
                self.last_info=info
                return solution,relative,iterations
        with cp.cuda.Device(self.device_index):
            b,invrho = cp.asarray(rhs),cp.asarray(1/rho)
            norm = cp.sqrt(cp.sum(b*b,axis=0))
            safe = cp.where(norm>0,norm,1.)
            recurrence_rhs = b
            base = None
            initial_ratio = None
            at_tolerance = False
            weighted = None
            # At tight tolerances the rounded expanded matrix can differ from the
            # interpolation/spreading product enough to fail its original residual.
            # Small systems at that tolerance use the original product directly.
            if self.normal_pattern is not None and not (self.count < 4096 and self.tolerance <= 1e-12):
                from .ib_normal_gpu import stage_matrix
                boxes=getattr(self,"normal_support_boxes",None)
                pattern=self.normal_pattern
                if force_factor and getattr(self,"exact_sparse_pattern",None) is not None:
                    pattern=self.exact_sparse_pattern()
                if getattr(self,"normal_overlap_cache",False) and not force_factor:
                    from .ib_gram_overlap import overlap_matrix
                    weighted=overlap_matrix(cp,self,pattern,invrho,boxes)
                elif getattr(self,"normal_row_cache",False) and not force_factor:
                    from .ib_gram_tile import weighted_matrix
                    weighted=weighted_matrix(cp,self.I,pattern,self.gpu_normals,invrho,
                                             boxes,getattr(self,"normal_mirror",None))
                else:
                    weighted=stage_matrix(cp,self.I,pattern,self.gpu_normals,invrho,boxes=boxes)
            invalid_curvature = cp.zeros((), dtype=cp.bool_)
            fused_normal = weighted is not None and self.block_size == 32 and self.count >= 4096
            workspace = getattr(self, "normal_pcg_workspace", None)
            fused_guess = (initial_guess is not None and fused_normal
                           and getattr(workspace, "fuse_initial_guess", False))
            defer_status = (fused_normal and getattr(workspace, "device_status", False)
                            and (initial_guess is None or fused_guess))
            if initial_guess is not None and not fused_guess:
                # Solve A delta = b - A x0 using the original ||b|| target.
                image = weighted @ initial_guess if weighted is not None else self._operator(initial_guess, invrho)
                r0 = b - image
                ratio = cp.sqrt(cp.sum(r0*r0,axis=0)) / safe
                initial_ratio = float(cp.where(norm>0, ratio, cp.inf).item())
                if math.isfinite(initial_ratio) and initial_ratio < 1.:
                    recurrence_rhs, base = r0, initial_guess
                    at_tolerance = initial_ratio <= self.inner_rtol
            if at_tolerance:
                x, counts = cp.zeros_like(b), cp.zeros(1, dtype=cp.int64)
            elif fused_normal:
                from .ib_normal_pcg import solve32
                solve = workspace.solve if workspace is not None else solve32
                kernel_norm = cp.where(input_flags.all(),norm,0.) if input_flags is not None else norm
                result = solve(cp, weighted, self.inverse_lower, self.index, recurrence_rhs, kernel_norm,
                                    self.inner_rtol, self.max_iterations,
                                    **({"initial_guess": initial_guess} if fused_guess else {}),
                                    **({"defer_status": True} if defer_status else {}),
                                    **({"force_factor": True} if force_factor else {}))
                x, counts = result[:2]
                if fused_guess and not defer_status:
                    initial_ratio = workspace.last_initial_ratio
            else:
                x = cp.zeros_like(b)
                residual = recurrence_rhs.copy()
                active = norm>0
                counts = cp.zeros(b.shape[1],dtype=cp.int64)
                z = self._precondition(residual)
                direction = z.copy()
                rz = cp.sum(residual*z,axis=0)
                # Same per-column rtol policy as reference PCG. Independent RHS
                # are advanced together; no block Krylov approximation is made.
                for iteration in range(self.max_iterations):
                    counts += active
                    applied = weighted @ direction if weighted is not None else self._operator(direction,invrho)
                    denominator = cp.sum(direction*applied,axis=0)
                    invalid_curvature |= cp.any(active&((denominator<=0)|~cp.isfinite(denominator)))
                    alpha = cp.where(active,rz/cp.where(active,denominator,1.),0.)
                    x += direction*alpha
                    residual -= applied*alpha
                    columns = cp.sqrt(cp.sum(residual*residual,axis=0))/safe
                    active = columns>self.inner_rtol
                    if not bool(cp.any(active)):
                        break
                    z = self._precondition(residual)
                    next_rz = cp.sum(residual*z,axis=0)
                    beta = cp.where(active,next_rz/cp.where(active,rz,1.),0.)
                    direction = (z+direction*beta)*active
                    rz = cp.where(active,next_rz,rz)
                else:
                    raise RuntimeError(f"Root exact PCG exceeded{self.max_iterations}iterations; no fallback")
            if base is not None:
                x = x + base
            staged_spread=[] if normal_spread is not None else None
            original_fused = False
            if (defer_status and not force_factor and os.getenv("PCC_WALL_ORIGINAL_FUSION") == "1"
                    and getattr(self._operator,"__func__",None) is RootGPUInfluenceSolve._operator):
                from . import ib_normal_original
                original_fused = ib_normal_original.supported(self,x,invrho)
            if original_fused:
                original = b-ib_normal_original.apply(self,x,invrho,staged_spread)
            else:
                original = b-(self._operator(x,invrho,staged_spread) if staged_spread is not None else self._operator(x,invrho))
            columns = cp.sqrt(cp.sum(original*original,axis=0))/safe
            if defer_status:
                rhs_norm = cp.linalg.norm(b)
                relative_device = cp.linalg.norm(original)/cp.where(rhs_norm>0, rhs_norm, 1.)
                metrics = [counts[0], columns[0], relative_device]
                if fused_guess:
                    metrics.append(result[2][0])
                if input_flags is not None:
                    metrics.extend((input_flags[0],input_flags[1]))
                # Integer iteration counts are bounded by max_iterations (int32).
                host = cp.stack(metrics).get()
                it = int(host[0])
                if input_flags is not None:
                    if not host[-2]:
                        raise ValueError(f"Expected finite RHS shape{(self.count,1)}")
                    if not host[-1]:
                        raise ValueError("Expected positive finite active-cell density")
                if it == -1:
                    raise RuntimeError("Root exact PCG lost a positive finite search curvature")
                if it < 0:
                    raise RuntimeError(f"Root exact PCG exceeded{self.max_iterations}iterations; no fallback")
                if original_fused and (not np.isfinite(host[1]) or host[1] >= .75*self.tolerance):
                    # Resolve near-threshold or inconclusive rounding with the ordinary CSR path.
                    if staged_spread is not None:
                        staged_spread.clear()
                    original = b-(self._operator(x,invrho,staged_spread) if staged_spread is not None else self._operator(x,invrho))
                    host[1:3] = cp.stack(((cp.sqrt(cp.sum(original*original,axis=0))/safe)[0],
                                         cp.linalg.norm(original)/cp.where(rhs_norm>0,rhs_norm,1.))).get()
                    original_fused = False
                if not np.isfinite(host[1]) or host[1]>self.tolerance:
                    raise RuntimeError(f"Root original-operator PCG residual exceeds{self.tolerance}; no fallback")
                count_array, column_residuals, relative = np.array([it]), [float(host[1])], float(host[2])
                if fused_guess:
                    initial_ratio = float(host[3])
            else:
                if bool(invalid_curvature):
                    raise RuntimeError("Root exact PCG lost a positive finite search curvature")
                if not bool(cp.all(cp.isfinite(columns)&(columns<=self.tolerance))):
                    raise RuntimeError(f"Root original-operator PCG residual exceeds{self.tolerance}; no fallback")
                relative = float(cp.linalg.norm(original)/cp.where(cp.linalg.norm(b)>0,cp.linalg.norm(b),1.))
                count_array = cp.asnumpy(counts)
                column_residuals = cp.asnumpy(columns).tolist()
            self.last_info = {"root_gpu_strategy":self.strategy,"root_gpu_dense_matrix_bytes":0,
                "root_gpu_dependency":"cupy "+cp.__version__,
                "root_gpu_block_factor_bytes":self.block_storage_bytes,"root_gpu_block_size":min(self.block_size,self.count),
                "root_gpu_block_count":self.block_count,"root_gpu_preconditioner":"Morton principal-block Cholesky (no shifts, no overlapping sum)",
                "root_gpu_internal_rtol":self.inner_rtol,
                "root_gpu_column_residuals":column_residuals,"root_gpu_parallel_iterations":int(count_array.max()),
                "root_gpu_original_operator_residual":relative}
            if not self.ns_flag:
                self.last_info["root_gpu_normal_operator"] = ("stage_density_graph32" if fused_normal else
                                                              "stage_density_csr" if weighted is not None else
                                                              "matrix_free")
            if fused_normal and not force_factor:
                fsai=getattr(workspace,"sparse_inverse",None)
                if fsai is not None and fsai.matrix is not None:
                    self.last_info.update(root_gpu_preconditioner="factorized sparse approximate inverse",
                        root_gpu_fsai_row_cap=fsai.cap,root_gpu_fsai_builds=fsai.builds,
                        root_gpu_fsai_level=fsai.active_level,root_gpu_fsai_storage=fsai.active_storage,
                        root_gpu_fsai_order=fsai.ordering,
                        root_gpu_fsai_nnz=fsai.matrix.nnz)
                elif getattr(workspace,"factor_precision",0):
                    self.last_info["root_gpu_pcg_preconditioner_precision"]=("fp64","factor32","apply32")[workspace.factor_precision]
            self.last_info["root_gpu_fused_original_operator"] = original_fused
            if initial_guess is not None:
                self.last_info.update(root_gpu_initial_ratio=initial_ratio,
                                      root_gpu_guess_used=initial_ratio < 1. if fused_guess else base is not None)
            if staged_spread is not None:
                # Publish only the converged call. Failed warm/contracted attempts
                # leave the caller's holder empty for the cold/original retry.
                normal_spread.extend(staged_spread)
                self.last_info["root_gpu_shared_normal_rows"] = int(staged_spread[0].shape[0])
            return (cp.ascontiguousarray(x) if device_output else cp.asnumpy(x)),relative,int(count_array.sum())

    def solve(self, rhs, rho, *, device_output=False, initial_guess=None, force_factor=False, normal_spread=None):
        """Host NumPy inputs (original) or CuPy device inputs on this solver's device.

        Device inputs reach the same solve with identical values (the RHS is copied, 1/rho is an
        IEEE division either way); ``device_output=True`` returns a C-contiguous CuPy solution
        instead of a host copy. The small dense strategy stages device inputs through the host.
        """
        device_input = not isinstance(rhs, np.ndarray) and hasattr(rhs, "__cuda_array_interface__")
        if normal_spread is not None and (not isinstance(normal_spread,list) or normal_spread
                or self.ns_flag or not device_input or not device_output or self.strategy=="small_dense"
                or self.graph_batch_size):
            raise ValueError("An empty normal spread holder requires a large device-output normal PCG solve")
        if initial_guess is not None:
            if (self.ns_flag or self.strategy == "small_dense" or not device_input
                    or not isinstance(initial_guess, self.cp.ndarray)
                    or initial_guess.device.id != self.device_index or initial_guess.shape != rhs.shape
                    or initial_guess.dtype != self.cp.float64):
                raise ValueError("A wall-normal PCG initial guess must match the material-marker FP64 device RHS")
        if device_input and self.strategy!="small_dense":
            return self._solve_device(rhs, rho, device_output, initial_guess,force_factor=force_factor,normal_spread=normal_spread)
        if device_input:
            import cupy as cp
            rhs, rho = cp.asnumpy(rhs), cp.asnumpy(rho)
        rhs,rho = np.asarray(rhs,dtype=np.float64),np.asarray(rho,dtype=np.float64)
        vector = rhs.ndim==1
        if vector:
            rhs = rhs[:,None]
        expected_columns = 3 if self.ns_flag else 1
        if rhs.shape!=(self.count,expected_columns) or not np.isfinite(rhs).all():
            raise ValueError(f"Expected finite RHS shape{(self.count,expected_columns)}")
        if rho.shape!=(self.active_count,) or not np.isfinite(rho).all() or np.any(rho<=0):
            raise ValueError("Expected positive finite active-cell density")
        solution,residual,iterations = self._small_solve(rhs,rho) if self.strategy=="small_dense" else self._large_solve(rhs,rho)
        self.last_info.update(root_gpu_geometry_matrix_reused=self.geometry_matrix_reused,
            root_gpu_coalesced_blocks=self.coalesced_blocks,root_gpu_block_mirror_bytes=self.block_mirror_bytes)
        solution = solution[:,0] if vector else solution
        if device_output:
            import cupy as cp
            with cp.cuda.Device(self.device_index):
                solution = cp.ascontiguousarray(cp.asarray(solution))
        return solution,residual,iterations

    def _solve_device(self, rhs, rho, device_output, initial_guess=None, *, force_factor=False, normal_spread=None):
        """Large strategy on CuPy inputs produced on the caller's current stream (same device)."""
        cp = self.cp
        with cp.cuda.Device(self.device_index):
            vector = rhs.ndim==1
            if vector:
                rhs = rhs[:,None]
                if initial_guess is not None:
                    initial_guess = initial_guess[:, None]
            expected_columns = 3 if self.ns_flag else 1
            if rhs.shape!=(self.count,expected_columns) or rhs.dtype!=cp.float64:
                raise ValueError(f"Expected finite RHS shape{(self.count,expected_columns)}")
            good_rhs=cp.isfinite(rhs).all()
            if rho.shape!=(self.active_count,) or rho.dtype!=cp.float64:
                if not bool(good_rhs):
                    raise ValueError(f"Expected finite RHS shape{(self.count,expected_columns)}")
                raise ValueError("Expected positive finite active-cell density")
            workspace=getattr(self,"normal_pcg_workspace",None)
            deferred=(getattr(workspace,"defer_inputs",False) and getattr(workspace,"device_status",False)
                      and self.count>=4096 and self.block_size==32 and self.normal_pattern is not None
                      and (initial_guess is None or workspace.fuse_initial_guess))
            good_rho=(cp.isfinite(rho)&(rho>0)).all()
            opts={}
            if normal_spread is not None:
                opts["normal_spread"]=normal_spread
            if deferred:
                # Bad input takes the zero-vector device exit, then reports the
                # original validation error before any projection is published.
                opts["input_flags"]=cp.stack((good_rhs,good_rho))
            else:
                if not bool(good_rhs):
                    raise ValueError(f"Expected finite RHS shape{(self.count,expected_columns)}")
                if not bool(good_rho):
                    raise ValueError("Expected positive finite active-cell density")
            if force_factor:
                opts["force_factor"]=True
            if self.graph_batch_size:
                if self._graph_execution is None:
                    from .ib_root_gpu_graph import GraphPCGExecution
                    self._graph_execution=GraphPCGExecution(self,self.graph_batch_size)
                if self._graph_execution.fast_execution:
                    # Opt-in (PCC_IB_ROOT_FAST): same recurrence, checks and values, fewer host reads.
                    solution,relative,iterations,info=self._graph_execution.solve_device_fast(rhs,rho)
                else:
                    solution,relative,iterations,info=self._graph_execution.solve_device(rhs,rho)
                self.last_info=info
            else:
                # The original recurrence accepts CuPy arrays unchanged (cp.asarray is a no-op).
                try:
                    solution,relative,iterations=self._large_solve(rhs,rho,device_output=True,initial_guess=initial_guess,**opts)
                except RuntimeError as exc:
                    workspace=getattr(self,"normal_pcg_workspace",None)
                    if (force_factor or not (getattr(workspace,"factor_contraction",False) or getattr(workspace,"direction_mode",0)
                                             or getattr(workspace,"factor_precision",0)
                                             or getattr(workspace,"sparse_inverse",None) is not None
                                             or getattr(workspace,"morton_layout",None) is not None
                                             or getattr(self,"exact_sparse_pattern",None) is not None
                                             or getattr(self,"normal_mirror",None) is not None) or
                            not str(exc).startswith(("Root exact PCG lost", "Root exact PCG exceeded",
                                                     "Root original-operator PCG residual"))):
                        raise
                    # Reassociation can perturb a poorly conditioned preconditioner.
                    # Retry the unchanged RHS with the two original triangular products.
                    opts["force_factor"]=True
                    solution,relative,iterations=self._large_solve(rhs,rho,device_output=True,
                        initial_guess=initial_guess,**opts)
                    self.last_info["root_gpu_symmetric_gram_fallback"]=getattr(self,"normal_mirror",None) is not None
                    self.last_info["root_gpu_factor_product_fallback"]=bool(getattr(workspace,"factor_contraction",False))
                    if getattr(workspace,"factor_precision",0):
                        self.last_info["root_gpu_precision_fallback"]=True
                    if getattr(workspace,"sparse_inverse",None) is not None:
                        self.last_info["root_gpu_fsai_fallback"]=True
                    self.last_info["root_gpu_direction_fallback"]=bool(getattr(workspace,"direction_mode",0))
                    self.last_info["root_gpu_morton_fallback"]=getattr(workspace,"morton_layout",None) is not None
                    self.last_info["root_gpu_graph_envelope_fallback"]=getattr(self,"exact_sparse_pattern",None) is not None
            self.last_info.update(root_gpu_geometry_matrix_reused=self.geometry_matrix_reused,
                root_gpu_coalesced_blocks=self.coalesced_blocks,root_gpu_block_mirror_bytes=self.block_mirror_bytes)
            solution = solution[:,0] if vector else solution
            if not device_output:
                solution = cp.asnumpy(solution)
            return solution,relative,iterations

    def async_supported(self):
        return self.strategy!="small_dense" and bool(self.graph_batch_size) and self.ns_flag==1

    def solve_async(self, rhs, rho):
        """_solve_device (Navier-Stokes graph strategy, CuPy inputs on the caller's stream, device output)
        without host reads: the input checks become device flags of the returned PendingSolve, read with the
        solve's own checks and raised in the original order (PendingSolve.read); finish_async completes it."""
        cp = self.cp
        with cp.cuda.Device(self.device_index):
            if rhs.ndim!=2 or rhs.shape!=(self.count,3) or rhs.dtype!=cp.float64:
                raise ValueError(f"Expected finite RHS shape{(self.count,3)}")
            if rho.shape!=(self.active_count,) or rho.dtype!=cp.float64:
                raise ValueError("Expected positive finite active-cell density")
            rhs_ok = cp.isfinite(rhs).all()
            rho_ok = (cp.isfinite(rho)&(rho>0)).all()
            if self._graph_execution is None:
                from .ib_root_gpu_graph import GraphPCGExecution
                self._graph_execution=GraphPCGExecution(self,self.graph_batch_size)
            return self._graph_execution.solve_device_async(rhs,rho,rhs_ok,rho_ok)

    def finish_async(self, pending):
        """_solve_device's bookkeeping for a PendingSolve that read() completed: (solution, residual, iterations)."""
        solution,relative,iterations,info = pending.result
        self.last_info=info
        self.last_info.update(root_gpu_geometry_matrix_reused=self.geometry_matrix_reused,
            root_gpu_coalesced_blocks=self.coalesced_blocks,root_gpu_block_mirror_bytes=self.block_mirror_bytes)
        return solution,relative,iterations


__all__ = ["RootGPUInfluenceSolve"]
