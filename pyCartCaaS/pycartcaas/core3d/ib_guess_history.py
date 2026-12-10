"""Material-marker normal impulses for an accepted Cartesian rotor step."""
import math
from functools import lru_cache
import numpy as np


@lru_cache(maxsize=3)
def _estimate_kernel(weights):
    import cupy as cp

    inputs = ["float64 last", "float64 older", "float64 ratio"]
    code = ["estimate = __dadd_rn(last, __dmul_rn(ratio, __dsub_rn(last, older)));"]
    for j, weight in enumerate(weights):
        inputs.extend(f"float64 {name}{j}" for name in ("now","prev","old","ratio"))
        code.append(f"double delta{j} = __dsub_rn(now{j}, prev{j});")
        code.append(f"double slope{j} = __dmul_rn(ratio{j}, __dsub_rn(prev{j}, old{j}));")
        code.append(f"estimate = __dadd_rn(estimate, __dmul_rn({weight}, __dsub_rn(delta{j}, slope{j})));")
    return cp.ElementwiseKernel(", ".join(inputs), "float64 estimate", "\n".join(code),
                                f"pcc_wall_stage_estimate_{len(weights)}")


def _step_ratio(current, last, older):
    if current is None or last is None or older is None or last <= older:
        return None
    ratio = (current - last) / (last - older)
    return ratio if 0. < ratio <= 2. else None


class NormalGuessHistory:
    def __init__(self, mode):
        if mode not in ("stage", "last", "stage-linear", "stage-innovation"):
            raise ValueError("Expected stage, last, stage-linear or stage-innovation for the wall PCG initial guess")
        self.mode = mode
        self.used = self.attempted = self.cold_retries = 0
        self.extrapolated = self.stage_fallbacks = 0
        self.innovation_uses = 0
        self.material_remaps = 0
        self.ratio_sum = 0.
        self.finite_ratios = 0
        self.reset()

    def reset(self):
        self.accepted = self.accepted_times = ()
        self.older = self.older_times = ()
        self.pending_times = None
        self.end_time = None
        self.pending = None

    def begin(self, time):
        if time != self.end_time:
            self.reset()
        self.pending = []
        self.pending_times = []

    def remap_material(self, previous, current):
        """Keep converged impulses on locally retained markers after a blade migration."""
        if previous is not None and np.array_equal(previous,current):
            return
        collecting_first = self.pending is not None and not self.pending
        if previous is None or not len(previous) or not len(current):
            common=()
        else:
            common,old_rows,new_rows=np.intersect1d(previous,current,assume_unique=True,return_indices=True)
        if not len(common):
            self.reset()
            if collecting_first:
                self.pending,self.pending_times=[],[]
            return
        vectors=self.accepted or self.older or self.pending
        if not vectors:
            return
        if hasattr(vectors[0],"__cuda_array_interface__"):
            import cupy as xp
        else:
            xp=np
        old_rows,new_rows=xp.asarray(old_rows),xp.asarray(new_rows)
        def migrate(vector):
            if len(common)==len(current):
                return vector[old_rows]
            result=xp.zeros(len(current),dtype=vector.dtype)
            result[new_rows]=vector[old_rows]
            return result
        accepted=tuple(map(migrate,self.accepted))
        older=tuple(map(migrate,self.older))
        pending=None if self.pending is None else list(map(migrate,self.pending))
        self.accepted,self.older,self.pending=accepted,older,pending
        self.material_remaps+=1

    def candidate(self, time=None):
        if self.pending is None:
            return None
        if self.mode == "last":
            previous = self.pending or self.accepted
            return previous[-1] if previous else None
        stage = len(self.pending)
        if stage >= len(self.accepted):
            return None
        last = self.accepted[stage]
        if self.mode not in ("stage-linear", "stage-innovation"):
            return last
        ratio = (_step_ratio(time, self.accepted_times[stage], self.older_times[stage])
                 if stage < len(self.older) else None)
        if ratio is None:
            self.stage_fallbacks += 1
            return last

        self.extrapolated += 1
        weights = ((), (.25,), (.5,.25))[stage] if self.mode == "stage-innovation" else ()
        terms = []
        for j in range(len(weights)):
            earlier = _step_ratio(self.pending_times[j], self.accepted_times[j], self.older_times[j])
            if earlier is None:
                weights, terms = (), []
                break
            terms.extend((self.pending[j],self.accepted[j],self.older[j],earlier))
        self.innovation_uses += bool(terms)
        older = self.older[stage]
        if hasattr(last, "__cuda_array_interface__"):
            return _estimate_kernel(weights)(last,older,ratio,*terms)
        result = last + ratio * (last - older)
        for j,weight in enumerate(weights):
            now,prev,old,earlier = terms[4*j:4*j+4]
            result = result + weight*((now-prev)-earlier*(prev-old))
        return result

    def append(self, solution, info, time=None):
        if self.pending is None:
            return
        # A solve returns private output. Pose workspaces and the grid impulse
        # never modify this material-order vector.
        self.pending.append(solution)
        self.pending_times.append(time)
        if "root_gpu_initial_ratio" in info:
            self.attempted += 1
            self.used += int(info["root_gpu_guess_used"])
            ratio = info["root_gpu_initial_ratio"]
            if math.isfinite(ratio):
                self.ratio_sum += ratio
                self.finite_ratios += 1

    def commit(self, time):
        if self.pending is not None and len(self.pending) == 3:
            if self.mode in ("stage-linear","stage-innovation"):
                self.older, self.older_times = self.accepted, self.accepted_times
            self.accepted, self.accepted_times = tuple(self.pending), tuple(self.pending_times)
            self.end_time = time
        self.pending = self.pending_times = None

    def abort(self):
        self.pending = self.pending_times = None

    def statistics(self):
        return dict(mode=self.mode, attempted=self.attempted+self.cold_retries, used=self.used, cold_retries=self.cold_retries,
                    extrapolated=self.extrapolated, stage_fallbacks=self.stage_fallbacks,
                    innovation_uses=self.innovation_uses,
                    material_remaps=self.material_remaps,
                    mean_initial_residual_ratio=self.ratio_sum/self.finite_ratios if self.finite_ratios else None)
