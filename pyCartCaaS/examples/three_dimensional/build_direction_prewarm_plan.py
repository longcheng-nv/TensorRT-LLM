"""Record on-demand Cartesian direction compilations and build an FP64 divide-mode plan."""

import argparse
from contextlib import ExitStack
from functools import wraps
import json
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch


SCHEMA = "pycartcaas-direction-divide-twins-v1"


def eligible(key):
    if len(key) != 4:
        return False
    _, flags, alignments, mode = key
    return (mode in (2, 3) and len(alignments) == 19 and len(flags) >= 40
            and flags[0] in (0, 1, 2) and not flags[34]
            and (flags[33], flags[35]) in ((False, 1), (True, 4)))


def record(directory, command):
    if os.environ.get("PCC_CUTE_DIRECTION_PREWARM"):
        raise ValueError("Unset PCC_CUTE_DIRECTION_PREWARM to record an on-demand control.")
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        raise ValueError("Supply a Python case driver and its arguments after --.")
    driver = Path(command[0]).resolve(strict=True)
    from pycartcaas.core3d import cute_launch, energy_cute
    from pycartcaas.core3d.solver import Solver3D

    native_step = Solver3D.step
    native_compile = cute_launch.compile_launcher
    native_direction = energy_cute.fused_energy_direction.__code__
    physical_step = None
    rank = int(os.environ.get("RANK", os.environ.get("SLURM_PROCID", "0")))
    directory.mkdir(parents=True, exist_ok=True)
    profile = directory / f"direction-profile-rank-{rank}.jsonl"
    with profile.open("x") as output, ExitStack() as stack:
        @wraps(native_step)
        def profiled_step(solver, *args, **kwargs):
            nonlocal physical_step
            previous_step = physical_step
            physical_step = int(solver.state.iteration) + 1
            try:
                return native_step(solver, *args, **kwargs)
            finally:
                physical_step = previous_step

        @wraps(native_compile)
        def profiled_compile(*args, **kwargs):
            result = native_compile(*args, **kwargs)
            caller = sys._getframe(1)
            if physical_step is not None and caller.f_code is native_direction:
                key = caller.f_locals["key"]
                if eligible(key):
                    row = {"step": physical_step, "target": key[1:]}
                    output.write(json.dumps(row, separators=(",", ":")) + "\n")
                    output.flush()
            return result

        stack.enter_context(patch.object(Solver3D, "step", profiled_step))
        stack.enter_context(patch.object(cute_launch, "compile_launcher", profiled_compile))
        stack.enter_context(patch.object(sys, "argv", [str(driver), *command[1:]]))
        stack.enter_context(patch.object(sys, "path", [str(driver.parent), *sys.path]))
        runpy.run_path(str(driver), run_name="__main__")


def build(directory, output, steps):
    targets = {}
    for profile in sorted(directory.glob("direction-profile-rank-*.jsonl")):
        with profile.open() as stream:
            for line in stream:
                row = json.loads(line)
                target = row["target"]
                if row["step"] in steps and eligible((None, *target)):
                    targets[json.dumps(target, separators=(",", ":"))] = target
    if not targets:
        raise ValueError("No eligible direction compilations at the selected physical steps.")
    plan = {"schema": SCHEMA, "targets": [targets[key] for key in sorted(targets)]}
    output.write_text(json.dumps(plan, indent=2) + "\n")
    print(f"Wrote {len(targets)} divide-mode signatures to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    recorder = sub.add_parser("record", help="wrap a distributed Python case driver, once per rank")
    recorder.add_argument("--output-dir", type=Path, required=True)
    recorder.add_argument("driver", nargs=argparse.REMAINDER)
    generator = sub.add_parser("build", help="select observed late specializations")
    generator.add_argument("profile_dir", type=Path)
    generator.add_argument("output", type=Path)
    generator.add_argument("--steps", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if args.action == "record":
        record(args.output_dir, args.driver)
    else:
        build(args.profile_dir, args.output, set(args.steps))


if __name__ == "__main__":
    main()
