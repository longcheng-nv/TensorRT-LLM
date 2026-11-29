"""Launch one flow subdomain per GPU; use torchrun/NCCL on this host."""
from pathlib import Path
import argparse
import os
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpus', type=int, default=4)
    parser.add_argument('--devices', help='Physical CUDA device indices, e.g. 0,1,2,3')
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--end-time', type=float)
    parser.add_argument('--steps', type=int, help='Explicit step cap; ordinary run is incomplete if time target is not reached')
    parser.add_argument('--restart', type=Path)
    parser.add_argument('--frame-interval', type=float)
    parser.add_argument('--frame-size', type=int)
    parser.add_argument('--no-render', action='store_true')
    parser.add_argument('--compile-rhs', action='store_true', help='Enable the verified compiled float64 fluid/filter path')
    parser.add_argument('--benchmark', action='store_true')
    parser.add_argument('--benchmark-with-ib', action='store_true')
    parser.add_argument('--warmup', type=int, default=3)
    args = parser.parse_args()
    if args.gpus < 1:
        parser.error('--gpus must be positive')
    project = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment['PYTHONPATH'] = str(project) + os.pathsep + environment.get('PYTHONPATH', '')
    environment.setdefault('OMP_NUM_THREADS', '1')
    environment.setdefault('MKL_NUM_THREADS', '1')
    environment.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '1')
    if args.devices:
        devices = [part.strip() for part in args.devices.split(',')]
        if len(devices) != args.gpus or len(set(devices)) != len(devices):
            parser.error('--devices must contain exactly --gpus distinct indices')
        environment['CUDA_VISIBLE_DEVICES'] = ','.join(devices)
    command = [sys.executable, '-m', 'torch.distributed.run', '--standalone',
               f'--nproc_per_node={args.gpus}', '-m', 'pycartcaas.core3d.distributed_harness',
               '--config', str(args.config.resolve()), '--output', str(args.output.resolve()),
               '--warmup', str(args.warmup)]
    if args.frame_interval is not None:command.extend(['--frame-interval',str(args.frame_interval)])
    if args.frame_size is not None:command.extend(['--frame-size',str(args.frame_size)])
    for name in ('end_time', 'steps', 'restart'):
        value = getattr(args, name)
        if value is not None:
            command.extend(['--'+name.replace('_','-'), str(value.resolve() if isinstance(value, Path) else value)])
    if args.no_render:
        command.append('--no-render')
    if args.compile_rhs:
        command.append('--compile-rhs')
    if args.benchmark:
        command.append('--benchmark')
    if args.benchmark_with_ib:
        command.append('--benchmark-with-ib')
    return subprocess.run(command, env=environment, cwd=project, check=False).returncode


if __name__ == '__main__':
    raise SystemExit(main())
