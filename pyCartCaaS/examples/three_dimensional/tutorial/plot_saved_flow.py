"""Plot six actual central slices from a small serial-harness flow.npz on CPU."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def render(run, output):
    run, output = Path(run).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError('Choose a new derived output directory')
    case = json.loads((run/'case.json').read_text())
    gamma = float(case['config']['gamma'])
    with np.load(run/'flow.npz', allow_pickle=False) as data:
        q = data['q']
        x, y, z = (data[axis] for axis in ('x', 'y', 'z'))
        time = float(data['time'])
    rho = q[0]
    velocity = q[1:4]/rho[None]
    pressure = (gamma-1)*(q[4]-.5*rho*np.sum(velocity**2, axis=0))
    pprime = pressure-1/gamma
    speed = np.sqrt(np.sum(velocity**2, axis=0))
    if not all(np.isfinite(a).all() for a in (rho, pressure, velocity)):
        raise FloatingPointError('Saved flow contains nonfinite values')
    if rho.min() <= 0 or pressure.min() <= 0:
        raise FloatingPointError('Saved flow is not thermodynamically positive')
    ix, iy, iz = (int(np.argmin(np.abs(a))) for a in (x, y, z))
    planes = [('XY', x, y, lambda a: a[iz], f'z={z[iz]:.6g}'),
              ('XZ', x, z, lambda a: a[:, iy], f'y={y[iy]:.6g}'),
              ('YZ', y, z, lambda a: a[:, :, ix], f'x={x[ix]:.6g}')]
    output.mkdir(parents=True)
    fig, axes = plt.subplots(2, 3, figsize=(12, 8), constrained_layout=True)
    bound = max(float(np.abs(pprime).max()), np.finfo(float).eps)
    max_speed = max(float(speed.max()), np.finfo(float).eps)
    for column, (name, horizontal, vertical, cut, coordinate) in enumerate(planes):
        for row, (field, cmap, limits, label) in enumerate([
                (pprime, 'RdBu_r', (-bound, bound), 'p - p_inf'),
                (speed, 'viridis', (0., max_speed), '|u|')]):
            ax = axes[row, column]
            image = ax.pcolormesh(horizontal, vertical, cut(field), shading='nearest',
                                  cmap=cmap, vmin=limits[0], vmax=limits[1])
            ax.set(xlabel=name[0].lower(), ylabel=name[1].lower(),
                   title=f'{name}: {coordinate} | {label}', aspect='equal')
            fig.colorbar(image, ax=ax, shrink=.8)
    fig.suptitle(f'{case["case"]} | actual saved t={time:.8g}\n'
                 'Non-dimensional static-pressure perturbation and speed; all saved cells shown')
    figure = output/'pressure_speed_slices.png'
    fig.savefig(figure, dpi=140)
    plt.close(fig)
    result = dict(status='rendered', source_flow=str(run/'flow.npz'), actual_time=time,
                  q_shape=list(q.shape), actual_planes=dict(xy_z=float(z[iz]),
                  xz_y=float(y[iy]), yz_x=float(x[ix])), figure=str(figure),
                  pressure='p-p_inf, p_inf=1/gamma; not separated pure acoustic pressure',
                  speed='sqrt(u*u+v*v+w*w)',
                  limits=dict(pprime=[-bound, bound], speed=[0., max_speed]),
                  note='All cells are displayed, including PML and any immersed-solid interior. '
                       'This is a final serial snapshot, not an animation or a native Q derivative.')
    (output/'plot_metadata.json').write_text(json.dumps(result, indent=2)+'\n')
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(render(args.run, args.output), indent=2))
