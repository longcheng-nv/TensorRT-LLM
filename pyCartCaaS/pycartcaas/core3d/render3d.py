"""Stream actual saved CFD slices into a movie and a portable HTML report.

Rendering never reconstructs missing flow history from the last checkpoint.
The simulation supplies pressure, velocity and vorticity on physical planes;
only the displayed raster resolution is reduced. Movie frames retain their
actual simulation timestamps and use fixed colour limits over the whole run.
"""
from __future__ import annotations

import html
import json
import math
from pathlib import Path

import numpy as np


def _read(path):
    return json.loads(Path(path).read_text())


def _write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def render_animation(directory, *, fps=12, dpi=90, max_frames=None):
    """Render recorded slice NPZ files one at a time; return movie metadata."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.colors import Normalize
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from PIL import Image
    from .ib import rotation_matrix
    from ..geometry3d import generate_surface, load_geometry

    directory = Path(directory).resolve()
    paths = sorted((directory / 'frames').glob('frame_*.npz'))
    if not paths:
        raise ValueError('No recorded CFD frames; run with animation_interval enabled')
    if max_frames is not None and max_frames < len(paths):
        if max_frames < 2:
            raise ValueError('max_frames must be at least two')
        paths = [paths[i] for i in np.unique(np.linspace(0, len(paths)-1, max_frames).astype(int))]
    if not math.isfinite(fps) or fps <= 0:
        raise ValueError('fps must be positive')
    case = _read(directory / 'case.json')
    geometry = case['geometry']
    mesh = load_geometry(geometry, case['surface_edge']) if isinstance(geometry, str) else generate_surface(geometry, case['surface_edge'])
    center = np.asarray(case.get('rotation_center', mesh.metadata.get('center', [0., 0., 0.])), float)
    omega = np.asarray(case.get('omega', [0., 0., 0.]), float)
    times = []
    pressure_max = vorticity_max = 0.
    for path in paths:
        with np.load(path, allow_pickle=False) as frame:
            times.append(float(frame['time']))
            pressure_max = max(pressure_max, float(np.max(np.abs(frame['pressure_xy']))), float(np.max(np.abs(frame['pressure_xz']))))
            vorticity_max = max(vorticity_max, float(np.max(frame['vorticity_xy'])))
    if not np.isfinite(times).all() or (len(times)>1 and np.any(np.diff(times)<=0)):
        raise ValueError('Movie frames need strictly increasing actual times')
    pressure_max = max(pressure_max, 1e-12)
    vorticity_max = max(vorticity_max, 1e-12)
    try:
        import imageio_ffmpeg
        matplotlib.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        if not FFMpegWriter.isAvailable():
            raise RuntimeError('Movie rendering needs ffmpeg or imageio-ffmpeg; CFD frames are preserved')
    movie = directory / 'flow_animation.mp4'
    gif = directory / 'flow_animation.gif'
    fig = plt.figure(figsize=(14, 9), constrained_layout=True)
    axes = [fig.add_subplot(2, 2, i) for i in (1, 2, 3)]
    axes.append(fig.add_subplot(2, 2, 4, projection='3d'))
    cfg = case['config']
    title = fig.suptitle('')
    # Keep GIF memory bounded independently of source grid and movie size.
    gif_frames = []
    gif_stride = max(1, math.ceil(len(paths) / 90))
    writer = FFMpegWriter(fps=fps, codec='libx264', bitrate=2200,
                          extra_args=['-pix_fmt', 'yuv420p', '-threads', '2'])
    pressure_norm = Normalize(-pressure_max, pressure_max)
    from matplotlib.cm import ScalarMappable
    fig.colorbar(ScalarMappable(norm=pressure_norm,cmap='RdBu_r'),ax=[axes[0],axes[2]],shrink=.75,label='p−p∞')
    fig.colorbar(ScalarMappable(norm=Normalize(0,vorticity_max),cmap='magma'),ax=axes[1],shrink=.75,label='|ω|')
    with writer.saving(fig, str(movie), dpi=dpi):
        for index, path in enumerate(paths):
            with np.load(path, allow_pickle=False) as saved:
                f = {key: saved[key] for key in saved.files}
            for ax in axes:
                ax.clear()
            x, y, z = f['x'], f['y'], f['z']
            time = float(f['time'])
            vertices = (mesh.vertices-center) @ rotation_matrix(omega, time).T + center
            extent_xy = (x[0], x[-1], y[0], y[-1])
            extent_xz = (x[0], x[-1], z[0], z[-1])
            axes[0].imshow(f['pressure_xy'], origin='lower', extent=extent_xy, cmap='RdBu_r',
                           vmin=-pressure_max, vmax=pressure_max, aspect='equal')
            axes[1].imshow(f['vorticity_xy'], origin='lower', extent=extent_xy, cmap='magma',
                           vmin=0, vmax=vorticity_max, aspect='equal')
            axes[2].imshow(f['pressure_xz'], origin='lower', extent=extent_xz, cmap='RdBu_r',
                           vmin=-pressure_max, vmax=pressure_max, aspect='equal')
            for ax in axes[:2]:
                ax.triplot(vertices[:, 0], vertices[:, 1], mesh.faces, color='#343b40', lw=.35, alpha=.55)
                ax.set(xlabel='x', ylabel='y')
            axes[2].set(xlabel='x', ylabel='z')
            axes[0].set_title(f'Instantaneous static pressure p−p∞, z={float(f["xy_z"]):.4g}')
            axes[1].set_title(f'Vorticity magnitude |ω|, fixed scale 0…{vorticity_max:.3g}')
            axes[2].set_title(f'Pressure and velocity, y={float(f["xz_y"]):.4g}')
            stepx, stepz = max(1, len(x)//24), max(1, len(z)//18)
            xx, zz = np.meshgrid(x[::stepx], z[::stepz])
            axes[2].quiver(xx, zz, f['velocity_xz'][0, ::stepz, ::stepx],
                           f['velocity_xz'][2, ::stepz, ::stepx], color='#283e48', alpha=.65)
            # Two real CFD pressure planes and the actual rigid body pose.
            ax = axes[3]
            span = max(float(np.ptp(mesh.vertices,axis=0).max()),1e-8)
            focus_lo = np.maximum([x[0],y[0],z[0]],center-span*np.array([.85,.85,.55]))
            focus_hi = np.minimum([x[-1],y[-1],z[-1]],center+span*np.array([.85,.85,.55]))
            def visible(axis,low,high,maximum):
                indices=np.flatnonzero((axis>=low)&(axis<=high))
                return indices[::max(1,math.ceil(len(indices)/maximum))]
            vx,vy,vz=visible(x,focus_lo[0],focus_hi[0],64),visible(y,focus_lo[1],focus_hi[1],48),visible(z,focus_lo[2],focus_hi[2],48)
            xx, yy = np.meshgrid(x[vx], y[vy])
            ax.plot_surface(xx, yy, np.full_like(xx, float(f['xy_z'])),
                            facecolors=plt.cm.RdBu_r(pressure_norm(f['pressure_xy'][np.ix_(vy,vx)])),
                            shade=False, alpha=.22, linewidth=0, antialiased=False)
            xx, zz = np.meshgrid(x[vx], z[vz])
            ax.plot_surface(xx, np.full_like(xx, float(f['xz_y'])), zz,
                            facecolors=plt.cm.RdBu_r(pressure_norm(f['pressure_xz'][np.ix_(vz,vx)])),
                            shade=False, alpha=.18, linewidth=0, antialiased=False)
            body = Poly3DCollection(vertices[mesh.faces], facecolor='#80b724', edgecolor='#284413', linewidth=.22, alpha=.92)
            ax.add_collection3d(body)
            ax.set(xlim=(focus_lo[0],focus_hi[0]),ylim=(focus_lo[1],focus_hi[1]),zlim=(focus_lo[2],focus_hi[2]),xlabel='x',ylabel='y',zlabel='z')
            ax.set_box_aspect(focus_hi-focus_lo)
            ax.view_init(elev=25, azim=-58)
            ax.set_title('3D geometry + recorded pressure planes')
            title.set_text(f'{case["case"]} | t={time:.6f}, step={int(f["iteration"])} | '
                           f'{cfg["nx"]}×{cfg["ny"]}×{cfg["nz"]} | '
                           f'fixed pressure scale ±{pressure_max:.3g}')
            writer.grab_frame()
            if index % gif_stride == 0 or index == len(paths)-1:
                fig.canvas.draw()
                rgb = np.asarray(fig.canvas.buffer_rgba())[..., :3]
                image = Image.fromarray(rgb).resize((700, 450))
                gif_frames.append(image.quantize(colors=128))
            if index == len(paths)-1:
                fig.savefig(directory / 'animation_poster.png', dpi=dpi)
            if index % 10 == 0:
                print(f'render: {directory.name} frame {index+1}/{len(paths)}, t={time:.6g}',flush=True)
    plt.close(fig)
    gif_frames[0].save(gif, save_all=True, append_images=gif_frames[1:],
                       duration=max(20, round(1000*gif_stride/fps)), loop=0)
    result = {'schema': 'pycartcaas.recorded-flow-animation.v1', 'status': 'rendered',
              'frames': len(paths), 'time_start': times[0], 'time_end': times[-1],
              'frame_times': times, 'fps': fps, 'movie': movie.name, 'gif': gif.name,
              'fixed_pressure_limits': [-pressure_max, pressure_max],
              'fixed_vorticity_limits': [0., vorticity_max],
              'meaning': 'Actual saved CFD states. Fixed colour limits. No reconstructed intermediate flow states; playback time differs from simulation time.'}
    _write(directory / 'animation.json', result)
    return result


def write_run_html(directory):
    """A self-contained-layout local report linking actual videos and data."""
    directory = Path(directory).resolve()
    case = _read(directory/'case.json')
    report = _read(directory/'report.json')
    animation = _read(directory/'animation.json') if (directory/'animation.json').exists() else None
    esc = html.escape
    cfg = case['config']
    checks = report.get('checks', {})
    rows = ''.join(f'<tr><td>{esc(str(k))}</td><td>{esc(str(v))}</td></tr>' for k,v in checks.items())
    media = ''
    if animation:
        media = '<video controls loop preload="metadata" poster="animation_poster.png"><source src="flow_animation.mp4" type="video/mp4"></video>'
        media += '<p><a href="flow_animation.gif">GIF 动画</a> · <a href="animation.json">实际帧时间和固定色标</a></p>'
    plots = ''.join(f'<figure><img src="{name}"><figcaption>{esc(label)}</figcaption></figure>'
                    for name,label in [('history.png','物体受力与直接静压历史'), ('spectrum.png','有限窗口压力频谱'), ('surface.png','自建表面网格')]
                    if (directory/name).exists())
    data = ''.join(f'<li><a href="{name}">{esc(name)}</a></li>' for name in
                   ('case.json','report.json','decomposition.json','resource_plan.json','provenance.json',
                    'history.csv','probes.npz','spectrum.json','checkpoint/manifest.json','surface.obj','mesh_quality.json')
                   if (directory/name).exists())
    page = '''<!doctype html><html lang="zh"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>三维多 GPU 流场计算报告</title><style>
body{font:16px system-ui;max-width:1280px;margin:32px auto;padding:0 24px;color:#25313a;background:#f4f7fa}h1{font-size:30px}a{color:#165fa7}video,img{width:100%;height:auto;background:white}figure{margin:18px 0;padding:12px;background:white}.note{padding:16px;border-left:5px solid #76b900;background:#edf5e7}table{border-collapse:collapse;background:white;width:100%}td,th{border-bottom:1px solid #d5dce3;padding:9px;text-align:left}pre{white-space:pre-wrap;overflow-wrap:anywhere;padding:16px;background:white}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}</style>
<h1>三维加密网格、多 GPU 区域分解与流场动画</h1>'''
    page += f'<p>{esc(case["case"])} · {cfg["nx"]}×{cfg["ny"]}×{cfg["nz"]} 个体网格 · Re={cfg["reynolds"] if cfg["ns_flag"] else "Euler"} · t={report.get("time")} · 状态 {esc(report.get("status","unknown"))}</p>'
    page += '<p class="note">一进程一卡的区域分解；各 GPU 只存所负责子域与 halo。动画来自实际计算时保存的切片，色标在整段动画中固定。瞬时静压包含水动力与声学成分；短程加密验证不等同于网格收敛、统计平稳或工程远场 SPL 验证。</p>'
    page += '<h2>流场动画与三维渲染</h2>'+media
    page += '<h2>配置、区域分解与实测性能</h2><pre>'+esc(json.dumps({k:report.get(k) for k in ('world_size','steps','time','elapsed_seconds','timing','memory','initialization','validation_level')},indent=2,ensure_ascii=False))+'</pre>'
    page += '<h2>数值检查</h2><table><tr><th>检查</th><th>结果</th></tr>'+rows+'</table>'
    page += '<h2>载荷、频谱与表面网格</h2><div class="grid">'+plots+'</div>'
    page += '<h2>可追溯数据与检查点</h2><ul>'+data+'</ul>'
    page += '<details><summary>完整输入配置</summary><pre>'+esc(json.dumps(case,indent=2,ensure_ascii=False))+'</pre></details></html>'
    (directory/'index.html').write_text(page)
    return directory/'index.html'


__all__ = ['render_animation', 'write_run_html']
