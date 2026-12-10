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
    from .bodies import build_case_mesh, vertex_poser
    mesh = build_case_mesh(case)
    poser = vertex_poser(directory, case, mesh)   # several rigid bodies: each with its own motion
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
            vertices = poser(time) if poser is not None else (mesh.vertices-center) @ rotation_matrix(omega, time).T + center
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


def _cror_pressure_media(directory, *, media_url=None, source_link=None):
    """Render the optional CROR pressure players, using local or embedded assets."""
    directory = Path(directory)
    manifest = directory / "pressure_detail/render_manifest.json"
    if not manifest.is_file():
        return ""
    meta = _read(manifest)
    if media_url is None:
        media_url = lambda path: path
    if source_link is None:
        def source_link(title, path):
            return f'<a href="{html.escape(path, quote=True)}">{html.escape(title)}</a>'

    specs = (
        ("pressure_sections", "全程静压扰动 p − p∞",
         f'以自由来流静压 p∞ = {meta["pressure_inf"]:.7f} 为基准。可从启动时刻跟踪压力变化到达侧向与上游探针的过程。'),
        ("pressure_fluctuations", "后半程压力脉动 p − p̄",
         "对每个流体格点减去这段时间的局部静压均值。侧向和上游探针也分别扣除各自的同窗均值，便于观察较弱的压力变化。"),
    )
    players = []
    for key, title, meaning in specs:
        p = meta["products"][key]
        t0, t1 = p["time_window"]
        base = "pressure_detail/" + key
        tag = "cror-" + key.replace("_", "-")
        poster, mp4, webm = (html.escape(media_url(base + ext), quote=True) for ext in (".png", ".mp4", ".webm"))
        downloads = " · ".join(source_link(name, base + ext) for name, ext in
                               (("原始尺寸 MP4", ".mp4"), ("动图 GIF", ".gif"), ("末帧高清 PNG", ".png")))
        players.append(
            f'<div class="cror-player" id="{tag}"><h4 id="{tag}-title">{title}</h4>'
            f'<video controls playsinline muted loop preload="metadata" width="1920" height="1080" '
            f'poster="{poster}" aria-labelledby="{tag}-title" aria-describedby="{tag}-caption">'
            f'<source type="video/mp4" src="{mp4}"><source type="video/webm" src="{webm}"></video>'
            f'<p id="{tag}-caption">t = {t0:.3f}–{t1:g}，共 {p["frames"]} 帧。{meaning}'
            f'转子近场色标为 ±{p["near_limit"]:g}，右侧物理域切面为 ±{p["map_limit"]:g}。</p>'
            f'<div class="cror-links">{downloads}</div></div>'
        )
    s = meta["stations"]
    grid = " × ".join(map(str, meta["grid_xyz"]))
    links = " · ".join(source_link(name, path) for name, path in
                       (("逐帧时间、压力基准和源文件校验值", "pressure_detail/render_manifest.json"),
                        ("10 个探针的原始压力时序", "probes.npz"), ("叶排运动参数", "bodies.json")))
    return (
        '<section class="cror-detail" id="cror-pressure" aria-labelledby="cror-pressure-title">'
        '<h3 id="cror-pressure-title">11 + 9 对转转子 · 三维压力切面与声场观察</h3>'
        '<p class="cror-lead">左图将三个实算压力截面放回转子的三维坐标中，浅蓝为前排 11 叶，浅橙为后排 9 叶。'
        '右图展开完整物理域的 XY、XZ、YZ 截面，并同步显示侧向与上游探针。红色表示正压差，蓝色表示负压差。'
        '瞬时静压含声学和水动力成分，这组数据尚未独立验证远场声压级。</p>'
        '<div class="cror-grid">' + "".join(players) + '</div>'
        '<details class="cror-method"><summary>压力基准、切面位置与采样方法</summary>'
        f'<p>原网格为 {grid}。XY 取 z = {s["xy"]}，XZ 取 y = {s["xz"]}，YZ 取 x = {s["yz"]}。'
        '左图裁去部分平面以露出两排叶片，右侧三图均按拉伸网格的真实物理坐标显示，范围截至 PML 内缘。'
        f'每秒播放 {meta["fps"]} 个保存时刻，图像之间未插帧。色标在各自整段动画内固定，超限值以端点色显示。</p>'
        '<p>第二段用实际快照时刻作梯形积分，求得每个格点的时间均值。探针均值由更密的压力时序计算。'
        '三个截面之间的压力未作空间重建。叶片中弧面几何改编自 Suffa 等（2025），Zenodo 15189973，CC BY 4.0。</p>'
        f'</details><div class="cror-links">{links}</div></section>'
    )


def _cror_vortex_media(directory):
    """Optional high-resolution products created by render_cror_vorticity.py."""
    folder = directory / "vortex_detail"
    manifest = folder / "render_manifest.json"
    if not manifest.is_file():
        return ""
    meta = _read(manifest)
    frames = meta["frames"]
    stations = frames[-1]["sections"]
    products = [
        ("vorticity_sections", "三维涡量切面",
         f"三张相交的切面显示 |ω|。右侧为前排 z = {stations['front_z']:.4f}、"
         f"后排 z = {stations['rear_z']:.4f}、盘后 z = {stations['wake_z']:.4f} "
         f"及轴向 y = {stations['y']:.4f} 切面，固定色标 0–{meta['vorticity_limits'][1]:g}。"),
        ("vortex_isosurfaces", "Q 准则与涡量等值面",
         f"左图 Q = {meta['q_level']:g}，右图 |ω| = {meta['vorticity_isolevel']:g}。"
         f"两侧采用相同视角和比例，颜色为速度模 |u|，固定色标 0–{meta['speed_limits'][1]:g}。"),
    ]
    sections = []
    for name, title, caption in products:
        url = f"vortex_detail/{name}"
        sections.append(
            f'<div><h3>{title}</h3><video controls playsinline muted loop preload="metadata" '
            f'width="1920" height="1080" poster="{url}.png" aria-label="{title}">'
            f'<source src="{url}.mp4" type="video/mp4"><source src="{url}.webm" type="video/webm">'
            f'</video><p>{caption} <a href="{url}.mp4">原始尺寸 MP4</a> · '
            f'<a href="{url}.gif">动图 GIF</a> · <a href="{url}.png">末帧高清 PNG</a></p></div>'
        )
    shape = " × ".join(str(n) for n in frames[-1]["shape_xyz"])
    stride = ", ".join(str(n) for n in frames[-1]["stride_xyz"])
    return (
        '<section id="cror-vorticity"><h2>11 + 9 对转转子 · 涡量切面与涡面</h2>'
        f'<p>{len(frames)} 个 CFD 快照，无量纲时间 t = {frames[0]["time"]:g}–{frames[-1]["time"]:g}，'
        f'每秒播放 {meta["fps"]} 帧。浅蓝为前排 11 叶，浅橙为后排 9 叶，各自按归档角速度转动。</p>'
        + "".join(sections) +
        f'<p>原网格上的 DRP7 速度梯度按 ({stride}) 采样，保存的体网格为 {shape}。'
        '在所有保存样点上提取等值面，空间提取步长为一格。颜色达到上限后饱和。'
        '两排中弧面网格改编自 Suffa 等（2025）的 '
        '<a href="https://doi.org/10.5281/zenodo.15189973">Zenodo 数据集</a>（CC BY 4.0）。</p>'
        '<p><a href="vortex_detail/render_manifest.json">各帧时间、体数据范围、阈值与三角形面数</a>'
        ' · <a href="bodies.json">叶排运动参数</a></p></section>'
    )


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
    page += _cror_pressure_media(directory) + _cror_vortex_media(directory)
    page += '<h2>配置、区域分解与实测性能</h2><pre>'+esc(json.dumps({k:report.get(k) for k in ('world_size','steps','time','elapsed_seconds','timing','memory','initialization','validation_level')},indent=2,ensure_ascii=False))+'</pre>'
    page += '<h2>数值检查</h2><table><tr><th>检查</th><th>结果</th></tr>'+rows+'</table>'
    page += '<h2>载荷、频谱与表面网格</h2><div class="grid">'+plots+'</div>'
    page += '<h2>可追溯数据与检查点</h2><ul>'+data+'</ul>'
    page += '<details><summary>完整输入配置</summary><pre>'+esc(json.dumps(case,indent=2,ensure_ascii=False))+'</pre></details></html>'
    (directory/'index.html').write_text(page)
    return directory/'index.html'


__all__ = ['render_animation', 'write_run_html']
