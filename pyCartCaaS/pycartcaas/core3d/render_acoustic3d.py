"""CPU visualization of actual multi-plane pressure-fluctuation candidates.

Neither temporal demeaning nor an exterior display subset separates sound
from hydrodynamics. Legacy files provide exactly three planes, never nine.
"""
from __future__ import annotations
import hashlib
import json
import math
import os
from pathlib import Path
import numpy as np
from .acoustic_visualization import time_window_weights,sampling_summary,core_exterior_mask,reconstruct_axis_divergence


def _sha(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda:stream.read(1024*1024),b''):value.update(part)
    return value.hexdigest()


def read_planes(path):
    """Read source p/u only; legacy Q/speed volumes are never decompressed."""
    with np.load(path,allow_pickle=False) as frame:
        if 'planes_json' in frame:
            records=json.loads(str(frame['planes_json']));planes=[]
            for record in records:
                key=record['id']
                planes.append({**record,'horizontal':frame[key+'_horizontal'].copy(),'vertical':frame[key+'_vertical'].copy(),
                    'pressure':frame[key+'_pressure'].copy(),'velocity':frame[key+'_velocity'].copy(),
                    'solid_mask':frame[key+'_solid_mask'].copy(),'density':frame[key+'_density'].copy(),
                    'divergence':frame[key+'_divergence'].copy()})
            source_kind='native_multiplane_capture'
        else:
            planes=[]
            for orientation,h,v,n,position in [('xy','x','y','z','xy_z'),('xz','x','z','y','xz_y'),('yz','y','z','x','yz_x')]:
                shape=frame['pressure_'+orientation].shape
                planes.append({'id':orientation,'orientation':orientation,'horizontal_axis':h,'vertical_axis':v,'normal_axis':n,
                    'actual_coordinate':float(frame[position]),'horizontal':frame[h].copy(),'vertical':frame[v].copy(),
                    'pressure':frame['pressure_'+orientation].copy(),'velocity':frame['velocity_'+orientation].copy(),
                    'solid_mask':frame['solid_mask_'+orientation].copy() if 'solid_mask_'+orientation in frame else np.zeros(shape,bool)})
            source_kind='legacy_three_actual_center_planes'
        result={'time':float(frame['time']),'iteration':int(frame['iteration']),'planes':planes,'source_kind':source_kind}
    for row in planes:
        shape=(len(row['vertical']),len(row['horizontal']))
        if row['pressure'].shape!=shape or row['velocity'].shape!=(3,*shape) or not np.isfinite(row['pressure']).all() or not np.isfinite(row['velocity']).all():
            raise ValueError('Invalid recorded pressure/velocity plane: '+str(path))
        if not np.isfinite(row['actual_coordinate']) or any(np.asarray(row[k]).ndim!=1 or not np.isfinite(row[k]).all() or np.any(np.diff(row[k])<=0) for k in ('horizontal','vertical')):
            raise ValueError('Invalid recorded plane coordinates: '+str(path))
    return result


def _consistent(first,other):
    if first['source_kind']!=other['source_kind'] or len(first['planes'])!=len(other['planes']):raise ValueError('Changing capture format within a record')
    for a,b in zip(first['planes'],other['planes']):
        if any(a.get(k)!=b.get(k) for k in ('id','orientation','actual_coordinate','normal_axis')) or any(
            not np.array_equal(a[k],b[k]) for k in ('horizontal','vertical','solid_mask')):
            raise ValueError('Recorded plane coordinates or masks changed over time')


def inspect_sources(run):
    run=Path(run).resolve();source=run/'acoustic_frames'
    if not source.is_dir():source=run/'frames'
    paths=sorted(source.glob('frame_*.npz'))
    if len(paths)<2:raise ValueError('At least two actual plane frames are required')
    times=[];iterations=[]
    for path in paths:
        with np.load(path,allow_pickle=False) as frame:times.append(float(frame['time']));iterations.append(int(frame['iteration']))
    if not np.isfinite(times).all() or np.any(np.diff(times)<=0) or np.any(np.diff(iterations)<=0):
        raise ValueError('Source frame clocks must already be strictly increasing; files are not reordered')
    return paths,np.asarray(times),iterations


def _axis_space_time(run,paths,times,weights,selected,cfg,out,plt,exterior_radius):
    pressure={a:[] for a in 'xyz'};divergence={a:[] for a in 'xyz'};coordinates={};fixed=None
    for path in paths:
        with np.load(path,allow_pickle=False) as frame:
            if 'planes_json' in frame:return {'status':'not_applicable','reason':'Native multi-plane capture stores full divergence planes directly; no derivatives are recomputed on display-strided planes.'}
            lines=reconstruct_axis_divergence(frame,cfg)
        for a in 'xyz':
            pressure[a].append(lines[a]['pressure_perturbation']);divergence[a].append(lines[a]['divergence']);coordinates[a]=lines[a]['coordinate']
        fixed=lines['x']['fixed_xyz']
    arrays={'actual_times':times,'selected_frame_indices':np.asarray(selected),'intersection_xyz':fixed,'mean_weights':weights}
    fig,axes=plt.subplots(2,3,figsize=(16,9),constrained_layout=True)
    stats={};guide_records={}
    mean_flow=np.asarray(cfg.get('freestream_velocity') or [cfg.get('mach',0.),0.,0.],dtype=float)
    c0=1. # rho_inf=1, p_inf=1/gamma in this nondimensional CFD model.
    for col,a in enumerate('xyz'):
        p=np.asarray(pressure[a]);d=np.asarray(divergence[a]);valid=np.isfinite(d).all(axis=0)
        meanp=np.tensordot(weights,p,axes=(0,0));meand=np.zeros(d.shape[1]);meand[valid]=np.tensordot(weights,d[:,valid],axes=(0,0))
        pf=p-meanp;df=d-meand
        arrays[a+'_coordinate']=coordinates[a];arrays[a+'_pressure_fluctuation']=pf;arrays[a+'_native_divergence']=d
        arrays[a+'_divergence_fluctuation']=df;arrays[a+'_native_valid']=valid
        xyz=[np.full(len(valid),fixed[j]) for j in range(3)];xyz[col]=coordinates[a]
        # The general 3-D core bounds below use the true fixed coordinates.
        origin=cfg.get('origin') or [-cfg['length_'+v]/2 for v in 'xyz']
        if cfg.get('boundary_condition','sponge')=='nonlinear_pml':
            width=cfg.get('pml_cells')
            if width is None:width=cfg.get('sponge_cells',0)
        else:width=cfg.get('sponge_cells',0) if cfg.get('boundary_condition','sponge')=='sponge' else 0
        core=np.ones(len(valid),bool)
        for j,v in enumerate('xyz'):
            h=cfg['length_'+v]/cfg['n'+v];band=0 if v in cfg.get('periodic_axes',[]) else int(width or 0)
            core&=(xyz[j]>=origin[j]+band*h)&(xyz[j]<=origin[j]+cfg['length_'+v]-band*h)
        exterior=core&valid&(sum(value**2 for value in xyz)>=exterior_radius**2)
        stats[a]={'coordinate_count':len(valid),'retained_core_exterior_line_points':int(exterior.sum()),
            'fixed_actual_xyz':fixed.tolist(),'pressure_mean_removed_linf':float(np.max(np.abs(np.tensordot(weights,pf,axes=(0,0)))))}
        retained=np.flatnonzero(exterior);runs=np.split(retained,np.flatnonzero(np.diff(retained)>1)+1)
        segments=[]
        for sign_index,(sign,speed) in enumerate((('+',mean_flow[col]+c0),('-',mean_flow[col]-c0))):
            if abs(speed)<1e-14:continue
            for run_indices in runs:
                if len(run_indices)<4:continue
                left,right=coordinates[a][run_indices[[0,-1]]];length=right-left
                x0=left+.2*length if speed>0 else right-.2*length
                x1=left+.7*length if speed>0 else right-.7*length
                t0=float(times[selected[0]])+(.16+.12*sign_index)*(times[selected[-1]]-times[selected[0]])
                t1=t0+(x1-x0)/speed
                if t1>times[selected[-1]]:continue
                segments.append({'family':sign,'speed':float(speed),'coordinate_start':float(x0),'coordinate_end':float(x1),
                    'time_start':float(t0),'time_end':float(t1)})
        guide_records[a]=segments
        for row,(values,label) in enumerate([(pf,'Mean-removed static pressure'),(df,'Mean-removed native 3-D div(u)')]):
            shown=np.ma.array(values[selected],mask=np.broadcast_to(~exterior,(len(selected),len(valid))))
            absolute=np.abs(shown.compressed());bound=float(np.percentile(absolute,99.5)) if len(absolute) else 1e-12
            bound=max(bound,1e-12)
            ax=axes[row,col];artist=ax.pcolormesh(coordinates[a],times[selected],shown,shading='nearest',cmap='RdBu_r',vmin=-bound,vmax=bound)
            ax.set(xlabel=a,ylabel='Actual saved time',title=label+' | '+a+f' line; exterior r>{exterior_radius:g}')
            labelled=set()
            for segment in segments:
                family=segment['family'];label=(f"reference U{family}c={segment['speed']:+.3g}" if family not in labelled else None)
                ax.plot([segment['coordinate_start'],segment['coordinate_end']],[segment['time_start'],segment['time_end']],
                    '--' if family=='+' else ':',color='#202020',linewidth=1.5,label=label)
                labelled.add(family)
            if segments:ax.legend(fontsize=7,loc='upper right')
            fig.colorbar(artist,ax=ax,shrink=.8)
    fig.suptitle('Three actual intersecting lines only; original DRP7 on complete native planes\nPressure/divergence evidence does not isolate pure sound')
    target=out/'axis_pressure_divergence_xt.png';fig.savefig(target,dpi=140);plt.close(fig)
    np.savez_compressed(out/'axis_pressure_divergence.npz',**arrays)
    return {'status':'computed','figure':target.name,'data':'axis_pressure_divergence.npz','lines':stats,
        'derivative':'Full 3-D divergence from original DRP7 on three intersecting native, stride-one p/u planes',
        'phase_velocity_guides':{'kind':'uniform_reference_not_measured','reference_density':1.,'reference_sound_speed':c0,
            'reference_velocity_xyz':mean_flow.tolist(),'speed_xyz_plus':(mean_flow+c0).tolist(),'speed_xyz_minus':(mean_flow-c0).tolist(),
            'segments':guide_records,'meaning':'Short reference slopes dx/dt=U_inf_axis +/- c_inf inside retained core/exterior intervals; not a measured phase speed or an outgoing-wave acceptance.'},
        'scope':'Exactly three physical lines. No off-line 2-D divergence or acoustic-mode field is inferred.'}


def render_acoustic_candidates(run,output,*,window=(25.,50.),exterior_radius=1.35,fps=12.,dpi=90,gif_max_frames=160):
    """Write core/exterior p-mean animations and scalar/axis diagnostics."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.animation import FFMpegWriter
    from matplotlib.colors import Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.collections import LineCollection
    from PIL import Image
    from .render_long3d import _body,rigid_pose,plane_intersections
    import imageio_ffmpeg
    matplotlib.rcParams['animation.ffmpeg_path']=imageio_ffmpeg.get_ffmpeg_exe()
    run,output=Path(run).resolve(),Path(output).resolve()
    if output==run or output.is_relative_to(run) or run.is_relative_to(output):raise ValueError('Output must be separate from original data')
    if not math.isfinite(fps) or fps<=0 or dpi<=0 or gif_max_frames<2:raise ValueError('Invalid display settings')
    output.mkdir(parents=True,exist_ok=True)
    if (output/'acoustic_candidates.json').exists():raise FileExistsError('Refusing to overwrite an existing acoustic analysis')
    case=json.loads((run/'case.json').read_text());cfg=case['config']
    paths,times,iterations=inspect_sources(run);start,end=map(float,window);weights=time_window_weights(times,start,end)
    selected=np.flatnonzero((times>=start)&(times<=end)).tolist()
    if len(selected)<2:raise ValueError('Averaging window contains too few actual animation frames')
    first=read_planes(paths[0]);planes=first['planes'];means=[np.zeros_like(row['pressure']) for row in planes]
    mean_velocity=[np.zeros_like(row['velocity']) for row in planes]
    has_native_divergence=all('divergence' in row for row in planes)
    mean_divergence=[np.zeros_like(row['pressure']) for row in planes] if has_native_divergence else None
    source_hashes={str(path):_sha(path) for path in paths}
    for i in np.flatnonzero(weights):
        current=read_planes(paths[i]);_consistent(first,current)
        for k,row in enumerate(current['planes']):
            means[k]+=weights[i]*row['pressure'];mean_velocity[k]+=weights[i]*row['velocity']
            if has_native_divergence:mean_divergence[k]+=weights[i]*row['divergence']
    masks=[];outer=[]
    for row in planes:
        args=(row['horizontal'],row['vertical'],row['actual_coordinate'],row['orientation'],cfg)
        masks.append(core_exterior_mask(*args,radius=0.)&~row['solid_mask'])
        outer.append(core_exterior_mask(*args,radius=exterior_radius)&~row['solid_mask'])
    samples=[[],[],[]] if has_native_divergence else [[],[]]
    rms=[np.zeros_like(row['pressure']) for row in planes];residual=[np.zeros_like(row['pressure']) for row in planes]
    rms_divergence=[np.zeros_like(row['pressure']) for row in planes] if has_native_divergence else None
    for i in np.flatnonzero(weights):
        current=read_planes(paths[i]);_consistent(first,current)
        for k,row in enumerate(current['planes']):
            fluct=row['pressure']-means[k];rms[k]+=weights[i]*fluct**2;residual[k]+=weights[i]*fluct
            if has_native_divergence:rms_divergence[k]+=weights[i]*(row['divergence']-mean_divergence[k])**2
    for i in selected:
        current=read_planes(paths[i]);_consistent(first,current)
        for k,row in enumerate(current['planes']):
            fluct=row['pressure']-means[k]
            for mode,mask in enumerate((masks[k],outer[k])):
                values=np.abs(fluct[mask]);stride=max(1,math.ceil(len(values)/1024));samples[mode].extend(values[::stride].tolist())
            if has_native_divergence:
                values=np.abs((row['divergence']-mean_divergence[k])[outer[k]]);stride=max(1,math.ceil(len(values)/1024));samples[2].extend(values[::stride].tolist())
    bounds=[max(float(np.percentile(values,99.5)),1e-12) if values else 1e-12 for values in samples]
    derived={'actual_times':times,'mean_window':np.array([start,end]),'mean_weights':weights,'selected_frame_indices':np.asarray(selected)}
    plane_stats=[]
    for k,row in enumerate(planes):
        key=row['id'];derived[key+'_mean_static_pressure_perturbation']=means[k];derived[key+'_mean_velocity']=mean_velocity[k]
        derived[key+'_RMS_static_pressure_fluctuation']=np.sqrt(rms[k]);derived[key+'_core_mask']=masks[k];derived[key+'_exterior_mask']=outer[k]
        derived[key+'_horizontal']=row['horizontal'];derived[key+'_vertical']=row['vertical']
        if has_native_divergence:
            derived[key+'_mean_native_divergence']=mean_divergence[k]
            derived[key+'_RMS_native_divergence_fluctuation']=np.sqrt(rms_divergence[k])
        plane_stats.append({'id':key,'orientation':row['orientation'],'actual_coordinate':row['actual_coordinate'],
            'core_pixels':int(masks[k].sum()),'exterior_pixels':int(outer[k].sum()),
            'time_mean_removed_residual_linf':float(np.abs(residual[k]).max()),
            'core_RMS_maximum':float(np.sqrt(rms[k][masks[k]]).max()) if masks[k].any() else None,
            'exterior_RMS_maximum':float(np.sqrt(rms[k][outer[k]]).max()) if outer[k].any() else None})
    np.savez_compressed(output/'pressure_fluctuation_statistics.npz',**derived)
    mesh,body_info=_body(run,case);omega=np.asarray(case.get('omega',[0,0,0]),float);center=np.asarray(case.get('rotation_center',[0,0,0]),float)
    from .bodies import vertex_poser,dominant_blade_rate,read_bodies_json
    poser=vertex_poser(run,case,mesh)   # several rigid bodies: each with its own motion
    if poser is not None:blade_count,omega_norm=dominant_blade_rate(read_bodies_json(run) or mesh.metadata.get('bodies'))
    else:blade_count,omega_norm=case['geometry'].get('blades',3),np.linalg.norm(omega)
    products={};gif_indices=np.unique(np.linspace(0,len(selected)-1,min(len(selected),gif_max_frames)).astype(int)).tolist()
    ncols=3;nrows=math.ceil(len(planes)/ncols)
    modes=[('core',masks,bounds[0],'pressure',means),('exterior',outer,bounds[1],'pressure',means)]
    if has_native_divergence:modes.append(('dilatation_exterior',outer,bounds[2],'divergence',mean_divergence))
    for mode,maskset,bound,field,field_means in modes:
        dimensions=(2*math.ceil(15*dpi/2)/dpi,2*math.ceil(4.5*nrows*dpi/2)/dpi)
        fig,axes=plt.subplots(nrows,ncols,figsize=dimensions,squeeze=False,constrained_layout=True)
        active=list(axes.flat[:len(planes)])
        for ax in axes.flat[len(planes):]:ax.set_visible(False)
        cmap=plt.get_cmap('RdBu_r').copy();cmap.set_bad('#d4d6d6');norm=Normalize(-bound,bound)
        scalar_label='p − local time mean (unseparated static pressure)' if field=='pressure' else 'div(u) − local time mean (native 3-D DRP7)'
        fig.colorbar(ScalarMappable(norm=norm,cmap=cmap),ax=active,shrink=.8,label=scalar_label)
        title=fig.suptitle('');basename='pressure_fluctuation_'+mode if field=='pressure' else 'native_dilatation_exterior'
        movie,gif,poster=[output/(basename+ext) for ext in ('.mp4','.gif','_poster.png')]
        writer=FFMpegWriter(fps=fps,codec='libx264',bitrate=2600,extra_args=['-pix_fmt','yuv420p','-threads','2'])
        previews=[];clipped=0;total=0
        with writer.saving(fig,str(movie),dpi=dpi):
            for display_index,source_index in enumerate(selected):
                current=read_planes(paths[source_index]);vertices=poser(current['time']) if poser is not None else rigid_pose(mesh.vertices,omega,current['time'],center)
                for k,(ax,row) in enumerate(zip(active,current['planes'])):
                    ax.clear();fluct=row[field]-field_means[k];mask=maskset[k]
                    clipped+=int((np.abs(fluct[mask])>bound).sum());total+=int(mask.sum())
                    ax.pcolormesh(row['horizontal'],row['vertical'],np.ma.array(fluct,mask=~mask),shading='nearest',cmap=cmap,norm=norm,rasterized=True)
                    ha,va,na=['xyz'.index(row[key]) for key in ('horizontal_axis','vertical_axis','normal_axis')]
                    segments=plane_intersections(vertices,mesh.faces,ha,va,na,row['actual_coordinate'])
                    if len(segments):ax.add_collection(LineCollection(segments,colors='#1e3926',linewidths=.6))
                    ax.set(xlabel=row['horizontal_axis'],ylabel=row['vertical_axis'],aspect='equal',
                        title=f"{row['orientation'].upper()} | {row['normal_axis']}={row['actual_coordinate']:.5g}")
                field_title='Mean-removed static-pressure fluctuation' if field=='pressure' else 'Mean-removed native 3-D divergence'
                title.set_text(f"{case['case']} | B={blade_count} | actual t={current['time']:.6f}, step={current['iteration']}\n{field_title}; not separated pure sound | {'core' if mode=='core' else f'exterior core r>{exterior_radius:g}, not a far field'}")
                writer.grab_frame()
                if display_index in gif_indices:
                    fig.canvas.draw();rgb=np.asarray(fig.canvas.buffer_rgba())[...,:3]
                    image=Image.fromarray(rgb).resize((1100,round(1100*fig.get_figheight()/fig.get_figwidth())))
                    previews.append(image.quantize(colors=128))
                if display_index==len(selected)-1:fig.savefig(poster,dpi=dpi)
                if display_index%20==0:print(f'acoustic_candidates: {run.name} {mode} {display_index+1}/{len(selected)}',flush=True)
        plt.close(fig)
        durations=[max(20,round(1000*(gif_indices[i+1]-gif_indices[i])/fps)) for i in range(len(gif_indices)-1)]+[max(20,round(1000/fps))]
        previews[0].save(gif,save_all=True,append_images=previews[1:],duration=durations,loop=0)
        products[mode]={'movie':movie.name,'gif':gif.name,'poster':poster.name,'frames':len(selected),
            'field':field,'field_definition':scalar_label,
            'frame_times':times[selected].tolist(),'frame_iterations':[iterations[i] for i in selected],
            'gif_frame_times':[float(times[selected[i]]) for i in gif_indices],
            'fixed_limits':[-bound,bound],'display_clipped_fraction':clipped/total if total else 0.,
            'sha256':{p.name:_sha(p) for p in (movie,gif,poster)}}
    fig,axes=plt.subplots(nrows,ncols,figsize=(15,4.5*nrows),squeeze=False,constrained_layout=True)
    for k,(ax,row) in enumerate(zip(axes.flat,planes)):
        image=ax.pcolormesh(row['horizontal'],row['vertical'],np.ma.array(np.sqrt(rms[k]),mask=~outer[k]),shading='nearest',cmap='magma')
        ax.set(xlabel=row['horizontal_axis'],ylabel=row['vertical_axis'],aspect='equal',title=f"{row['id']} | RMS, core r>{exterior_radius:g}")
        fig.colorbar(image,ax=ax,shrink=.8)
    for ax in list(axes.flat)[len(planes):]:ax.set_visible(False)
    fig.suptitle(f'Unseparated static-pressure fluctuation RMS | actual time window [{start:g},{end:g}]')
    fig.savefig(output/'pressure_fluctuation_RMS.png',dpi=140);plt.close(fig)
    axis_diagnostics=_axis_space_time(run,paths,times,weights,selected,cfg,output,plt,exterior_radius)
    description={'schema':'pycartcaas.acoustic-candidate-visualization.v1','status':'rendered',
        'blade_count':blade_count,
        'source_directory':str(run),'source_kind':first['source_kind'],'source_frames_sha256':source_hashes,
        'source_case_sha256':_sha(run/'case.json'),'source_times':times.tolist(),'selected_actual_frame_times':times[selected].tolist(),
        'mean_definition':'Local temporal mean with piecewise-linear endpoint integration and normalized trapezoidal weights; no interpolated animation frames.',
        'pressure_definition':'p_tilde(x,t) = recorded (p-p_inf)(x,t) - time_mean(recorded p-p_inf)(x); contains unsteady hydrodynamic and acoustic pressure.',
        'acoustic_separation_performed':False,'pure_acoustic_pressure_available':False,
        'native_dilatation_plane_visualization_available':has_native_divergence,
        'exterior_definition':{'radius':exterior_radius,'physical_core_only':True,'meaning':'Display subset outside a sphere; not an acoustic or far-field filter.'},
        'sampling':sampling_summary(times,blade_count,omega_norm,start,end),
        'planes':plane_stats,'products':products,'axis_pressure_divergence':axis_diagnostics,
        'body_visualization':body_info,'pose_definition':'Original geometry transformed at absolute Omega*t',
        'color_limits':'99.5 percentile of deterministic spatial samples, at most 1024 per plane per actual frame. Fixed across clip; clipping fraction recorded; raw fields unchanged.',
        'playback':'Uniform display frame cadence; actual CFD times shown. No temporal interpolation of movie frames.',
        'CFD_steps_advanced':0,'source_data_modified':False,'GPU_jobs_launched':False,
        'producer_sha256':_sha(__file__),'math_source_sha256':_sha(Path(__file__).with_name('acoustic_visualization.py')),
        'references':[{'title':'Ewert & Schroeder (2003), acoustic perturbation equations via source filtering','url':'https://doi.org/10.1016/S0021-9991(03)00168-2'},
            {'title':'Chu & Kovasznay (1958), non-linear interactions in a viscous heat-conducting compressible gas','url':'https://doi.org/10.1017/S0022112058000148'}]}
    description['derived_sha256']={p.name:_sha(p) for p in output.iterdir() if p.is_file() and p.suffix in ('.npz','.png')}
    temporary=output/'acoustic_candidates.json.tmp';temporary.write_text(json.dumps(description,indent=2,ensure_ascii=False,allow_nan=False)+'\n');temporary.replace(output/'acoustic_candidates.json')
    return description


__all__=['read_planes','inspect_sources','render_acoustic_candidates']
