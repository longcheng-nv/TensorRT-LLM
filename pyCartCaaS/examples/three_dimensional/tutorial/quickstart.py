"""CPU-only teaching workflow. Run from pyCartCaaS; see the bilingual HTML guide.

prepare writes meshes/configurations, run advances a tiny 8-step workflow test,
and inspect reads real saved data and exports a ParaView-readable volume.
No CUDA/distributed launcher or production-result directory is used.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import sys

os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
PROJECT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT))

import numpy as np
from pycartcaas.core3d import CaseConfig3D
from pycartcaas.geometry3d import generate_surface, plot_mesh, save_mesh

CASES = ('sphere_ns', 'car_ns', 'rotor_euler', 'rotor_ns')
ROTOR = dict(type='rotor', blades=3, root_radius=.12, radius=.36,
             chord=.14, pitch_degrees=18., camber=.025,
             axis=[0.,0.,1.], center=[0.,0.,0.])


def write(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def make_case(name):
    rotor=name.startswith('rotor')
    geometry=(dict(ROTOR) if rotor else dict(type='sphere',radius=.25,center=[0.,0.,0.])
              if name=='sphere_ns' else dict(type='car',length=1.2,width=.5,height=.45,center=[0.,0.,0.]))
    config=CaseConfig3D(nx=32,ny=32,nz=40,length_x=4.,length_y=4.,length_z=5.,
        ns_flag=int(name!='rotor_euler'),reynolds=200.,
        reference_velocity=.24*.36 if rotor else .15,
        reference_length=.14 if rotor else .5 if name=='sphere_ns' else 1.2,
        freestream_velocity=(0.,0.,.04) if rotor else (.15,0.,0.),
        viscosity_law='sutherland',viscous_scheme='composed' if name=='rotor_euler' else 'energy_stable',
        boundary_condition='nonlinear_pml',pml_cells=6,pml_sigma_max=20.,pml_exponent=4.,
        cfl=.25,dt_max=.0005,filter_sigma=.01,dc_filter_enabled=True,
        backend='numpy',device='cpu',compile_rhs=False,low_memory_rk=False)
    return dict(schema='pycartcaas.core3d.case.v1',case=name,preset='smoke',
        config=asdict(config),geometry=geometry,surface_edge=.16 if name=='car_ns' else .18,
        omega=[0.,0.,.24] if rotor else [0.,0.,0.],rotation_center=[0.,0.,0.],
        end_time=.004,filter_reference_dt=.001,sample_every=1,checkpoint_every=4,
        ib_distribution_flag=3,ib_density_mode='exact',ib_linear_solver='direct',
        ib_tolerance=1e-9,seed_wake=False,initial_condition='uniform',
        probe_points=[[-.8,0.,.1],[.8,0.,.1],[0.,.8,.1],[0.,0.,1.]],
        purpose='CPU workflow teaching only: coarse mesh and eight tiny steps; not a resolved aerodynamic/acoustic study')


def grid_plot(mesh, directory, config):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(11,4.5))
    origin=config.origin or tuple(-v/2 for v in (config.length_x,config.length_y,config.length_z))
    faces=[o+np.arange(n+1)*h for o,n,h in zip(origin,(config.nx,config.ny,config.nz),config.spacing)]
    for ax,(i,j),label in zip(axes,[(0,1),(0,2)],['XY projection','XZ projection']):
        for x in faces[i]:ax.axvline(x,color='#d6e0e6',lw=.45,zorder=0)
        for y in faces[j]:ax.axhline(y,color='#d6e0e6',lw=.45,zorder=0)
        for triangle in mesh.vertices[mesh.faces]:
            closed=np.vstack((triangle,triangle[0]));ax.plot(closed[:,i],closed[:,j],color='#b86a22',lw=1.)
        ax.set(xlim=(origin[i],faces[i][-1]),ylim=(origin[j],faces[j][-1]),
               xlabel='xyz'[i],ylabel='xyz'[j],title=label+' | grid faces + surface projection')
        ax.set_aspect('equal')
    fig.suptitle('Independent Cartesian volume grid and immersed triangular surface | h=0.125')
    fig.tight_layout();fig.savefig(directory/'cartesian_and_surface.png',dpi=150);plt.close(fig)


def prepare(directory):
    directory=directory.resolve()
    if (directory/'tutorial_manifest.json').exists():
        raise FileExistsError('Use a new tutorial output directory to preserve earlier examples')
    directory.mkdir(parents=True,exist_ok=True)
    mesh_records=[]
    for name in CASES:
        spec=make_case(name);write(directory/'configs'/(name+'.json'),spec)
        write(directory/'geometry'/(name+'.json'),spec['geometry'])
        mesh=generate_surface(spec['geometry'],spec['surface_edge'])
        quality=mesh.quality_report()
        mesh.vertex_quadrature()  # Validate the nodal integration used by IB.
        if name in ('sphere_ns','car_ns') and not quality['closed']:
            raise ValueError('This teaching solid must have a closed surface: '+name)
        if quality['nonmanifold_edges'] or quality['inconsistent_interior_edges']:
            raise ValueError('Invalid surface topology/orientation: '+name)
        for suffix in ('obj','stl','json','vtk'):
            save_mesh(mesh,directory/'meshes'/(name+'.'+suffix))
        plot_mesh(mesh,directory/'meshes'/(name+'.png'))
        write(directory/'meshes'/(name+'_quality.json'),quality)
        mesh_records.append(dict(name=name,target_edge=spec['surface_edge'],quality=quality))
    # This geometry-only example is independently refined. It is deliberately
    # not installed as a twelve-blade body on the coarse CPU teaching grid.
    rotor12=dict(type='rotor',blades=12,root_radius=.2,radius=1.,chord=.06,
                 tip_chord=.45,pitch_degrees=20.,camber=.025,camber_position=.4,
                 planform_mesher='physical_lattice',axis=[0.,0.,1.],center=[0.,0.,0.])
    write(directory/'geometry/rotor12.json',rotor12)
    mesh12=generate_surface(rotor12,.04)
    save_mesh(mesh12,directory/'meshes/rotor12_geometry_only.obj')
    save_mesh(mesh12,directory/'meshes/rotor12_geometry_only.json')
    plot_mesh(mesh12,directory/'meshes/rotor12_geometry_only.png')
    write(directory/'meshes/rotor12_geometry_only_quality.json',mesh12.quality_report())
    cfg=CaseConfig3D.from_dict(make_case('rotor_ns')['config'])
    origin=cfg.origin or (-cfg.length_x/2,-cfg.length_y/2,-cfg.length_z/2)
    axes=[o+(np.arange(n)+.5)*h for o,n,h in zip(origin,(cfg.nx,cfg.ny,cfg.nz),cfg.spacing)]
    np.savez_compressed(directory/'volume_grid_axes.npz',x=axes[0],y=axes[1],z=axes[2])
    write(directory/'volume_grid.json',dict(shape_xyz=[cfg.nx,cfg.ny,cfg.nz],
        conservative_array_shape=[5,cfg.nz,cfg.ny,cfg.nx],spacing_xyz=cfg.spacing,
        origin=list(origin),first_cell_centers=[float(a[0]) for a in axes],
        note='Axes only; the uniform Cartesian solver grid is implicit, with no body-fitted volume mesh file.'))
    grid_plot(generate_surface(ROTOR,.18),directory,cfg)
    write(directory/'tutorial_manifest.json',dict(status='prepared',CPU_only=True,
        four_CPU_case_configs=CASES,meshes=mesh_records,
        rotor12_geometry_only=dict(target_edge=.04,quality=mesh12.quality_report()),
        GPU_experiments_started=False))
    return dict(status='prepared',directory=str(directory),cases=list(CASES))


def run(directory,name):
    from pycartcaas.core3d.harness import run_case
    directory=directory.resolve();target=directory/'runs'/name
    if target.exists():raise FileExistsError('Run already exists; choose a new output directory')
    spec=json.loads((directory/'configs'/(name+'.json')).read_text())
    assert spec['config']['backend']=='numpy' and spec['config']['device']=='cpu'
    report=run_case(spec,target,make_plots=True)
    assert report['status']=='passed' and report['requested_end_reached'] and all(report['checks'].values())
    return dict(status=report['status'],case=name,time=report['time'],steps=report['steps'],output=str(target))


def inspect(directory,name):
    from pycartcaas.core3d.io import load_checkpoint,save_vtk
    directory=directory.resolve();target=directory/'runs'/name
    report=json.loads((target/'report.json').read_text())
    with np.load(target/'flow.npz',allow_pickle=False) as f:
        shape=list(f['q'].shape);time=float(f['time'])
    with np.load(target/'probes.npz',allow_pickle=False) as f:
        samples=len(f['time']);pinf=float(f['pressure_inf'])
    # Read and export only. Advancing a loaded checkpoint with an immersed body
    # additionally requires reconstructing the matching IB object or CLI restart.
    solver=load_checkpoint(target/'checkpoint.npz',backend='numpy',device='cpu')
    save_vtk(solver,target/'flow.vtk')
    result=dict(status=report['status'],requested_end_reached=report['requested_end_reached'],
        actual_time=time,steps=report['steps'],q_shape=shape,
        pml_aux_shape=list(solver.state.pml_aux.shape) if solver.state.pml_aux is not None else None,
        saved_probe_samples=samples,probe_pressure_is='absolute static pressure',pressure_inf=pinf,
        physical_validation=report['physical_validation'],VTK=str(target/'flow.vtk'),
        note='An eight-step coarse-grid teaching run; passing means the workflow completed, not acoustic/DNS convergence.')
    write(target/'tutorial_inspection.json',result)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    p=sub.add_parser('prepare');p.add_argument('--output',type=Path,required=True)
    for action in ('run','inspect'):
        p=sub.add_parser(action);p.add_argument('--directory',type=Path,required=True)
        p.add_argument('--case',choices=CASES,default='rotor_ns')
    args=parser.parse_args()
    result=prepare(args.output) if args.action=='prepare' else (run if args.action=='run' else inspect)(args.directory,args.case)
    print(json.dumps(result,indent=2,ensure_ascii=False))


if __name__=='__main__':main()
