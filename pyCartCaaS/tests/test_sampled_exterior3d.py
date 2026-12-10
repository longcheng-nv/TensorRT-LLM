import hashlib
import json

import numpy as np
import pytest

from pycartcaas.core3d.bodies import build_case_mesh, submesh
from pycartcaas.core3d.ib import marker_body_ids


def prepared_case(tmp_path):
    triangle = np.array([[1.,0.,0.], [2.,0.,0.], [1.,1.,0.]])
    vertices = np.concatenate((triangle, triangle+[0.,0.,1.]))
    faces = np.array([[0,1,2], [3,4,5]])
    points = np.array([[1.3,.2,0.], [1.25,.25,1.], [1.5,.25,1.]])
    areas = np.array([.5,.25,.25])
    names = ('front', 'rear')
    metadata = dict(schema='pycartcaas.coaxial-sampled-exterior.v1', surface_edge=.2,
        parts=[dict(name=name,vertices=3,faces=1,markers=i+1,area_R2=.5)
               for i,name in enumerate(names)], quality={'surface_area':1.,'vertices':6},
        zones=[dict(part='front',start=-.1,stop=.5),dict(part='rear',start=.5,stop=1.1)])
    path=tmp_path/'walls.npz'
    np.savez(path,vertices=vertices,faces=faces,points=points,areas=areas,
             normals=np.tile([0.,0.,1.],(3,1)),metadata=np.array(json.dumps(metadata)))
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(surface_edge=.2,bodies=[dict(name=name,geometry=str(path),geometry_part=name,
        geometry_sha256=digest,omega=[0.,0.,w]) for name,w in zip(names,(1.,-1.))])


def test_markers_follow_their_bodies_independently_of_triangle_vertices(tmp_path):
    mesh=build_case_mesh(prepared_case(tmp_path))
    assert mesh.quality_report()['quadrature_points']==3
    np.testing.assert_array_equal(marker_body_ids(mesh,'vertex',3),[0,1,1])
    rear=submesh(mesh,[1])
    points,_,areas=rear.vertex_quadrature()
    np.testing.assert_array_equal(points,mesh.wall_points[1:])
    np.testing.assert_array_equal(areas,[.25,.25])
    np.testing.assert_array_equal(marker_body_ids(rear,'vertex',2),[0,0])
    assert rear.metadata['bodies'][0]['omega']==[0.,0.,-1.]


def test_checked_input_and_sliding_axis(tmp_path):
    case=prepared_case(tmp_path)
    case['bodies'][1]['omega']=[1.,0.,0.]
    with pytest.raises(ValueError,match='z axis'):
        build_case_mesh(case)
    for body in case['bodies']:
        body['geometry_sha256']='0'*64
    with pytest.raises(ValueError,match='checksum'):
        build_case_mesh(case)
