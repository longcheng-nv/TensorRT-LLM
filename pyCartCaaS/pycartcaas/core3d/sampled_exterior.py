"""Oriented exterior skin and positive wall quadrature for coaxial sliding joints."""
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from ..geometry3d import SurfaceMesh


class SampledExterior(SurfaceMesh):
    """Triangles describe the external skin; the IB uses the stored integration rule."""

    def __init__(self, vertices, faces, metadata, points, normals, areas, marker_ids, quality):
        super().__init__(vertices, faces, metadata)
        self.wall_points = points
        self.wall_normals = normals
        self.wall_areas = areas
        self.wall_marker_ids = marker_ids
        self._quality = quality

    def vertex_quadrature(self):
        return self.wall_points, self.wall_normals, self.wall_areas

    def quality_report(self):
        quality = super().quality_report() if self._quality is None else dict(self._quality)
        quality.update(quadrature_points=len(self.wall_points), quadrature_area=float(self.wall_areas.sum()))
        return quality


def check_zones(vertices, faces, entry, zones, tolerance):
    """Whole triangles must lie in a single nonoverlapping axial zone at every phase."""
    zv = vertices[:, 2][faces]
    lo, hi = zv.min(axis=1), zv.max(axis=1)
    covered = np.zeros(len(faces), dtype=bool)
    for zone in zones:
        if zone['part'] == entry:
            covered |= (lo >= zone['start'] - tolerance) & (hi <= zone['stop'] + tolerance)
    if not covered.all():
        raise ValueError(f'Sliding wall {entry} crosses an axial joint')


def load_sampled_exterior(bodies, edge):
    files = {b['geometry'] for b in bodies}
    digests = {b['geometry_sha256'] for b in bodies}
    if len(files) != 1 or len(digests) != 1:
        raise ValueError('A sampled exterior requires one assembly and digest for all its bodies')
    path = Path(files.pop())
    expected = digests.pop()
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024**2), b''):
            digest.update(block)
    if digest.hexdigest() != expected:
        raise ValueError('Sampled exterior file checksum differs from case input')
    with np.load(path, allow_pickle=False) as archive:
        info = json.loads(str(archive['metadata'].item()))
        if info['schema'] != 'pycartcaas.coaxial-sampled-exterior.v1':
            raise ValueError('Unknown prepared wall geometry schema')
        vertices, faces = archive['vertices'], archive['faces']
        points, normals, areas = archive['points'], archive['normals'], archive['areas']
    if not math.isclose(info['surface_edge'], edge, rel_tol=1e-12):
        raise ValueError('Case surface edge differs from its sampled wall geometry')
    if (points.shape != normals.shape or points.shape != (len(areas), 3) or not len(areas)
            or not np.isfinite(points).all() or not np.isfinite(areas).all() or (areas <= 0).any()
            or not np.allclose(np.linalg.norm(normals,axis=1),1.,rtol=1e-9)):
        raise ValueError('Invalid sampled exterior points, normals or areas')
    if [b['geometry_part'] for b in bodies] != [p['name'] for p in info['parts']]:
        raise ValueError('Case bodies do not match the ordered sliding components')
    zones = info['zones']
    if any(z['stop'] <= z['start'] for z in zones) or any(a['stop'] != b['start'] for a,b in zip(zones,zones[1:])):
        raise ValueError('Invalid sliding interface zone partition')
    v0 = f0 = p0 = 0
    entries = []
    ids = np.empty(len(points),dtype=np.int32)
    for i,(body, part) in enumerate(zip(bodies,info['parts'])):
        if (body.get('transform') or any(body['translation_velocity']) or any(body['omega'][:2])
                or (any(body['omega']) and any(body['rotation_center'][:2]))):
            raise ValueError('Sampled coaxial components use placed coordinates and the supplied z axis')
        v1,f1,p1 = v0+part['vertices'], f0+part['faces'], p0+part['markers']
        block = faces[f0:f1]
        if min(part['faces'],part['vertices'],part['markers'])<1 or block.min()<v0 or block.max()>=v1:
            raise ValueError('Invalid sliding component range')
        check_zones(vertices,block,part['name'],zones,1e-8)
        if not math.isclose(areas[p0:p1].sum(),part['area_R2'],rel_tol=1e-9):
            raise ValueError('The wall quadrature loses component surface area')
        ids[p0:p1]=i
        entries.append(dict(name=body['name'], omega=body['omega'], rotation_center=body['rotation_center'],
            translation_velocity=body['translation_velocity'], vertex_start=v0,vertex_stop=v1,
            face_start=f0,face_stop=f1,marker_start=p0,marker_stop=p1,surface_edge=edge,
            transform=None,blades=part.get('blades'),generator=dict(type='sampled_exterior',blades=part.get('blades'))))
        v0,f0,p0=v1,f1,p1
    if (v0,f0,p0)!=(len(vertices),len(faces),len(points)):
        raise ValueError('Sliding component ranges do not cover the assembly')
    metadata=dict(type='multi_body',bodies=entries,target_edge=edge,zero_thickness=False,
                  sampled_exterior_sha256=expected)
    return SampledExterior(vertices,faces,metadata,points,normals,areas,ids,info['quality'])
