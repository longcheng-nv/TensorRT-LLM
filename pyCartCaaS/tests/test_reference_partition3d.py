import json
import pytest
from pycartcaas.core3d.reference_edge_tiles import partition
from pycartcaas.core3d.reference_partition import selected

ROOT=((0,100),(0,100),(0,100))
A=((0,50),(0,100),(0,100))
B=((50,100),(0,100),(0,100))


def write(tmp_path,parts):
    f=tmp_path/'partition.json'
    f.write_text(json.dumps(dict(schema=1,shape=(100,100,100),rows=[dict(deep=ROOT,parts=parts)])))
    return str(f)


def test_only_the_exact_owned_parent_is_subdivided(tmp_path):
    p=write(tmp_path,[A,B])
    assert selected(ROOT,(100,)*3,p)==(A,B)
    assert selected(A,(100,)*3,p)==(A,)
    assert partition((ROOT,A,B),(100,)*3,5,'plan='+p)==((0,A),(0,B),(1,A),(2,B))


@pytest.mark.parametrize('parts',[[A],[A,A],[A,((51,101),*A[1:])],[((0,50.0),*A[1:]),B],[]])
def test_rejects_holes_overlaps_and_bad_bounds(tmp_path,parts):
    with pytest.raises(ValueError): selected(ROOT,(100,)*3,write(tmp_path,parts))


def test_rejects_different_domain(tmp_path):
    with pytest.raises(ValueError): selected(ROOT,(98,100,100),write(tmp_path,[A,B]))
