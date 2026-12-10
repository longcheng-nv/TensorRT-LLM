"""Optional scheduling hint for exact FP64 scans of previously observed Cartesian bricks."""
from hashlib import sha256
from pathlib import Path
import json


def load_windows(layout, partition, filename):
    """Only listed output rectangles may attempt the regular runtime exact-word predicate."""
    data=json.loads(Path(filename).read_bytes())
    if (data.get('version')!=1 or tuple(data['shape_xyz'])!=tuple(layout.shape_xyz)
            or tuple(data['grid_xyz'])!=tuple(layout.partitions)
            or data['partition_sha256']!=sha256(Path(partition).read_bytes()).hexdigest()):
        raise ValueError('Exact scan windows require their original brick partition')
    record=data['regions'][','.join(map(str,layout.coords))]
    if tuple(map(tuple,record['bounds']))!=layout.bounds:
        raise ValueError('Exact scan window rank bounds differ from current layout')
    result=set()
    for entry in record['eligible']:
        if (len(entry)!=3 or any(len(limits)!=2 or type(limits[0]) is not int or type(limits[1]) is not int
                or not lo<=limits[0]<limits[1]<=hi for limits,(lo,hi) in zip(entry,layout.bounds))):
            raise ValueError('Exact scan window must be contained in this rank')
        box=tuple(map(tuple,entry))
        if box in result:
            raise ValueError('Duplicate exact scan window')
        result.add(box)
    return frozenset(result)
