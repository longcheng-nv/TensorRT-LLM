"""Place Cartesian rank launch threads on disjoint Slurm-allowed CPU cores near their GPUs."""
import os
from pathlib import Path
import socket


def cpulist(value):
    cpus=set()
    for field in value.strip().split(','):
        if field:
            low,_,high=field.partition('-')
            cpus.update(range(int(low),int(high or low)+1))
    return cpus


def host_plan(records, siblings):
    """First give each rank one core; assign the rest by locality and load."""
    from scipy.optimize import linear_sum_assignment
    import numpy as np
    ranks=sorted(records)
    allowed=[set(records[r]['allowed']) for r in ranks]
    near=[set(records[r]['near']) for r in ranks]
    groups=[]
    for c in sorted(set.union(*allowed)):
        group=set(siblings[c])
        overlaps=[v for v in groups if v&group]
        for v in overlaps:
            groups.remove(v); group.update(v)
        groups.append(group)
    groups.sort(key=min)
    if len(groups)<len(ranks):
        return {}
    cost=np.full((len(ranks),len(groups)),1_000_000,dtype=np.int64)
    for i in range(len(ranks)):
        for j,group in enumerate(groups):
            use=allowed[i].intersection(group)
            if use:
                cost[i,j]=0 if near[i]&use else 1
    rr,cc=linear_sum_assignment(cost)
    if len(rr)!=len(ranks) or any(cost[i,j]>1 for i,j in zip(rr,cc)):
        return {}
    assignment={int(j):int(i) for i,j in zip(rr,cc)}
    size=[1]*len(ranks)
    for j,group in enumerate(groups):
        if j in assignment:
            continue
        candidates=[i for i in range(len(ranks)) if cost[i,j]<=1]
        owner=min(candidates,key=lambda i:(cost[i,j],size[i],i))
        assignment[j]=owner
        size[owner]+=1
    result={r:set() for r in ranks}
    for j,i in assignment.items():
        result[ranks[i]].update(allowed[i].intersection(groups[j]))
    return result


def bind_launch_thread(device):
    import cupy as cp
    import torch.distributed as dist
    host=os.getenv('PCC_ALLOCATED_HOST') or socket.gethostname()
    allowed=set(os.sched_getaffinity(0))
    bus=cp.cuda.Device(device.index).pci_bus_id.lower()
    sysfs=Path('/sys')
    path=sysfs/'bus/pci/devices'/bus/'local_cpulist'
    try:
        near=cpulist(path.read_text())
    except (OSError,ValueError):
        near=set()
    local=dict(host=host,allowed=sorted(allowed),near=sorted(allowed&near))
    all_records=[None]*dist.get_world_size()
    dist.all_gather_object(all_records,local)
    records={r:v for r,v in enumerate(all_records) if v['host']==host}
    siblings={}
    for c in {i for v in records.values() for i in v['allowed']}:
        try:
            siblings[c]=cpulist((sysfs/f'devices/system/cpu/cpu{c}/topology/thread_siblings_list').read_text())
        except (OSError,ValueError):
            siblings[c]={c}
    chosen=host_plan(records,siblings).get(dist.get_rank(),allowed)
    # pid 0 identifies this thread. Existing CUDA/NCCL progress threads keep
    # their own placement; subsequently created launch workers inherit this mask.
    try:
        os.sched_setaffinity(0,chosen)
        error=None
    except OSError as exc:
        error=str(exc)
    return dict(pci=bus,before=sorted(allowed),near=sorted(near&allowed),
                after=sorted(os.sched_getaffinity(0)),error=error)
