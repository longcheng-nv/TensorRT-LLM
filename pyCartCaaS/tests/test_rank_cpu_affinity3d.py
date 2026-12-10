from pycartcaas.core3d.rank_cpu_affinity import cpulist, host_plan


def test_socket_local_cores_keep_siblings_and_slurm_masks():
    all_cpus=set(range(8))
    siblings={i:{i%4,i%4+4} for i in all_cpus}
    records={i:dict(allowed=all_cpus,near=cpulist('0-1,4-5') if i<2 else cpulist('2-3,6-7')) for i in (0,1,2)}
    plan=host_plan(records,siblings)
    assert all(plan[i] <= records[i]['near'] for i in records)
    assert sum(len(v) for v in plan.values())==len(set.union(*plan.values()))==8
    assert all(c+4 in v for v in plan.values() for c in v if c<4)
    records[0]['allowed']={1,5}
    assert host_plan(records,siblings)[0]=={1,5}


def test_shared_single_core_keeps_existing_placement():
    values={0:dict(allowed=[2],near=[2]),1:dict(allowed=[6],near=[6])}
    assert not host_plan(values,{2:{2,6},6:{2,6}})
