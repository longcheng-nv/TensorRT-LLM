from datetime import timedelta
from types import SimpleNamespace

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from pycartcaas.core3d.wall_pair_routes import exchange


def signed_ids(src, dst, phase, compact):
    # Rank two has no material and still receives the other senders' queries.
    n=0 if src==2 else (src+2*dst+phase)%6
    ids=torch.arange(n,dtype=torch.int64)+1000*src+100*dst+phase*(10 if compact else 2**32)
    return torch.where(ids%2==0,ids,~ids)


def exercise(rank,url):
    torch.set_num_threads(1)
    size=3
    dist.init_process_group('gloo',init_method=url,rank=rank,world_size=size,timeout=timedelta(seconds=45))
    try:
        for compact,delta in ((True,False),(True,True),(False,False)):
            for failed in (None,0,1):
                def take(time):
                    if failed==time and rank==1:raise ValueError('failed geometry')
                    chunks=[signed_ids(rank,dst,time,compact) for dst in range(size)]
                    return time,torch.cat(chunks)
                def layout(ids,time):
                    send=torch.tensor([len(signed_ids(rank,dst,time,compact)) for dst in range(size)],dtype=torch.int64)
                    order=torch.arange(ids.numel())
                    return order,send,ids,ids>=0,order
                def finish(ids,time,prepared,queried):
                    sources=[signed_ids(src,rank,time,compact) for src in range(size)]
                    assert torch.equal(torch.cat(sources),queried)
                    _,send,recv,send_w,recv_w=prepared
                    assert recv==list(map(len,sources)) and recv_w==[int((s>=0).sum()) for s in sources]
                    targets=[signed_ids(rank,dst,time,compact) for dst in range(size)]
                    assert send==list(map(len,targets)) and send_w==[int((s>=0).sum()) for s in targets]
                    return queried
                def raise_error(_,message):
                    messages=[None]*size
                    dist.all_gather_object(messages,message)
                    assert messages[1]=='ValueError: failed geometry'
                    raise RuntimeError('collective failed')
                wall=SimpleNamespace(_take=take,_request_layout=layout,_raise_collective_error=raise_error,
                                     _route=finish,world=size,device='cpu',group=None,_compact_requests=compact,
                                     _pair_delta=delta,paired_pose_full_second_words=0,paired_pose_wire_second_words=0,
                                     route_support_certified=True)
                pair=exchange(wall,(0,1),invalidate=rank==0)
                for stage in (0,1):
                    if failed==stage:
                        try:pair[stage].route(wall)
                        except RuntimeError as e:assert str(e)=='collective failed'
                        else:raise AssertionError('Failed schedule accepted')
                        break
                    pose,ids=pair[stage].route(wall)
                    assert pose==stage and ids.dtype==torch.int64
                    assert not wall.route_support_certified
    finally:dist.destroy_process_group()


def test_query_pair_preserves_peer_schedules_and_delays_later_fault(tmp_path):
    mp.start_processes(exercise,args=((tmp_path/'init').as_uri(),),nprocs=3,join=True,start_method='fork')


def test_pair_delta_order_and_high_bits():
    from pycartcaas.core3d.wall_pair_delta import encode,decode

    def route(groups):
        return None,torch.tensor(list(map(len,groups)),dtype=torch.int64),torch.tensor(
            [x for group in groups for x in group],dtype=torch.int64)
    # Same keys, changed write permission, a nonmonotone peer, repeats, and
    # empty send/receive sets are independent peers of one packed transfer.
    high=(1<<31)-1
    original=[[],list(range(32))+[~high],[6,7,8],[~4,~4],[],[41,42]]
    second=[[],list(range(30))+[~30,31,~high],[8,6],[~4,~4],[~high],[]]
    a,b=route(original),route(second)
    sizes,wire=encode(a,b)
    assert sizes.tolist()==[-1,2,~2,~2,~1,~0]
    assert torch.equal(decode(a[2],a[1],wire,sizes.tolist()),b[2])
