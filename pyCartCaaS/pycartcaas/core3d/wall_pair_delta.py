"""Encode differences between the two wall request sets of one SSPRK step."""
import torch

from .wall_gpu_requests import peer_keys, symmetric_difference


def tagged(ids,counts):
    cells=torch.where(ids>=0,ids,~ids)
    return peer_keys((cells<<1)|(ids>=0),counts)


def unordered(keys,world):
    # A stable full packet preserves arbitrary request orders, including repeats.
    same_peer=(keys[1:]>>32)==(keys[:-1]>>32)
    bad=keys[1:][same_peer & (keys[1:]<=keys[:-1])]>>32
    return torch.bincount(bad,minlength=world)!=0


def merge_by_peer(first,second):
    keys=torch.cat((first,second))
    return keys[torch.argsort(keys>>32,stable=True)]


def encode(first,second):
    out_first,ids_first=first[1:3];out_second,ids_second=second[1:3]
    a,b=tagged(ids_first,out_first),tagged(ids_second,out_second)
    delta=symmetric_difference(a,b)
    count=torch.bincount(delta>>32,minlength=len(out_second))
    absolute=(count>=out_second)|unordered(a,len(out_second))|unordered(b,len(out_second))
    lengths=torch.where(absolute,~out_second,count)
    literal=peer_keys(ids_second,out_second)
    wire=merge_by_peer(literal[absolute[literal>>32]],delta[~absolute[delta>>32]])
    return lengths,wire.to(torch.int32)


def decode(first,incoming_first,wire,tagged_sizes):
    device=first.device
    sizes=torch.as_tensor(tagged_sizes,device=device,dtype=torch.int64)
    absolute=sizes<0
    a=tagged(first,torch.as_tensor(incoming_first,device=device,dtype=torch.int64))
    b=peer_keys(wire,torch.where(absolute,~sizes,sizes))
    toggled=symmetric_difference(a[~absolute[a>>32]],b[~absolute[b>>32]])
    bits=toggled&0xffffffff
    cells=bits>>1
    signed=torch.where((bits&1)!=0,cells,~cells)
    restored=(toggled & -0x100000000)|(signed & 0xffffffff)
    literal=b[absolute[b>>32]]
    return merge_by_peer(literal,restored).to(torch.int32).to(torch.int64)
