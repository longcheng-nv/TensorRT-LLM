"""Carry the first body bytes with each direct or locally forwarded WAN length."""
import os
import torch


def check_options():
    incompatible = {
        "PCC_RHS_NODE_BUNDLE": {"1"},
        "PCC_RHS_CARTESIAN_SOURCE": {"1"},
        "PCC_RHS_ROTATE_SEND": {"1","active"},
        "PCC_RHS_STATIC_EMPTY_COUNTS": {"1"},
        "PCC_RHS_STAGE_PREDICTOR": {"1"},
        "PCC_RHS_FLOW_PREDICTOR": {"mean-z"},
    }
    if any(os.getenv(name) in values for name,values in incompatible.items()):
        raise ValueError("Routed exact prefixes require per-peer framing and chronological send histories")


def exchange(routing,halo,transfer):
    # One sorted entry per physical peer even if a periodic pair contributes
    # two directions, and even if a relay has fewer pieces on the reverse leg.
    writer=getattr(routing,"prefix_batch",None)
    prefixes=iter(writer.prefix()) if writer is not None else None
    first=[]
    for packet in routing.remote:
        if packet.codec is None:
            tx,rx=packet.send,packet.recv
        else:
            tx,rx=next(prefixes) if prefixes is not None else packet.codec.prefix()
        first.append((packet.peer,tx,rx))
    transfer(first,halo.group)
    halo.raw_network_bytes+=routing.raw_bytes
    halo.wire_bytes+=routing.raw_wire
    if not routing.encoded:return ()

    control=getattr(routing,"prefix_control",None)
    first_counts=getattr(getattr(routing,"prefix_decoder",None),"first_counts",None)
    if first_counts is not None:
        signed=first_counts()
    elif control is None:
        for packet in routing.encoded:
            codec=packet.codec
            codec.peer_count.copy_(codec.frames[1][:8].view(torch.int64))
        signed=routing.counts.tolist()
    else:
        signed=control.collect()
    tails=[]
    for packet,tx_len,rx_len in zip(routing.encoded,signed[0::2],signed[1::2],strict=True):
        tx,rx,total=packet.codec.tails(tx_len,rx_len)
        tails.append((packet.peer,tx,rx))
        halo.wire_bytes+=total
    # A local endpoint need only participate in its nonempty directions.
    # Empty groups issue no NCCL operations, matching the opposite endpoint.
    transfer(tails,halo.group)
    routing.routed_prefix_calls+=1
    return signed[1::2]
