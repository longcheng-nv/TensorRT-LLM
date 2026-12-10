"""Classify a Cartesian transport link independently of the geometric rank map."""

from math import prod


def peer_is_remote(peer, rank, ranks_per_block, host_ids=None):
    if host_ids is not None:
        return host_ids[peer] != host_ids[rank]
    return peer // ranks_per_block != rank // ranks_per_block


def crosses_host(layout, peer):
    return peer_is_remote(
        peer,
        layout.rank,
        prod(layout.ranks_per_node_xyz),
        getattr(layout, "physical_host_ids", None),
    )
