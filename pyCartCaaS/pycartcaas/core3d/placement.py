"""Load a Cartesian volume and blade placement in physical process-group rank order."""

import json
from dataclasses import dataclass
from math import prod
from pathlib import Path


def _indices(document, name, *, length=None, limit=None):
    values = document.get(name)
    if (
        not isinstance(values, list)
        or not values
        or any(type(i) is not int for i in values)
    ):
        raise ValueError(f"{name} must be a nonempty array of integers")
    if length is not None and len(values) != length:
        raise ValueError(f"{name} must contain {length} integers")
    if any(i < 0 or (limit is not None and i >= limit) for i in values):
        raise ValueError(f"{name} contains an out-of-range index")
    return tuple(values)


@dataclass(frozen=True)
class CartesianPlacement:
    process_grid_xyz: tuple[int, int, int]
    ranks_per_node_xyz: tuple[int, int, int]
    brick_rank_map: tuple[int, ...]
    blade_owner_ranks: tuple[int, ...] | None
    process_cuts_xyz: tuple[tuple[int, ...], ...] | None = None

    @classmethod
    def load(cls, path):
        """Map canonical blocked geometric ranks to physical ranks; physical ranks are contiguous by host."""
        doc = json.loads(Path(path).read_text())
        if (
            not isinstance(doc, dict)
            or type(doc.get("schema_version")) is not int
            or doc["schema_version"] != 1
        ):
            raise ValueError("Expected Cartesian placement schema_version 1")
        grid = _indices(doc, "process_grid_xyz", length=3)
        block = _indices(doc, "ranks_per_node_xyz", length=3)
        if min(grid + block) < 1 or any(n % b for n, b in zip(grid, block)):
            raise ValueError(
                "Each positive node-block extent must divide the corresponding process-grid extent"
            )
        ranks, slots = prod(grid), prod(block)
        nodes = ranks // slots
        hosts = None
        if "rank_to_node" in doc:
            hosts = _indices(doc, "rank_to_node", length=ranks, limit=nodes)
        if "brick_rank_map" in doc:
            permutation = _indices(doc, "brick_rank_map", length=ranks, limit=ranks)
            if len(set(permutation)) != ranks:
                raise ValueError(
                    "brick_rank_map must be a permutation of process-group ranks"
                )
            if hosts is not None and hosts != tuple(
                rank // slots for rank in permutation
            ):
                raise ValueError("brick_rank_map disagrees with rank_to_node")
        elif hosts is not None:
            next_slot = [0] * nodes
            ordered = []
            for host in hosts:
                if next_slot[host] == slots:
                    raise ValueError(
                        f"Physical node {host} has more than {slots} volume bricks"
                    )
                ordered.append(host * slots + next_slot[host])
                next_slot[host] += 1
            permutation = tuple(ordered)
        else:
            raise ValueError("Provide rank_to_node or brick_rank_map")
        owners = None
        blade_hosts = (
            _indices(doc, "blade_to_node", limit=nodes)
            if "blade_to_node" in doc
            else None
        )
        if "blade_to_rank" in doc:
            owners = _indices(doc, "blade_to_rank", limit=ranks)
            if (
                blade_hosts is not None
                and tuple(rank // slots for rank in owners) != blade_hosts
            ):
                raise ValueError("blade_to_rank disagrees with blade_to_node")
        elif blade_hosts is not None:
            next_owner = [0] * nodes
            assigned = []
            for host in blade_hosts:
                assigned.append(host * slots + next_owner[host] % slots)
                next_owner[host] += 1
            owners = tuple(assigned)
        cuts = None
        if "process_cuts_xyz" in doc:
            from .brick_cuts import ExplicitBrickLayout

            axes = doc["process_cuts_xyz"]
            if not isinstance(axes, list) or len(axes) != 3 or not all(isinstance(a, list) and a for a in axes):
                raise ValueError("process_cuts_xyz must contain three nonempty arrays")
            # The physical mesh is verified again at initialization of the case.
            shape = tuple(a[-1] for a in axes)
            if any(type(n) is not int or n < 1 for n in shape):
                raise ValueError("Each Cartesian cut array must end at a positive cell index")
            cuts = ExplicitBrickLayout(shape, grid, 0, cuts_xyz=axes).cuts_xyz
        return cls(grid, block, permutation, owners, cuts)
