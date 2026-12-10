"""Select whole-brick RHS evaluation while preserving a common halo protocol."""

from .cartesian_hosts import crosses_host


def wants_whole(layout, selection):
    if not selection or selection == "off":
        return False
    if selection == "all":
        return True
    if selection == "local":
        return all(
            peer is None or not crosses_host(layout, peer)
            for axis in range(3)
            for peer in (layout.peer(axis, -1), layout.peer(axis, 1))
        )
    selected = False
    for token in selection.split(","):
        ends = token.strip().split("-")
        if len(ends) not in (1, 2) or any(
            not e.isascii() or not e.isdecimal() for e in ends
        ):
            raise ValueError(
                "Expected off, all, local or a list of Cartesian process-group rank ranges"
            )
        lo, hi = int(ends[0]), int(ends[-1])
        if not 0 <= lo <= hi < layout.world_size:
            raise ValueError(
                "Whole-brick RHS rank range lies outside the Cartesian process group"
            )
        selected |= lo <= layout.rank <= hi
    return selected
