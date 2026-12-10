"""Transfer accepted, material-order PCG multipliers when whole blades change owner."""

import numpy as np
import torch
import torch.distributed as dist


def exchange_history(history, labels, old_owners, new_owners, rank, group, device):
    """Return False when a shared accepted time level is unavailable on the old owners."""
    previous = old_owners[labels]
    current = new_owners[labels]
    old = np.flatnonzero(previous == rank)
    new = np.flatnonzero(current == rank)
    # Every rank participates in the same decision, including fluid-only ranks.
    # An in-progress later RK stage also keeps its provisional history local.
    info = np.zeros(9, dtype=np.float64)
    if history.pending:
        info[0] = -1.0
    elif len(old):
        info[0] = -1.0
        if (
            len(history.accepted) == 3
            and history.end_time is not None
            and len(history.accepted_times) == 3
            and all(t is not None for t in history.accepted_times)
        ):
            info[0] = 1.0
            info[2:6] = (history.end_time, *history.accepted_times)
            if len(history.older) == 3 and all(
                t is not None for t in history.older_times
            ):
                info[1] = 1.0
                info[6:9] = history.older_times
    # Columns hold eligibility, availability of an older solution, and the
    # accepted end time followed by three current and three older stage times.
    status = torch.as_tensor(info, device=device)
    votes = [torch.empty_like(status) for _ in range(dist.get_world_size(group))]
    dist.all_gather(votes, status, group=group)
    metadata = torch.stack(votes).cpu().numpy()
    active = metadata[metadata[:, 0] > 0]
    if (
        np.any(metadata[:, 0] < 0)
        or not len(active)
        or not np.isfinite(active).all()
        or not np.all(active[:, 2:6] == active[0, 2:6])
    ):
        return False
    use_older = np.all(active[:, 1] == 1) and np.all(active[:, 6:9] == active[0, 6:9])
    columns = 6 if use_older else 3

    def tensor(values):
        return torch.as_tensor(values, device=device)

    if len(old):
        values = history.accepted + (history.older if use_older else ())
        data = torch.stack([torch.from_dlpack(v) for v in values], dim=1)
    else:
        data = torch.empty((0, columns), dtype=torch.float64, device=device)

    # IDs within a peer are already in ascending global material order.
    # The receiver reconstructs the same row order from the two blade maps.
    def peer_rows(peers):
        remote = np.flatnonzero(peers != rank)
        order = remote[np.argsort(peers[remote], kind="stable")]
        counts = np.bincount(peers[remote], minlength=len(votes)).tolist()
        return tensor(order), counts

    send_rows, send_counts = peer_rows(current[old])
    receive_rows, receive_counts = peer_rows(previous[new])
    incoming = data.new_empty((len(receive_rows), columns))
    dist.all_to_all_single(
        incoming, data[send_rows], receive_counts, send_counts, group=group
    )
    if len(new):
        result = data.new_empty((len(new), columns))
        local = np.flatnonzero(previous[new] == rank)
        result[tensor(local)] = data[tensor(np.searchsorted(old, new[local]))]
        result[receive_rows] = incoming
        rows = result.T.contiguous().unbind()
        if result.device.type == "cuda":
            import cupy as cp

            vectors = tuple(cp.from_dlpack(v) for v in rows)
        else:
            vectors = tuple(v.numpy() for v in rows)
    provisional = history.pending is not None
    history.reset()
    if provisional:
        history.pending, history.pending_times = [], []
    if len(new):
        history.accepted = vectors[:3]
        history.accepted_times = tuple(active[0, 3:6])
        history.end_time = float(active[0, 2])
        if use_older:
            history.older = vectors[3:]
            history.older_times = tuple(active[0, 6:9])
    history.material_remaps += 1
    return True
