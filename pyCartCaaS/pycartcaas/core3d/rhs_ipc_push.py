"""Publish directly into an NVLink peer's narrow X ghosts and pull wider faces."""
from .rhs_ipc_halo import packet_views


def push_descriptors(rank,stage,wave,metadata,addresses):
    rows=[]
    controls=[]
    blocks=read_bytes=write_bytes=0
    for packet in wave:
        peer=packet.peer
        sources,targets=packet_views(packet)
        remote_sources=metadata[peer][3][stage].get(rank,())
        remote_targets=metadata[peer][4][stage].get(rank,())
        if len(sources)!=len(remote_targets) or len(targets)!=len(remote_sources):
            raise ValueError("Mismatched local IPC push piece count")
        release=acquire=False
        for pushing,local,remote in ((True,sources,remote_targets),(False,targets,remote_sources)):
            for view,(shape,strides,offset) in zip(local,remote):
                if (tuple(shape)!=tuple(view.shape) or shape[0]!=5 or strides[-1]!=1 or view.stride(-1)!=1
                        or offset<0 or offset%8 or any(s<1 for s in strides)):
                    raise ValueError("Mismatched local IPC push rectangle")
                _,nz,ny,nx=shape
                # A producer writes X-narrow pieces. A consumer reads other
                # pieces. For the non-issuing side the ready signal makes
                # either its source or its destination available to the peer.
                if (nx<=6)!=pushing:
                    release=True
                    continue
                acquire=True
                local_desc=(view.data_ptr(),*view.stride()[:3])
                peer_desc=(addresses[peer]+offset,*strides[:3])
                source,dest=(local_desc,peer_desc) if pushing else (peer_desc,local_desc)
                cells=nz*ny*nx
                blocks+=(cells+255)//256
                rows.append([blocks,cells,nx,ny,*source,*dest])
                if pushing:write_bytes+=view.nbytes
                else:read_bytes+=view.nbytes
        controls.append((peer,release,acquire))
    return rows,controls,read_bytes,write_bytes
