"""SM90 tensor-map transport for the nine native FP64 direction inputs."""


def build(direction, length, width, shape):
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.nvgpu import cpasync

    nx, ny, nz = shape[:3]
    extra = len(shape)>4 and shape[4]
    stress_indices=((0,3,4),(3,1,5),(4,5,2))[direction]
    volume = nx * ny * nz
    sx = length + 12 if direction == 0 else width
    sy = (width, length + 12, 1)[direction]
    sz = length + 12 if direction == 2 else 1

    @cute.jit
    def make_map(field, offset: cutlass.Constexpr, channels: cutlass.Constexpr, tile_channels: cutlass.Constexpr):
        tile = (sx, sy, sz, tile_channels)
        layout = cute.make_layout((nx, ny, nz, channels), stride=(1, nx, nx*ny, volume))
        source = cute.make_tensor(field.iterator + offset, layout)
        atom, coordinates = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), source, cute.make_layout(tile), tile)
        return atom, coordinates

    @cute.jit
    def descriptors(q, fields, mu, stress=None):
        primary=(make_map(fields,0,3,3),make_map(fields,4*volume,1,1),
                 make_map(mu,0,1,1),make_map(q,volume,4,4))
        if cutlass.const_expr(extra):
            return (*primary,make_map(stress,0,6,1))
        return primary

    @cute.jit
    def issue(pair, destination, x, y, z, channels: cutlass.Constexpr, barrier, component: cutlass.Constexpr=0):
        atom, coordinates = pair
        tile = (sx, sy, sz, channels)
        shared = cute.make_tensor(destination.iterator, cute.make_layout(tile))
        shifted = cute.domain_offset((x, y, z, component), coordinates)
        source = cute.local_tile(shifted, tile, (0, 0, 0, 0))
        dest, src = cpasync.tma_partition(atom, 0, cute.make_layout(1),
                                          cute.group_modes(shared, 0, 4),
                                          cute.group_modes(source, 0, 4))
        cute.copy(atom, src, dest, tma_bar_ptr=barrier)

    @cute.jit
    def issue_all(maps, u, temperature, mu, momentum, x, y, z, barrier, stress_dest=None):
        issue(maps[0], u, x, y, z, 3, barrier)
        issue(maps[1], temperature, x, y, z, 1, barrier)
        issue(maps[2], mu, x, y, z, 1, barrier)
        issue(maps[3], momentum, x, y, z, 4, barrier)
        if cutlass.const_expr(extra):
            for component in cutlass.range_constexpr(3):
                issue(maps[4],stress_dest[component],x,y,z,1,barrier,stress_indices[component])

    return descriptors, issue_all
