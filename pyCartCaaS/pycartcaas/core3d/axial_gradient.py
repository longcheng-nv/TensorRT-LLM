"""Read the radius-three support of a column CTA from exact axial-velocity ballot words."""


def build(tx, ty, zc, wrapped=False):
    import cutlass
    import cutlass.cute as cute
    from .energy_cute import _cta_all

    threads = tx * ty
    # A misaligned row with tx+6 elements intersects at most this many words.
    words_per_row = (tx + 68) // 32
    rows_y, rows_z = ty + 6, zc + 6

    @cute.jit
    def matches(labels, offset, first, length, unit):
        good = True
        if length > 0:
            last = first + length - 1
            word = first // 32 + unit
            if word <= last // 32:
                needed = cutlass.Int32(-1)
                if word == first // 32:
                    needed = needed & (cutlass.Int32(-1) << (first % 32))
                if word == last // 32:
                    needed = needed & ~(cutlass.Int32(-2) << (last % 32))
                good = (labels[offset + word] & needed) == needed
        return good

    @cute.jit
    def covers(fields, vol, nx, ny, nz, x, y, z0, z1, tid):
        labels = cute.recast_tensor(fields, cutlass.Int32)
        offset = 7 * cutlass.Int64(vol)
        xlo, xhi = x - 3, x + tx + 3
        ylo, yhi = y - 3, y + ty + 3
        zlo, zhi = z0 - 3, z1 + 3
        whole = (xlo >= 0) & (xhi <= nx) & (ylo >= 0) & (yhi <= ny) & (zlo >= 0) & (zhi <= nz)
        head = (z0 * ny + y) * nx + x
        head_word = labels[offset + head // 32]
        possible = (whole | cutlass.const_expr(wrapped)) & (((head_word >> (head % 32)) & 1) != 0)
        covered = False
        if possible:
            valid = tid >= 0
            for j in cutlass.range_constexpr((words_per_row * rows_y * rows_z + threads - 1) // threads):
                slot = tid + j * threads
                row_y = (slot // words_per_row) % rows_y
                row_z = slot // (words_per_row * rows_y)
                unit = slot % words_per_row
                if whole:
                    if row_z < zhi-zlo:
                        first = ((zlo+row_z)*ny + ylo+row_y)*nx+xlo
                        valid = valid & matches(labels,offset,first,tx+6,unit)
                elif cutlass.const_expr(wrapped):
                    # A component may be much thinner than its CTA or halo.
                    # Once the input dimension is covered, later wraps repeat
                    # the same sites. A wrapped x row has two contiguous pieces.
                    if row_y < min(rows_y,ny) and row_z < min(zhi-zlo,nz):
                        yy = (ylo+row_y+8*ny)%ny
                        zz = (zlo+row_z+8*nz)%nz
                        row = (zz*ny+yy)*nx
                        first_x = (xlo+8*nx)%nx
                        count = min(tx+6,nx)
                        left = min(nx-first_x,count)
                        valid = valid & matches(labels,offset,row+first_x,left,unit)
                        valid = valid & matches(labels,offset,row,count-left,unit)
            covered = _cta_all(valid)
        return covered

    return covers
