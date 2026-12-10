"""Retain static face geometry and revalidate the addresses used by the native transport each stage."""


def verify(halo, field, face_type, regions, *, sends=False):
    if len(halo.sweeps) != 3:
        return False
    layout = halo.layout
    neighbors = tuple(tuple(side for side in (-1, 1) if layout.peer(axis, side) is not None)
                      for axis in range(3))
    owned = tuple((s.start, s.stop, s.step) for s in layout.owned_slices(6))
    key = (id(layout), regions, neighbors, owned, field.shape, field.stride(), field.element_size())
    origin = field.data_ptr()
    attr = "_quiet_expected_sends" if sends else "_quiet_expected_receives"
    cached = getattr(halo, attr, None)
    if cached is None or cached[0] != key:
        expected = {}
        for axis, sides in enumerate(neighbors):
            for side in sides:
                spans = []
                for tx, rx in regions(layout, axis, side):
                    view = field[(slice(None), *(tx if sends else rx))]
                    spans.append((view.data_ptr() - origin, view.shape, view.stride()))
                expected[axis, side] = spans
        cached = key, expected
        setattr(halo, attr, cached)
    expected = cached[1]
    for axis, (sweep, sides) in enumerate(zip(halo.sweeps, neighbors)):
        faces = sweep[0]
        if len(faces) != len(sides):
            return False
        for side in sides:
            face = faces.get(side)
            spans = expected[axis, side]
            if type(face) is not face_type or len(face.pieces) != len(spans):
                return False
            if sends and (getattr(face.pack, "__func__", None) is not face_type.pack
                          or getattr(face.unpack, "__func__", None) is not face_type.unpack):
                return False
            for piece, (offset, shape, stride) in zip(face.pieces, spans):
                operand = piece[0 if sends else 1]
                if operand.data_ptr() != origin + offset or operand.shape != shape or operand.stride() != stride:
                    return False
    return True
