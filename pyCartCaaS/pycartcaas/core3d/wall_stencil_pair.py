"""Prepare both SSPRK wall stencils on the existing ordered geometry stream."""


class WallStencilPair:
    def __init__(self, targets):
        self.first, self.second = targets
        self.saved = None

    def material(self, wall, time, mode):
        if time == self.second and self.saved is not None:
            result, self.saved = self.saved, None
            return result
        if time == self.first:
            self.saved = None
        current = wall._material_targets(time)
        if time != self.first or mode not in ("1", "coordinates"):
            return current, None

        from .ib_wall_stencils import paired_wall_roles

        try:
            following = wall._material_targets(self.second)
            roles = paired_wall_roles(
                wall.cp, (current[-1], following[-1]), wall.axes, wall.spacing,
                with_coordinates=mode == "coordinates",
            )
        except (ValueError, FloatingPointError, MemoryError, OverflowError):
            # Validate poses in their original order if speculative work failed.
            roles = None
        if roles is None:
            return current, None
        self.saved = (following, roles[1])
        wall.paired_stencil_builds += 1
        return current, roles[0]
