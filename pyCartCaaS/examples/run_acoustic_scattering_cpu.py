"""Run a small CPU acoustic-scattering demo and write a pressure GIF.

This is a lightweight demonstration built on the CartCaaS-Py reference kernels:
DRP7 derivatives, low-storage LDDRK, ghost cells, and an auxiliary-variable
PML with a polynomial absorption profile. The scatterer is an approximate rigid
circular cylinder enforced by zeroing velocity inside the solid mask.

Important: this demo is a linear-acoustic visualization, not the strict solver.
The strict Core2D path (``pycartcaas.core2d``) advances the full conservative
Q/F/G and Au/S/SAu system with immersed-boundary forcing; this script only
reproduces the auxiliary-PML pattern for linear acoustics. It writes
``pressure_fields/pressure_step_*.npy``, ``pressure_timeseries.npy`` and
``pressure_scattering.gif`` to ``output/acoustic_scattering_cpu/``.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from pycartcaas.lddrk import lddrk_step
from pycartcaas.stencil import drp7


@dataclass(frozen=True)
class DemoConfig:
    nx: int = 96
    ny: int = 64
    na: int = 4
    steps: int = 180
    save_every: int = 6
    cfl: float = 0.28
    sound_speed: float = 1.0
    rho0: float = 1.0
    length_x: float = 3.0
    length_y: float = 2.0
    cylinder_radius: float = 0.18
    pml_width: int = 12
    pml_sigma0: float = 7.5
    pml_order: float = 4.0
    source_frequency: float = 9.0
    source_t0: float = 0.28
    source_width: float = 0.08
    source_x: float = -0.95
    source_y: float = 0.0
    gif_fps: int = 12

    @property
    def dx(self) -> float:
        return self.length_x / self.nx

    @property
    def dy(self) -> float:
        return self.length_y / self.ny

    @property
    def dt(self) -> float:
        return self.cfl * min(self.dx, self.dy) / self.sound_speed

    @property
    def shape(self) -> tuple[int, int]:
        return self.ny + 2 * self.na, self.nx + 2 * self.na

    @property
    def interior(self) -> tuple[slice, slice]:
        return slice(self.na, self.na + self.ny), slice(self.na, self.na + self.nx)


def fill_farfield_halo(field: np.ndarray, na: int) -> None:
    """Set outer ghost cells to the ambient perturbation state."""

    field[:, :na] = 0.0
    field[:, -na:] = 0.0
    field[:na, :] = 0.0
    field[-na:, :] = 0.0


def make_coordinates(config: DemoConfig) -> tuple[np.ndarray, np.ndarray]:
    x = (np.arange(config.nx) + 0.5) * config.dx - 0.5 * config.length_x
    y = (np.arange(config.ny) + 0.5) * config.dy - 0.5 * config.length_y
    return np.meshgrid(x, y)


def make_pml_sigma(config: DemoConfig) -> tuple[np.ndarray, np.ndarray]:
    """Polynomial PML absorption coefficients sigma0 ((width - i)/width)^order for the x and y directions."""

    sigma_x = np.zeros(config.shape)
    sigma_y = np.zeros(config.shape)
    iy, ix = config.interior
    local_x = np.zeros((config.ny, config.nx))
    local_y = np.zeros((config.ny, config.nx))
    width = config.pml_width
    for i in range(width):
        value = config.pml_sigma0 * ((width - i) / width) ** config.pml_order
        local_x[:, i] = np.maximum(local_x[:, i], value)
        local_x[:, -1 - i] = np.maximum(local_x[:, -1 - i], value)
        local_y[i, :] = np.maximum(local_y[i, :], value)
        local_y[-1 - i, :] = np.maximum(local_y[-1 - i, :], value)
    sigma_x[iy, ix] = local_x
    sigma_y[iy, ix] = local_y
    fill_farfield_halo(sigma_x, config.na)
    fill_farfield_halo(sigma_y, config.na)
    return sigma_x, sigma_y


def make_cylinder_mask(config: DemoConfig) -> np.ndarray:
    xx, yy = make_coordinates(config)
    interior_mask = xx * xx + yy * yy <= config.cylinder_radius**2
    mask = np.zeros(config.shape, dtype=bool)
    mask[config.interior] = interior_mask
    return mask


def make_source(config: DemoConfig) -> np.ndarray:
    xx, yy = make_coordinates(config)
    source = np.zeros(config.shape)
    radius2 = (xx - config.source_x) ** 2 + (yy - config.source_y) ** 2
    source[config.interior] = np.exp(-radius2 / (2.0 * config.source_width**2))
    fill_farfield_halo(source, config.na)
    return source


def source_time(config: DemoConfig, time: float) -> float:
    omega = 2.0 * np.pi * config.source_frequency
    envelope = np.exp(-((time - config.source_t0) / config.source_t0) ** 2)
    return float(np.sin(omega * time) * envelope)


def pressure_to_image(pressure: np.ndarray, solid: np.ndarray, limit: float) -> Image.Image:
    scaled = np.clip(pressure / limit, -1.0, 1.0)
    red = np.where(scaled > 0.0, 255, 255 * (1.0 + scaled))
    green = 255 * (1.0 - np.abs(scaled))
    blue = np.where(scaled < 0.0, 255, 255 * (1.0 - scaled))
    rgb = np.stack([red, green, blue], axis=-1).astype(np.uint8)
    rgb[solid] = np.array([30, 30, 30], dtype=np.uint8)
    return Image.fromarray(rgb, mode="RGB").resize((pressure.shape[1] * 4, pressure.shape[0] * 4))


def run_demo(config: DemoConfig, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    frame_dir = output_dir / "pressure_fields"
    frame_dir.mkdir(parents=True, exist_ok=True)

    sigma_x, sigma_y = make_pml_sigma(config)
    solid = make_cylinder_mask(config)
    source = make_source(config)
    state = {
        name: np.zeros(config.shape)
        for name in ("p", "u", "v", "aux_x_p", "aux_x_u", "aux_x_v", "aux_y_p", "aux_y_u", "aux_y_v")
    }
    images: list[Image.Image] = []
    saved_fields: list[np.ndarray] = []

    def rhs(fields: dict[str, np.ndarray], stage_fraction: float) -> dict[str, np.ndarray]:
        p = fields["p"].copy()
        u = fields["u"].copy()
        v = fields["v"].copy()
        aux_x_p = fields["aux_x_p"].copy()
        aux_x_u = fields["aux_x_u"].copy()
        aux_x_v = fields["aux_x_v"].copy()
        aux_y_p = fields["aux_y_p"].copy()
        aux_y_u = fields["aux_y_u"].copy()
        aux_y_v = fields["aux_y_v"].copy()
        for field in (p, u, v, aux_x_p, aux_x_u, aux_x_v, aux_y_p, aux_y_u, aux_y_v):
            fill_farfield_halo(field, config.na)
        u[solid] = 0.0
        v[solid] = 0.0

        dpdx = drp7(p, config.dx, axis=-1)
        dpdy = drp7(p, config.dy, axis=-2)
        dudx = drp7(u, config.dx, axis=-1)
        dvdy = drp7(v, config.dy, axis=-2)
        flux_x_p = config.rho0 * config.sound_speed**2 * dudx
        flux_y_p = config.rho0 * config.sound_speed**2 * dvdy
        flux_x_u = (1.0 / config.rho0) * dpdx
        flux_y_v = (1.0 / config.rho0) * dpdy
        time = rhs.current_time + stage_fraction * config.dt
        forcing = source * source_time(config, time)
        sx_aux_p = sigma_x * aux_x_p
        sx_aux_u = sigma_x * aux_x_u
        sx_aux_v = sigma_x * aux_x_v
        sy_aux_p = sigma_y * aux_y_p
        sy_aux_u = sigma_y * aux_y_u
        sy_aux_v = sigma_y * aux_y_v
        out = {
            "p": -flux_x_p - flux_y_p - sx_aux_p - sy_aux_p + forcing,
            "u": -flux_x_u - sx_aux_u - sy_aux_u,
            "v": -flux_y_v - sx_aux_v - sy_aux_v,
            "aux_x_p": -flux_x_p - sx_aux_p,
            "aux_x_u": -flux_x_u - sx_aux_u,
            "aux_x_v": -sx_aux_v,
            "aux_y_p": -flux_y_p - sy_aux_p,
            "aux_y_u": -sy_aux_u,
            "aux_y_v": -flux_y_v - sy_aux_v,
        }
        for name in out:
            out[name][solid] = 0.0
        return out

    rhs.current_time = 0.0  # type: ignore[attr-defined]
    for step in range(config.steps + 1):
        if step % config.save_every == 0:
            pressure = state["p"][config.interior].copy()
            saved_fields.append(pressure)
            np.save(frame_dir / f"pressure_step_{step:04d}.npy", pressure)
            solid_interior = solid[config.interior]
            limit = max(1.0e-8, 0.8 * max(1.0e-6, np.max(np.abs(pressure))))
            images.append(pressure_to_image(pressure, solid_interior, limit))

        rhs.current_time = step * config.dt  # type: ignore[attr-defined]
        state = lddrk_step(state, rhs, config.dt, stages=5)
        for field in state.values():
            fill_farfield_halo(field, config.na)
        state["u"][solid] = 0.0
        state["v"][solid] = 0.0

    np.save(output_dir / "pressure_timeseries.npy", np.asarray(saved_fields))
    gif_path = output_dir / "pressure_scattering.gif"
    images[0].save(
        gif_path,
        save_all=True,
        append_images=images[1:],
        duration=int(1000 / config.gif_fps),
        loop=0,
    )
    return gif_path


if __name__ == "__main__":
    out = ROOT / "output" / "acoustic_scattering_cpu"
    path = run_demo(DemoConfig(), out)
    print(path)
