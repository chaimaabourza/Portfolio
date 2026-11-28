#!/usr/bin/env python3
"""
FVM on a structured Cartesian grid to solve the hydrodynamic flow over a cylinder 
Unsteady Reynolds-Averaged Navier-Stokes Self Sustaining Turbulence (URANS SST) with Delayed Detached-Eddy Simulation (DDES)
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu


WORK = Path(tempfile.gettempdir()) / "hybrid_urans_les_2d"
WORK.mkdir(exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(WORK / ".matplotlib"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle


# SST-2003 constants. The blended quantities use F1.
BETA_STAR = 0.09
A1 = 0.31
KAPPA = 0.41
SIGMA_K1 = 0.85
SIGMA_K2 = 1.0
SIGMA_W1 = 0.5
SIGMA_W2 = 0.856
BETA1 = 0.075
BETA2 = 0.0828
GAMMA1 = 5.0 / 9.0
GAMMA2 = 0.44


@dataclass
class Grid:
    x: np.ndarray
    y: np.ndarray
    X: np.ndarray
    Y: np.ndarray
    dx: float
    dy: float
    solid: np.ndarray
    fluid: np.ndarray
    wall_distance: np.ndarray
    boundary_code: np.ndarray


@dataclass
class TurbulenceState:
    k: np.ndarray
    omega: np.ndarray
    nu_t: np.ndarray
    f1: np.ndarray
    f2: np.ndarray
    f_d: np.ndarray
    f_des: np.ndarray
    les_region: np.ndarray


class PressureSolver:

    def __init__(self, grid: Grid):
        self.grid = grid
        self.fluid_ids = -np.ones(grid.solid.shape, dtype=np.int32)
        self.fluid_ids[grid.fluid] = np.arange(
            np.count_nonzero(grid.fluid), dtype=np.int32
        )
        self.outlet = grid.fluid & np.isclose(grid.X, grid.x[-1])
        self.lu = splu(self._assemble_matrix().tocsc())

        # Extend pressure into the immersed solid only for centered gradients.
        _, nearest = distance_transform_edt(
            grid.solid, return_indices=True
        )
        self.nearest_y = nearest[0]
        self.nearest_x = nearest[1]

    def _assemble_matrix(self):
        rows: list[int] = []
        cols: list[int] = []
        values: list[float] = []
        idx = 1.0 / self.grid.dx**2
        idy = 1.0 / self.grid.dy**2
        ny, nx = self.grid.solid.shape

        for j, i in np.argwhere(self.grid.fluid):
            row = int(self.fluid_ids[j, i])
            if self.outlet[j, i]:
                rows.append(row)
                cols.append(row)
                values.append(1.0)
                continue

            diagonal = 0.0
            for jj, ii, coefficient in (
                (j, i - 1, idx),
                (j, i + 1, idx),
                (j - 1, i, idy),
                (j + 1, i, idy),
            ):
                if (
                    0 <= jj < ny
                    and 0 <= ii < nx
                    and self.grid.fluid[jj, ii]
                ):
                    rows.append(row)
                    cols.append(int(self.fluid_ids[jj, ii]))
                    values.append(coefficient)
                    diagonal -= coefficient

            rows.append(row)
            cols.append(row)
            values.append(diagonal)

        n_fluid = int(np.count_nonzero(self.grid.fluid))
        return coo_matrix(
            (values, (rows, cols)),
            shape=(n_fluid, n_fluid),
        )

    def solve(self, rhs: np.ndarray) -> np.ndarray:
        rhs_fluid = np.asarray(
            rhs[self.grid.fluid], dtype=np.float64
        )
        rhs_fluid[self.outlet[self.grid.fluid]] = 0.0
        pressure_fluid = self.lu.solve(rhs_fluid)

        pressure = np.zeros_like(rhs, dtype=np.float64)
        pressure[self.grid.fluid] = pressure_fluid
        pressure[self.grid.solid] = pressure[
            self.nearest_y[self.grid.solid],
            self.nearest_x[self.grid.solid],
        ]
        pressure -= np.mean(pressure[self.grid.fluid])
        return pressure


def build_grid(args: argparse.Namespace) -> Grid:
    diameter = args.diameter
    radius = 0.5 * diameter
    x = np.linspace(
        -args.upstream_d * diameter,
        args.downstream_d * diameter,
        args.nx,
    )
    y = np.linspace(
        -args.half_height_d * diameter,
        args.half_height_d * diameter,
        args.ny,
    )
    X, Y = np.meshgrid(x, y)
    solid = X**2 + Y**2 <= radius**2
    fluid = ~solid

    dx = float(x[1] - x[0])
    dy = float(y[1] - y[0])
    wall_distance = distance_transform_edt(
        fluid,
        sampling=(dy, dx),
    )
    wall_distance = np.maximum(
        wall_distance - 0.5 * min(dx, dy),
        0.5 * min(dx, dy),
    )
    wall_distance[solid] = 0.0

    boundary_code = np.zeros_like(solid, dtype=np.int16)
    boundary_code[:, 0] = 1
    boundary_code[:, -1] = 2
    boundary_code[0, :] = 3
    boundary_code[-1, :] = 4
    boundary_code[solid] = 5

    return Grid(
        x=x,
        y=y,
        X=X,
        Y=Y,
        dx=dx,
        dy=dy,
        solid=solid,
        fluid=fluid,
        wall_distance=wall_distance,
        boundary_code=boundary_code,
    )


def minmod3(a: np.ndarray, b: np.ndarray, c: np.ndarray):
    same_sign = (
        (np.sign(a) == np.sign(b))
        & (np.sign(b) == np.sign(c))
    )
    magnitude = np.minimum(
        np.abs(a), np.minimum(np.abs(b), np.abs(c))
    )
    return np.where(same_sign, np.sign(a) * magnitude, 0.0)


def limited_slopes(q: np.ndarray, theta: float = 1.5):
    slope_x = np.zeros_like(q)
    slope_y = np.zeros_like(q)
    slope_x[:, 1:-1] = minmod3(
        theta * (q[:, 1:-1] - q[:, :-2]),
        0.5 * (q[:, 2:] - q[:, :-2]),
        theta * (q[:, 2:] - q[:, 1:-1]),
    )
    slope_y[1:-1, :] = minmod3(
        theta * (q[1:-1, :] - q[:-2, :]),
        0.5 * (q[2:, :] - q[:-2, :]),
        theta * (q[2:, :] - q[1:-1, :]),
    )
    return slope_x, slope_y


def advective_divergence(
    q: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    grid: Grid,
    mass_u_face: np.ndarray | None = None,
    mass_v_face: np.ndarray | None = None,
) -> np.ndarray:
    
    ny, nx = q.shape
    slope_x, slope_y = limited_slopes(q)

    flux_x = np.zeros((ny, nx + 1), dtype=q.dtype)
    flux_y = np.zeros((ny + 1, nx), dtype=q.dtype)

    valid_x = grid.fluid[:, :-1] & grid.fluid[:, 1:]
    q_left = q[:, :-1] + 0.5 * slope_x[:, :-1]
    q_right = q[:, 1:] - 0.5 * slope_x[:, 1:]
    if mass_u_face is None:
        u_face = 0.5 * (u[:, :-1] + u[:, 1:])
    else:
        u_face = mass_u_face[:, 1:-1]
    flux_x[:, 1:-1] = np.where(
        valid_x,
        u_face * np.where(u_face >= 0.0, q_left, q_right),
        0.0,
    )

    valid_y = grid.fluid[:-1, :] & grid.fluid[1:, :]
    q_south = q[:-1, :] + 0.5 * slope_y[:-1, :]
    q_north = q[1:, :] - 0.5 * slope_y[1:, :]
    if mass_v_face is None:
        v_face = 0.5 * (v[:-1, :] + v[1:, :])
    else:
        v_face = mass_v_face[1:-1, :]
    flux_y[1:-1, :] = np.where(
        valid_y,
        v_face * np.where(v_face >= 0.0, q_south, q_north),
        0.0,
    )

    # Boundary values are stored at the boundary cell centers.
    if mass_u_face is None:
        flux_x[:, 0] = np.where(
            grid.fluid[:, 0], u[:, 0] * q[:, 0], 0.0
        )
        flux_x[:, -1] = np.where(
            grid.fluid[:, -1], u[:, -1] * q[:, -1], 0.0
        )
    else:
        flux_x[:, 0] = mass_u_face[:, 0] * q[:, 0]
        flux_x[:, -1] = mass_u_face[:, -1] * q[:, -1]
    if mass_v_face is None:
        flux_y[0, :] = np.where(
            grid.fluid[0, :], v[0, :] * q[0, :], 0.0
        )
        flux_y[-1, :] = np.where(
            grid.fluid[-1, :], v[-1, :] * q[-1, :], 0.0
        )
    else:
        flux_y[0, :] = mass_v_face[0, :] * q[0, :]
        flux_y[-1, :] = mass_v_face[-1, :] * q[-1, :]

    result = (
        (flux_x[:, 1:] - flux_x[:, :-1]) / grid.dx
        + (flux_y[1:, :] - flux_y[:-1, :]) / grid.dy
    )
    result[grid.solid] = 0.0
    return result


def variable_diffusion(
    q: np.ndarray,
    diffusivity: np.ndarray,
    grid: Grid,
    solid_value: float | np.ndarray | None = None,
) -> np.ndarray:
    ny, nx = q.shape
    flux_x = np.zeros((ny, nx + 1), dtype=q.dtype)
    flux_y = np.zeros((ny + 1, nx), dtype=q.dtype)

    valid_x = grid.fluid[:, :-1] & grid.fluid[:, 1:]
    gamma_x = 0.5 * (
        diffusivity[:, :-1] + diffusivity[:, 1:]
    )
    flux_x[:, 1:-1] = np.where(
        valid_x,
        gamma_x * (q[:, 1:] - q[:, :-1]) / grid.dx,
        0.0,
    )
    if solid_value is not None:
        if np.isscalar(solid_value):
            wall = np.full_like(q, float(solid_value))
        else:
            wall = np.asarray(solid_value)

        left_fluid = grid.fluid[:, :-1] & grid.solid[:, 1:]
        right_fluid = grid.solid[:, :-1] & grid.fluid[:, 1:]
        wall_flux_x = flux_x[:, 1:-1]
        wall_flux_x[left_fluid] = (
            diffusivity[:, :-1][left_fluid]
            * (
                wall[:, 1:][left_fluid]
                - q[:, :-1][left_fluid]
            )
            / (0.5 * grid.dx)
        )
        wall_flux_x[right_fluid] = (
            diffusivity[:, 1:][right_fluid]
            * (
                q[:, 1:][right_fluid]
                - wall[:, :-1][right_fluid]
            )
            / (0.5 * grid.dx)
        )

    valid_y = grid.fluid[:-1, :] & grid.fluid[1:, :]
    gamma_y = 0.5 * (
        diffusivity[:-1, :] + diffusivity[1:, :]
    )
    flux_y[1:-1, :] = np.where(
        valid_y,
        gamma_y * (q[1:, :] - q[:-1, :]) / grid.dy,
        0.0,
    )
    if solid_value is not None:
        south_fluid = grid.fluid[:-1, :] & grid.solid[1:, :]
        north_fluid = grid.solid[:-1, :] & grid.fluid[1:, :]
        wall_flux_y = flux_y[1:-1, :]
        wall_flux_y[south_fluid] = (
            diffusivity[:-1, :][south_fluid]
            * (
                wall[1:, :][south_fluid]
                - q[:-1, :][south_fluid]
            )
            / (0.5 * grid.dy)
        )
        wall_flux_y[north_fluid] = (
            diffusivity[1:, :][north_fluid]
            * (
                q[1:, :][north_fluid]
                - wall[:-1, :][north_fluid]
            )
            / (0.5 * grid.dy)
        )

    result = (
        (flux_x[:, 1:] - flux_x[:, :-1]) / grid.dx
        + (flux_y[1:, :] - flux_y[:-1, :]) / grid.dy
    )
    result[grid.solid] = 0.0
    return result


def gradient(q: np.ndarray, grid: Grid):
    q_e = np.empty_like(q)
    q_w = np.empty_like(q)
    q_n = np.empty_like(q)
    q_s = np.empty_like(q)

    q_e[:, :-1] = q[:, 1:]
    q_e[:, -1] = q[:, -1]
    q_w[:, 1:] = q[:, :-1]
    q_w[:, 0] = q[:, 0]
    q_n[:-1, :] = q[1:, :]
    q_n[-1, :] = q[-1, :]
    q_s[1:, :] = q[:-1, :]
    q_s[0, :] = q[0, :]

    q_e[grid.solid] = q[grid.solid]
    q_w[grid.solid] = q[grid.solid]
    q_n[grid.solid] = q[grid.solid]
    q_s[grid.solid] = q[grid.solid]
    return (
        (q_e - q_w) / (2.0 * grid.dx),
        (q_n - q_s) / (2.0 * grid.dy),
    )


def velocity_divergence(
    u: np.ndarray,
    v: np.ndarray,
    grid: Grid,
) -> np.ndarray:
    ny, nx = u.shape
    u_face = np.zeros((ny, nx + 1), dtype=u.dtype)
    v_face = np.zeros((ny + 1, nx), dtype=v.dtype)

    valid_x = grid.fluid[:, :-1] & grid.fluid[:, 1:]
    u_face[:, 1:-1] = np.where(
        valid_x,
        0.5 * (u[:, :-1] + u[:, 1:]),
        0.0,
    )
    valid_y = grid.fluid[:-1, :] & grid.fluid[1:, :]
    v_face[1:-1, :] = np.where(
        valid_y,
        0.5 * (v[:-1, :] + v[1:, :]),
        0.0,
    )

    u_face[:, 0] = np.where(
        grid.fluid[:, 0], u[:, 0], 0.0
    )
    u_face[:, -1] = np.where(
        grid.fluid[:, -1], u[:, -1], 0.0
    )
    v_face[0, :] = np.where(
        grid.fluid[0, :], v[0, :], 0.0
    )
    v_face[-1, :] = np.where(
        grid.fluid[-1, :], v[-1, :], 0.0
    )

    result = (
        (u_face[:, 1:] - u_face[:, :-1]) / grid.dx
        + (v_face[1:, :] - v_face[:-1, :]) / grid.dy
    )
    result[grid.solid] = 0.0
    return result


def velocity_faces(
    u: np.ndarray,
    v: np.ndarray,
    grid: Grid,
):
    """ Interpolate cell velocities to mass-flux faces."""
    ny, nx = u.shape
    u_face = np.zeros((ny, nx + 1), dtype=u.dtype)
    v_face = np.zeros((ny + 1, nx), dtype=v.dtype)

    valid_x = grid.fluid[:, :-1] & grid.fluid[:, 1:]
    u_face[:, 1:-1] = np.where(
        valid_x,
        0.5 * (u[:, :-1] + u[:, 1:]),
        0.0,
    )
    valid_y = grid.fluid[:-1, :] & grid.fluid[1:, :]
    v_face[1:-1, :] = np.where(
        valid_y,
        0.5 * (v[:-1, :] + v[1:, :]),
        0.0,
    )

    u_face[:, 0] = np.where(
        grid.fluid[:, 0], u[:, 0], 0.0
    )
    u_face[:, -1] = np.where(
        grid.fluid[:, -1], u[:, -1], 0.0
    )
    v_face[0, :] = np.where(
        grid.fluid[0, :], v[0, :], 0.0
    )
    v_face[-1, :] = np.where(
        grid.fluid[-1, :], v[-1, :], 0.0
    )
    return u_face, v_face


def face_divergence(
    u_face: np.ndarray,
    v_face: np.ndarray,
    grid: Grid,
):
    result = (
        (u_face[:, 1:] - u_face[:, :-1]) / grid.dx
        + (v_face[1:, :] - v_face[:-1, :]) / grid.dy
    )
    result[grid.solid] = 0.0
    return result


def project_velocity(
    u_star: np.ndarray,
    v_star: np.ndarray,
    pressure_solver: PressureSolver,
    grid: Grid,
    args: argparse.Namespace,
    dt: float,
):
    u_work = u_star.copy()
    v_work = v_star.copy()
    pressure = np.zeros_like(u_star)
    corrected_divergence = np.zeros_like(u_star)
    u_face = None
    v_face = None

    for _ in range(args.pressure_correctors):
        u_face, v_face = velocity_faces(
            u_work, v_work, grid
        )
        divergence = face_divergence(
            u_face, v_face, grid
        )
        rhs = args.rho / dt * divergence
        rhs[grid.solid] = 0.0
        p_correction = pressure_solver.solve(rhs)
        pressure += p_correction

        valid_x = grid.fluid[:, :-1] & grid.fluid[:, 1:]
        u_face[:, 1:-1] -= np.where(
            valid_x,
            dt
            / args.rho
            * (
                p_correction[:, 1:]
                - p_correction[:, :-1]
            )
            / grid.dx,
            0.0,
        )
        valid_y = grid.fluid[:-1, :] & grid.fluid[1:, :]
        v_face[1:-1, :] -= np.where(
            valid_y,
            dt
            / args.rho
            * (
                p_correction[1:, :]
                - p_correction[:-1, :]
            )
            / grid.dy,
            0.0,
        )

        corrected_divergence = face_divergence(
            u_face, v_face, grid
        )

        # Correct cell-centered momentum variables without reconstructing
        # them by face averaging. Face averaging here would apply a strong
        # low-pass filter every step and suppress the global shedding mode.
        dp_dx, dp_dy = pressure_gradient(
            p_correction, grid
        )
        u_work -= dt * dp_dx / args.rho
        v_work -= dt * dp_dy / args.rho
        apply_velocity_bc(
            u_work, v_work, grid, args.speed
        )

    return (
        u_work,
        v_work,
        pressure,
        corrected_divergence,
        u_face,
        v_face,
    )


def pressure_gradient(p: np.ndarray, grid: Grid):
    return gradient(p, grid)


def vorticity(u: np.ndarray, v: np.ndarray, grid: Grid):
    _, du_dy = gradient(u, grid)
    dv_dx, _ = gradient(v, grid)
    omega_z = dv_dx - du_dy
    omega_z[grid.solid] = 0.0
    return omega_z


def strain_invariant(
    u: np.ndarray,
    v: np.ndarray,
    grid: Grid,
):
    du_dx, du_dy = gradient(u, grid)
    dv_dx, dv_dy = gradient(v, grid)
    s2 = (
        2.0 * du_dx**2
        + 2.0 * dv_dy**2
        + (du_dy + dv_dx) ** 2
    )
    s = np.sqrt(np.maximum(s2, 0.0))
    s[grid.solid] = 0.0
    return s, s2


def turbulence_inlet(args: argparse.Namespace):
    intensity = args.turbulence_intensity
    length_scale = args.turbulence_length_d * args.diameter
    k_in = 1.5 * (args.speed * intensity) ** 2
    omega_in = np.sqrt(k_in) / (
        0.09**0.25 * max(length_scale, 1.0e-12)
    )
    return max(k_in, args.k_floor), max(
        omega_in, args.omega_floor
    )


def apply_velocity_bc(
    u: np.ndarray,
    v: np.ndarray,
    grid: Grid,
    inlet: float,
):
    u[:, 0] = inlet
    v[:, 0] = 0.0
    u[:, -1] = u[:, -2]
    v[:, -1] = v[:, -2]
    u[0, :] = inlet
    v[0, :] = 0.0
    u[-1, :] = inlet
    v[-1, :] = 0.0
    u[grid.solid] = 0.0
    v[grid.solid] = 0.0


def apply_turbulence_bc(
    k: np.ndarray,
    omega: np.ndarray,
    grid: Grid,
    args: argparse.Namespace,
):
    k_in, omega_in = turbulence_inlet(args)
    k[:, 0] = k_in
    omega[:, 0] = omega_in
    k[0, :] = k_in
    omega[0, :] = omega_in
    k[-1, :] = k_in
    omega[-1, :] = omega_in
    k[:, -1] = k[:, -2]
    omega[:, -1] = omega[:, -2]

    wall_omega = (
        args.omega_wall_factor
        * 6.0
        * args.mu
        / args.rho
        / (
            BETA1
            * (0.5 * min(grid.dx, grid.dy)) ** 2
        )
    )
    k[grid.solid] = 0.0
    omega[grid.solid] = wall_omega
    k[grid.fluid] = np.maximum(
        k[grid.fluid], args.k_floor
    )
    omega[grid.fluid] = np.maximum(
        omega[grid.fluid], args.omega_floor
    )


def compute_sst_ddes(
    u: np.ndarray,
    v: np.ndarray,
    k: np.ndarray,
    omega: np.ndarray,
    grid: Grid,
    args: argparse.Namespace,
    force_rans: bool,
) -> TurbulenceState:
    nu = args.mu / args.rho
    k_safe = np.maximum(k, args.k_floor)
    omega_safe = np.maximum(omega, args.omega_floor)
    d = np.maximum(
        grid.wall_distance, 0.5 * min(grid.dx, grid.dy)
    )

    dk_dx, dk_dy = gradient(k_safe, grid)
    dw_dx, dw_dy = gradient(omega_safe, grid)
    grad_dot = dk_dx * dw_dx + dk_dy * dw_dy
    cd_kw = np.maximum(
        2.0
        * SIGMA_W2
        * grad_dot
        / omega_safe,
        1.0e-10,
    )

    arg1 = np.minimum(
        np.maximum(
            np.sqrt(k_safe)
            / (BETA_STAR * omega_safe * d),
            500.0 * nu / (d**2 * omega_safe),
        ),
        4.0
        * SIGMA_W2
        * k_safe
        / (cd_kw * d**2),
    )
    f1 = np.tanh(np.minimum(arg1, 50.0) ** 4)

    arg2 = np.maximum(
        2.0
        * np.sqrt(k_safe)
        / (BETA_STAR * omega_safe * d),
        500.0 * nu / (d**2 * omega_safe),
    )
    f2 = np.tanh(np.minimum(arg2, 50.0) ** 2)

    s, _ = strain_invariant(u, v, grid)
    nu_t_rans = A1 * k_safe / np.maximum(
        A1 * omega_safe,
        s * f2,
    )
    nu_t_rans = np.clip(
        nu_t_rans,
        0.0,
        args.max_nut_ratio * nu,
    )
    nu_t_rans[grid.solid] = 0.0

    l_rans = np.sqrt(k_safe) / (
        BETA_STAR * omega_safe
    )
    delta = args.grid_length_factor * max(
        grid.dx, grid.dy
    )
    l_les = args.c_des * delta

    # Delayed-DES shielding. Large r_d in attached wall layers drives f_d to
    # zero, preserving RANS. Detached regions allow f_d toward one.
    r_d = (nu + nu_t_rans) / np.maximum(
        KAPPA**2 * d**2 * s,
        1.0e-20,
    )
    f_d = 1.0 - np.tanh((8.0 * r_d) ** 3)
    if force_rans:
        f_d[:] = 0.0
    f_d[grid.solid] = 0.0

    l_ddes = l_rans - f_d * np.maximum(
        l_rans - l_les, 0.0
    )
    l_ddes = np.maximum(l_ddes, 1.0e-12)
    f_des = np.maximum(l_rans / l_ddes, 1.0)
    f_des = np.minimum(f_des, args.max_des_factor)
    f_des[grid.solid] = 1.0

    # In LES mode the increased k destruction lowers the modeled viscosity.
    nu_t = nu_t_rans / f_des
    nu_t = np.clip(
        nu_t,
        0.0,
        args.max_nut_ratio * nu,
    )
    nu_t[grid.solid] = 0.0

    les_region = (
        (f_d > 0.5)
        & (l_rans > l_les)
        & (
            s
            > args.les_shear_threshold
            * args.speed
            / args.diameter
        )
        & grid.fluid
    )
    return TurbulenceState(
        k=k_safe,
        omega=omega_safe,
        nu_t=nu_t,
        f1=f1,
        f2=f2,
        f_d=f_d,
        f_des=f_des,
        les_region=les_region,
    )


def update_turbulence(
    u: np.ndarray,
    v: np.ndarray,
    state: TurbulenceState,
    grid: Grid,
    args: argparse.Namespace,
    dt: float,
    mass_u_face: np.ndarray,
    mass_v_face: np.ndarray,
):
    k = state.k.copy()
    omega = state.omega.copy()
    nu = args.mu / args.rho
    s, s2 = strain_invariant(u, v, grid)

    sigma_k = (
        state.f1 * SIGMA_K1
        + (1.0 - state.f1) * SIGMA_K2
    )
    sigma_w = (
        state.f1 * SIGMA_W1
        + (1.0 - state.f1) * SIGMA_W2
    )
    beta = (
        state.f1 * BETA1
        + (1.0 - state.f1) * BETA2
    )
    gamma = (
        state.f1 * GAMMA1
        + (1.0 - state.f1) * GAMMA2
    )

    production_raw = state.nu_t * s2
    production = np.minimum(
        production_raw,
        10.0 * BETA_STAR * k * omega,
    )

    adv_k = advective_divergence(
        k,
        u,
        v,
        grid,
        mass_u_face,
        mass_v_face,
    )
    diff_k = variable_diffusion(
        k,
        nu + sigma_k * state.nu_t,
        grid,
        solid_value=0.0,
    )

    dk_dx, dk_dy = gradient(k, grid)
    dw_dx, dw_dy = gradient(omega, grid)
    cross_diffusion = (
        2.0
        * (1.0 - state.f1)
        * SIGMA_W2
        * (dk_dx * dw_dx + dk_dy * dw_dy)
        / np.maximum(omega, args.omega_floor)
    )
    adv_w = advective_divergence(
        omega,
        u,
        v,
        grid,
        mass_u_face,
        mass_v_face,
    )
    diff_w = variable_diffusion(
        omega,
        nu + sigma_w * state.nu_t,
        grid,
        # The explicit wall-omega flux is intentionally deferred until an
        # implicit turbulence solve is added. The wall value is still imposed
        # inside the solid and enters SST blending through wall distance.
        solid_value=None,
    )

    k_in, omega_in = turbulence_inlet(args)
    sustain_k = (
        args.sustain_turbulence
        * BETA_STAR
        * omega_in
        * k_in
    )
    sustain_w = (
        args.sustain_turbulence
        * beta
        * omega_in**2
    )

    k_numerator = k + dt * (
        -adv_k + diff_k + production + sustain_k
    )
    k_new = k_numerator / (
        1.0
        + dt
        * BETA_STAR
        * omega
        * state.f_des
    )

    omega_production = (
        gamma
        * production
        / np.maximum(state.nu_t, args.nut_floor)
    )
    omega_numerator = omega + dt * (
        -adv_w
        + diff_w
        + omega_production
        + cross_diffusion
        + sustain_w
    )
    omega_new = omega_numerator / (
        1.0 + dt * beta * omega
    )

    k_new = np.nan_to_num(
        k_new,
        nan=args.k_floor,
        posinf=args.k_ceiling,
        neginf=args.k_floor,
    )
    omega_new = np.nan_to_num(
        omega_new,
        nan=args.omega_floor,
        posinf=args.omega_ceiling,
        neginf=args.omega_floor,
    )
    k_new = np.clip(
        k_new, args.k_floor, args.k_ceiling
    )
    omega_new = np.clip(
        omega_new,
        args.omega_floor,
        args.omega_ceiling,
    )
    apply_turbulence_bc(
        k_new, omega_new, grid, args
    )
    return k_new, omega_new


def initialize_fields(
    grid: Grid,
    args: argparse.Namespace,
):
    u = args.speed * np.ones_like(grid.X)
    v = np.zeros_like(grid.X)
    p = np.zeros_like(grid.X)
    k_in, omega_in = turbulence_inlet(args)
    k = np.full_like(grid.X, k_in)
    omega = np.full_like(grid.X, omega_in)

    # A tiny random disturbance is added initially. The principal
    # symmetry-breaking impulse is applied once, when DDES activates, so it
    # is not erased by the preceding RANS startup.
    rng = np.random.default_rng(args.seed)
    wake = (
        (grid.X > 0.5 * args.diameter)
        & (grid.X < 3.0 * args.diameter)
        & (np.abs(grid.Y) < 1.5 * args.diameter)
        & grid.fluid
    )
    envelope = np.exp(
        -(
            (grid.X - 1.5 * args.diameter)
            / args.diameter
        )
        ** 2
        - (grid.Y / args.diameter) ** 2
    )
    v[wake] = (
        args.initial_perturbation
        * args.speed
        * envelope[wake]
        * rng.standard_normal(np.count_nonzero(wake))
    )

    apply_velocity_bc(u, v, grid, args.speed)
    apply_turbulence_bc(k, omega, grid, args)
    return u, v, p, k, omega


def inject_symmetry_breaking_impulse(
    u: np.ndarray,
    v: np.ndarray,
    grid: Grid,
    args: argparse.Namespace,
):

    rng = np.random.default_rng(args.seed + 104729)
    wake = (
        (grid.X > 0.45 * args.diameter)
        & (grid.X < 2.5 * args.diameter)
        & (np.abs(grid.Y) < 1.25 * args.diameter)
        & grid.fluid
    )
    x_center = 1.15 * args.diameter
    y_center = 0.22 * args.diameter
    envelope = np.exp(
        -(
            (grid.X - x_center)
            / (0.85 * args.diameter)
        )
        ** 2
        - (
            (grid.Y - y_center)
            / (0.75 * args.diameter)
        )
        ** 2
    )
    random_component = rng.standard_normal(
        np.count_nonzero(wake)
    )
    v[wake] += (
        args.perturbation
        * args.speed
        * envelope[wake]
        * (1.0 + args.noise_fraction * random_component)
    )

    # A smaller streamwise perturbation prevents a purely transverse impulse
    # from projecting back onto a nearly mirror-symmetric velocity field.
    u[wake] += (
        0.25
        * args.perturbation
        * args.speed
        * envelope[wake]
        * random_component
    )
    apply_velocity_bc(u, v, grid, args.speed)


def choose_time_step(
    u: np.ndarray,
    v: np.ndarray,
    nu_t: np.ndarray,
    grid: Grid,
    args: argparse.Namespace,
):
    speed = np.hypot(u, v)
    max_speed = max(
        float(np.max(speed[grid.fluid])),
        1.0e-12,
    )
    dt_adv = args.cfl * min(grid.dx, grid.dy) / max_speed
    max_diffusivity = max(
        float(
            np.max(
                (
                    args.mu / args.rho
                    + nu_t
                )[grid.fluid]
            )
        ),
        args.mu / args.rho,
    )
    dt_diff = (
        args.diffusion_cfl
        * min(grid.dx, grid.dy) ** 2
        / max_diffusivity
    )
    return min(dt_adv, dt_diff, args.max_dt)


def pressure_force_coefficients(
    p: np.ndarray,
    grid: Grid,
    args: argparse.Namespace,
):

    force_x = 0.0
    force_y = 0.0

    fluid_left = grid.fluid[:, :-1] & grid.solid[:, 1:]
    force_x += float(
        np.sum(p[:, :-1][fluid_left]) * grid.dy
    )
    fluid_right = grid.solid[:, :-1] & grid.fluid[:, 1:]
    force_x -= float(
        np.sum(p[:, 1:][fluid_right]) * grid.dy
    )

    fluid_south = grid.fluid[:-1, :] & grid.solid[1:, :]
    force_y += float(
        np.sum(p[:-1, :][fluid_south]) * grid.dx
    )
    fluid_north = grid.solid[:-1, :] & grid.fluid[1:, :]
    force_y -= float(
        np.sum(p[1:, :][fluid_north]) * grid.dx
    )

    reference_force = (
        0.5
        * args.rho
        * args.speed**2
        * args.diameter
    )
    return (
        force_x / reference_force,
        force_y / reference_force,
    )


def simulate(grid: Grid, args: argparse.Namespace):
    u, v, p, k, omega = initialize_fields(grid, args)
    mass_u_face, mass_v_face = velocity_faces(
        u, v, grid
    )
    pressure_solver = PressureSolver(grid)

    target_t_star = np.linspace(
        0.0, args.duration_star, args.snapshots
    )
    shape = (
        args.snapshots,
        grid.X.size,
    )
    output = {
        name: np.empty(shape, dtype=np.float32)
        for name in (
            "u",
            "v",
            "p",
            "k",
            "omega",
            "nu_t",
            "f_d",
            "f_des",
            "les_region",
            "vorticity",
        )
    }
    output["time"] = np.empty(
        args.snapshots, dtype=np.float64
    )
    output["time_star"] = np.empty(
        args.snapshots, dtype=np.float64
    )

    history: list[dict[str, float]] = []
    signals = {
        "time_star": [],
        "cd_pressure": [],
        "cl_pressure": [],
        "wake_probe_v_over_u": [],
    }
    probe_distance = (
        (grid.X - args.probe_x_d * args.diameter) ** 2
        + (grid.Y - args.probe_y_d * args.diameter) ** 2
    )
    probe_distance[grid.solid] = np.inf
    probe_j, probe_i = np.unravel_index(
        np.argmin(probe_distance),
        grid.solid.shape,
    )

    def capture(
        index: int,
        time: float,
        t_star: float,
        turbulence: TurbulenceState,
    ):
        fields = {
            "u": u,
            "v": v,
            "p": p,
            "k": k,
            "omega": omega,
            "nu_t": turbulence.nu_t,
            "f_d": turbulence.f_d,
            "f_des": turbulence.f_des,
            "les_region": turbulence.les_region.astype(float),
            "vorticity": vorticity(u, v, grid),
        }
        output["time"][index] = time
        output["time_star"][index] = t_star
        for name, field in fields.items():
            output[name][index] = field.ravel()

    turbulence = compute_sst_ddes(
        u,
        v,
        k,
        omega,
        grid,
        args,
        force_rans=(args.model == "urans"),
    )
    capture(0, 0.0, 0.0, turbulence)
    print("snapshot 1/{:d}: t*=0".format(args.snapshots))

    time = 0.0
    t_star = 0.0
    step = 0
    next_snapshot = 1
    hybrid_impulse_applied = False

    while t_star < args.duration_star - 1.0e-12:
        remaining_star = args.duration_star - t_star
        if remaining_star <= 1.0e-8:
            # Avoid a duplicate terminal solve with an extremely small dt.
            # The pressure correction scales as 1/dt, so a roundoff-sized
            # final step creates a meaningless force-coefficient spike.
            t_star = args.duration_star
            break
        force_rans = (
            args.model == "urans"
            or t_star < args.rans_start_star
        )
        if (
            t_star >= args.impulse_star
            and (not hybrid_impulse_applied)
        ):
            inject_symmetry_breaking_impulse(
                u, v, grid, args
            )
            hybrid_impulse_applied = True
            print(
                "applied non-mirrored wake impulse at "
                f"t*={t_star:.4f}"
            )
        turbulence = compute_sst_ddes(
            u,
            v,
            k,
            omega,
            grid,
            args,
            force_rans=force_rans,
        )
        dt = choose_time_step(
            u, v, turbulence.nu_t, grid, args
        )
        dt_final = (
            args.duration_star - t_star
        ) * args.diameter / args.speed
        dt = min(
            dt,
            dt_final,
        )

        nu_eff = args.mu / args.rho + turbulence.nu_t
        conv_u = advective_divergence(
            u,
            u,
            v,
            grid,
            mass_u_face,
            mass_v_face,
        )
        conv_v = advective_divergence(
            v,
            u,
            v,
            grid,
            mass_u_face,
            mass_v_face,
        )
        diff_u = variable_diffusion(
            u, nu_eff, grid, solid_value=0.0
        )
        diff_v = variable_diffusion(
            v, nu_eff, grid, solid_value=0.0
        )

        u_star = u + dt * (-conv_u + diff_u)
        v_star = v + dt * (-conv_v + diff_v)
        apply_velocity_bc(
            u_star, v_star, grid, args.speed
        )

        (
            u,
            v,
            p,
            projection_divergence,
            mass_u_face,
            mass_v_face,
        ) = project_velocity(
            u_star,
            v_star,
            pressure_solver,
            grid,
            args,
            dt,
        )

        # Two turbulence substeps reduce explicit source/diffusion stiffness.
        sub_dt = 0.5 * dt
        for _ in range(2):
            turbulence = compute_sst_ddes(
                u,
                v,
                k,
                omega,
                grid,
                args,
                force_rans=force_rans,
            )
            k, omega = update_turbulence(
                u,
                v,
                turbulence,
                grid,
                args,
                sub_dt,
                mass_u_face,
                mass_v_face,
            )

        time += dt
        t_star = args.speed * time / args.diameter
        step += 1

        cd_pressure, cl_pressure = (
            pressure_force_coefficients(
                p, grid, args
            )
        )
        signals["time_star"].append(float(t_star))
        signals["cd_pressure"].append(cd_pressure)
        signals["cl_pressure"].append(cl_pressure)
        signals["wake_probe_v_over_u"].append(
            float(v[probe_j, probe_i] / args.speed)
        )

        if not all(
            np.all(np.isfinite(field))
            for field in (u, v, p, k, omega)
        ):
            raise FloatingPointError(
                f"NaN/Inf at step={step}, t*={t_star:.6g}"
            )

        if step % args.log_every == 0:
            outlet_column = np.isclose(
                grid.X, grid.x[-1]
            )
            divergence_monitor = (
                grid.fluid & (~outlet_column)
            )
            max_div_star = (
                float(
                    np.max(
                        np.abs(
                            projection_divergence[
                                divergence_monitor
                            ]
                        )
                    )
                )
                * args.diameter
                / args.speed
            )
            wake_mask = (
                grid.fluid
                & (grid.X > 0.5 * args.diameter)
            )
            record = {
                "step": float(step),
                "time_star": float(t_star),
                "dt": float(dt),
                "max_divergence_star": max_div_star,
                "max_speed_ratio": float(
                    np.max(
                        np.hypot(u, v)[grid.fluid]
                    )
                    / args.speed
                ),
                "max_nut_ratio": float(
                    np.max(
                        turbulence.nu_t[grid.fluid]
                    )
                    / (args.mu / args.rho)
                ),
                "les_fraction": float(
                    np.mean(
                        turbulence.les_region[
                            grid.fluid
                        ]
                    )
                ),
                "wake_v_rms_ratio": float(
                    np.sqrt(
                        np.mean(v[wake_mask] ** 2)
                    )
                    / args.speed
                ),
                "cd_pressure": cd_pressure,
                "cl_pressure": cl_pressure,
            }
            history.append(record)
            print(
                "step={step:7d} t*={tstar:8.4f} "
                "dt={dt:.3e} div*={div:.3e} "
                "nut/nu={nut:.2f} LES={les:.3f} "
                "wake-vrms/U={vrms:.3e} "
                "Cd_p={cd:.3f} Cl_p={cl:.3f}".format(
                    step=step,
                    tstar=t_star,
                    dt=dt,
                    div=max_div_star,
                    nut=record["max_nut_ratio"],
                    les=record["les_fraction"],
                    vrms=record["wake_v_rms_ratio"],
                    cd=cd_pressure,
                    cl=cl_pressure,
                )
            )

        if (
            next_snapshot < args.snapshots
            and t_star
            >= target_t_star[next_snapshot] - 1.0e-10
        ):
            turbulence = compute_sst_ddes(
                u,
                v,
                k,
                omega,
                grid,
                args,
                force_rans=force_rans,
            )
            capture(
                next_snapshot,
                time,
                t_star,
                turbulence,
            )
            print(
                "snapshot {}/{}: t*={:.4f}, step={}".format(
                    next_snapshot + 1,
                    args.snapshots,
                    t_star,
                    step,
                )
            )
            next_snapshot += 1

    return output, history, signals


def save_results(
    path: Path,
    grid: Grid,
    output: dict[str, np.ndarray],
    signals: dict[str, list[float]],
    args: argparse.Namespace,
):
    np.savez_compressed(
        path,
        x=grid.X.ravel().astype(np.float32),
        y=grid.Y.ravel().astype(np.float32),
        x_axis=grid.x.astype(np.float32),
        y_axis=grid.y.astype(np.float32),
        grid_shape=np.asarray(
            grid.solid.shape, dtype=np.int32
        ),
        solid_mask=grid.solid.ravel(),
        boundary_code=grid.boundary_code.ravel(),
        wall_distance=grid.wall_distance.ravel().astype(
            np.float32
        ),
        time=output["time"].astype(np.float32),
        time_star=output["time_star"].astype(np.float32),
        u=output["u"],
        v=output["v"],
        p=output["p"],
        k=output["k"],
        omega=output["omega"],
        nu_t=output["nu_t"],
        f_d=output["f_d"],
        f_des=output["f_des"],
        les_region=output["les_region"].astype(np.uint8),
        vorticity=output["vorticity"],
        diameter=np.float32(args.diameter),
        speed=np.float32(args.speed),
        rho=np.float32(args.rho),
        mu=np.float32(args.mu),
        reynolds=np.float32(
            args.rho
            * args.speed
            * args.diameter
            / args.mu
        ),
        dx=np.float32(grid.dx),
        dy=np.float32(grid.dy),
        turbulence_model=np.asarray(
            f"SST-{args.model.upper()}-educational"
        ),
        diagnostic_time_star=np.asarray(
            signals["time_star"], dtype=np.float32
        ),
        cd_pressure=np.asarray(
            signals["cd_pressure"], dtype=np.float32
        ),
        cl_pressure=np.asarray(
            signals["cl_pressure"], dtype=np.float32
        ),
        wake_probe_v_over_u=np.asarray(
            signals["wake_probe_v_over_u"],
            dtype=np.float32,
        ),
        wake_probe_x_d=np.float32(args.probe_x_d),
        wake_probe_y_d=np.float32(args.probe_y_d),
    )


def save_metadata(
    path: Path,
    grid: Grid,
    output: dict[str, np.ndarray],
    history: list[dict[str, float]],
    signals: dict[str, list[float]],
    args: argparse.Namespace,
):
    metadata = {
        "description": (
            f"Educational 2-D finite-volume SST-{args.model.upper()} "
            "flow past a circular cylinder"
        ),
        "warning": (
            "2-D hybrid RANS/LES cannot represent the "
            "three-dimensional turbulent cascade and is not "
            "a final scour-validation model."
        ),
        "speed_m_per_s": args.speed,
        "diameter_m": args.diameter,
        "rho_kg_per_m3": args.rho,
        "mu_pa_s": args.mu,
        "reynolds": (
            args.rho
            * args.speed
            * args.diameter
            / args.mu
        ),
        "grid_nx_ny": [args.nx, args.ny],
        "dx_m": grid.dx,
        "dy_m": grid.dy,
        "cells_per_diameter": (
            args.diameter / max(grid.dx, grid.dy)
        ),
        "duration_star": float(output["time_star"][-1]),
        "rans_start_star": args.rans_start_star,
        "model": args.model,
        "impulse_star": args.impulse_star,
        "turbulence_intensity": args.turbulence_intensity,
        "turbulence_length_d": args.turbulence_length_d,
        "c_des": args.c_des,
        "convection": "MUSCL minmod finite-volume",
        "diffusion": (
            "conservative variable-coefficient scalar operator"
        ),
        "pressure": "sparse projection Poisson solve",
        "history": history,
        "diagnostic_samples": len(signals["time_star"]),
        "wake_probe_x_over_d": args.probe_x_d,
        "wake_probe_y_over_d": args.probe_y_d,
    }
    path.write_text(json.dumps(metadata, indent=2))


def plot_preview(
    path: Path,
    grid: Grid,
    output: dict[str, np.ndarray],
    args: argparse.Namespace,
):
    shape = grid.solid.shape
    fields = {
        "u/U": output["u"][-1].reshape(shape) / args.speed,
        "v/U": output["v"][-1].reshape(shape) / args.speed,
        "vorticity D/U": (
            output["vorticity"][-1].reshape(shape)
            * args.diameter
            / args.speed
        ),
        "nu_t/nu": (
            output["nu_t"][-1].reshape(shape)
            / (args.mu / args.rho)
        ),
        "DDES shielding f_d": output["f_d"][-1].reshape(shape),
        "LES region": output["les_region"][-1].reshape(shape),
    }
    for field in fields.values():
        field[grid.solid] = np.nan

    extent = [
        grid.x[0] / args.diameter,
        grid.x[-1] / args.diameter,
        grid.y[0] / args.diameter,
        grid.y[-1] / args.diameter,
    ]
    settings = [
        ("u/U", "turbo", -0.6, 1.6),
        ("v/U", "coolwarm", -0.8, 0.8),
        ("vorticity D/U", "coolwarm", -8.0, 8.0),
        (
            "nu_t/nu",
            "magma",
            0.0,
            max(
                1.0,
                float(
                    np.nanpercentile(
                        fields["nu_t/nu"], 99.0
                    )
                ),
            ),
        ),
        ("DDES shielding f_d", "viridis", 0.0, 1.0),
        ("LES region", "binary", 0.0, 1.0),
    ]

    fig, axes = plt.subplots(
        3,
        2,
        figsize=(14, 10),
        constrained_layout=True,
    )
    for ax, (name, cmap, vmin, vmax) in zip(
        axes.ravel(), settings
    ):
        image = ax.imshow(
            fields[name],
            origin="lower",
            extent=extent,
            aspect="equal",
            interpolation="nearest",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
        )
        ax.add_patch(
            Circle(
                (0.0, 0.0),
                0.5,
                facecolor="black",
                edgecolor="white",
                linewidth=0.8,
            )
        )
        ax.set_title(name)
        ax.set_xlabel("x / D")
        ax.set_ylabel("y / D")
        fig.colorbar(image, ax=ax)

    reynolds = (
        args.rho
        * args.speed
        * args.diameter
        / args.mu
    )
    fig.suptitle(
        f"2-D educational SST-{args.model.upper()}, "
        f"Re={reynolds:.0f}, "
        f"t*={output['time_star'][-1]:.2f}"
    )
    fig.savefig(path, dpi=args.dpi)
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("urans", "ddes"),
        default="urans",
        help=(
            "pure transient SST-URANS or the experimental SST-DDES mode"
        ),
    )
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--diameter", type=float, default=0.0186)
    parser.add_argument("--rho", type=float, default=998.2)
    parser.add_argument("--mu", type=float, default=1.003e-3)

    parser.add_argument("--upstream-d", type=float, default=4.0)
    parser.add_argument("--downstream-d", type=float, default=12.0)
    parser.add_argument("--half-height-d", type=float, default=5.0)
    parser.add_argument("--nx", type=int, default=400)
    parser.add_argument("--ny", type=int, default=256)

    parser.add_argument("--duration-star", type=float, default=100.0)
    parser.add_argument("--rans-start-star", type=float, default=15.0)
    parser.add_argument(
        "--impulse-star",
        type=float,
        default=1.0,
        help="nondimensional time for the one-time asymmetric wake seed",
    )
    parser.add_argument("--snapshots", type=int, default=51)
    parser.add_argument("--cfl", type=float, default=0.45)
    parser.add_argument("--diffusion-cfl", type=float, default=0.20)
    parser.add_argument("--max-dt", type=float, default=1.0e-3)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument(
        "--pressure-correctors", type=int, default=3
    )

    parser.add_argument(
        "--turbulence-intensity", type=float, default=0.02
    )
    parser.add_argument(
        "--turbulence-length-d", type=float, default=0.07
    )
    parser.add_argument(
        "--initial-perturbation", type=float, default=1.0e-4
    )
    parser.add_argument(
        "--perturbation", type=float, default=0.03
    )
    parser.add_argument(
        "--noise-fraction", type=float, default=0.25
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--c-des", type=float, default=0.65)
    parser.add_argument(
        "--grid-length-factor", type=float, default=1.0
    )
    parser.add_argument(
        "--les-shear-threshold", type=float, default=0.02
    )
    parser.add_argument(
        "--max-des-factor", type=float, default=100.0
    )
    parser.add_argument(
        "--max-nut-ratio", type=float, default=1000.0
    )
    parser.add_argument(
        "--omega-wall-factor", type=float, default=10.0
    )
    parser.add_argument(
        "--sustain-turbulence", type=float, default=1.0
    )

    parser.add_argument("--k-floor", type=float, default=1.0e-12)
    parser.add_argument("--k-ceiling", type=float, default=10.0)
    parser.add_argument(
        "--omega-floor", type=float, default=1.0e-6
    )
    parser.add_argument(
        "--omega-ceiling", type=float, default=1.0e8
    )
    parser.add_argument("--nut-floor", type=float, default=1.0e-12)
    parser.add_argument("--probe-x-d", type=float, default=2.0)
    parser.add_argument("--probe-y-d", type=float, default=0.5)

    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument(
        "--output-prefix",
        type=Path,
        default=Path("hybrid_cylinder_2d"),
    )
    args = parser.parse_args()

    if args.speed <= 0.0:
        parser.error("--speed must be positive")
    if args.nx < 32 or args.ny < 24:
        parser.error("grid is too small")
    if args.snapshots < 2:
        parser.error("--snapshots must be at least 2")
    if args.duration_star <= 0.0:
        parser.error("--duration-star must be positive")
    if args.rans_start_star < 0.0:
        parser.error("--rans-start-star cannot be negative")
    if args.impulse_star < 0.0:
        parser.error("--impulse-star cannot be negative")
    if args.pressure_correctors < 1:
        parser.error("--pressure-correctors must be positive")
    return args


def main():
    args = parse_args()
    args.output_prefix.parent.mkdir(
        parents=True, exist_ok=True
    )
    grid = build_grid(args)
    reynolds = (
        args.rho
        * args.speed
        * args.diameter
        / args.mu
    )
    print(
        f"2-D SST-{args.model.upper()} development case: "
        f"Re={reynolds:.2f}, U={args.speed:g} m/s"
    )
    print(
        f"grid nx={args.nx}, ny={args.ny}, "
        f"dx={grid.dx:.4g} m, dy={grid.dy:.4g} m, "
        f"cells/D={args.diameter/max(grid.dx, grid.dy):.1f}"
    )
    print(
        "WARNING: this is an educational 2-D hybrid solver, "
        "not a validated 3-D scour CFD model."
    )

    output, history, signals = simulate(grid, args)
    npz_path = args.output_prefix.with_suffix(".npz")
    json_path = args.output_prefix.with_suffix(".json")
    png_path = args.output_prefix.with_suffix(".png")
    save_results(
        npz_path, grid, output, signals, args
    )
    save_metadata(
        json_path,
        grid,
        output,
        history,
        signals,
        args,
    )
    plot_preview(png_path, grid, output, args)
    print(f"wrote {npz_path}")
    print(f"wrote {json_path}")
    print(f"wrote {png_path}")


if __name__ == "__main__":
    main()
