clc
clear

% Input parameters
nu = 0.01;        % kinematic viscosity
rho = 998.2;      % density

% Initialization
dt = 1e-5;
nx = 100;
ny = 100;
ns = 900;

lx = 2;
ly = 2;
Uin = 1.0;

% Interior index extents
imin = 2;
imax = imin + nx - 1;
jmin = 2;
jmax = jmin + ny - 1;

% Allocate with ghost cells
u  = zeros(jmax + 1, imax + 1);
v  = zeros(jmax + 1, imax + 1);
p  = zeros(jmax + 1, imax + 1);
us = zeros(jmax + 1, imax + 1);
vs = zeros(jmax + 1, imax + 1);

% Mesh coordinates
x = zeros(1, imax + 1);
y = zeros(1, jmax + 1);

x(imin:imax+1) = linspace(0, lx, nx + 1);
y(jmin:jmax+1) = linspace(0, ly, ny + 1);

xm = zeros(1, imax);
ym = zeros(1, jmax);

xm(imin:imax) = 0.5 * (x(imin:imax) + x(imin+1:imax+1));
ym(jmin:jmax) = 0.5 * (y(jmin:jmax) + y(jmin+1:jmax+1));

dx = x(imin+1) - x(imin);
dy = y(jmin+1) - y(jmin);

dxi = 1 / dx;
dyi = 1 / dy;

% Cylinder geometry
xc = 1.0;
yc = ly / 2;
radius = 0.1;

solid = false(jmax + 1, imax + 1);

for j = jmin:jmax
    for i = imin:imax
        r = sqrt((xm(i) - xc)^2 + (ym(j) - yc)^2);
        solid(j, i) = r <= radius;
    end
end

% Velocity penalty inside cylinder
penalty = 0.0;

% Pressure matrix, unchanged
L = Laplacian(nx, dxi, ny, dyi);

for st = 1:ns

    % Boundary conditions before tentative step
    u(jmin:jmax, imin) = Uin;
    v(jmin:jmax, imin) = 0;

    u(jmin:jmax, imax+1) = u(jmin:jmax, imax);
    v(jmin:jmax, imax+1) = v(jmin:jmax, imax);

    u(jmin-1, :) = 0;
    u(jmax+1, :) = 0;
    v(jmin-1, :) = 0;
    v(jmax+1, :) = 0;

    u(solid) = 0;
    v(solid) = 0;

    % Intermediate u velocity: diffusion only
    us(:) = u;

    for j = jmin:jmax
        for i = imin:imax
            us(j, i) = u(j, i) + dt * ( ...
                nu * (u(j, i-1) - 2*u(j, i) + u(j, i+1)) * dxi^2 + ...
                nu * (u(j-1, i) - 2*u(j, i) + u(j+1, i)) * dyi^2);
        end
    end

    % Intermediate v velocity: diffusion only
    vs(:) = v;

    for j = jmin:jmax
        for i = imin:imax
            vs(j, i) = v(j, i) + dt * ( ...
                nu * (v(j, i-1) - 2*v(j, i) + v(j, i+1)) * dxi^2 + ...
                nu * (v(j-1, i) - 2*v(j, i) + v(j+1, i)) * dyi^2);
        end
    end

    % Enforce cylinder velocity
    us(solid) = penalty * us(solid);
    vs(solid) = penalty * vs(solid);

    % Pressure Poisson RHS
    R = zeros(nx * ny, 1);

    n = 0;
    for j = jmin:jmax
        for i = imin:imax
            n = n + 1;

            R(n) = rho / dt * ( ...
                (us(j, i) - us(j, i-1)) * dxi + ...
                (vs(j, i) - vs(j-1, i)) * dyi);
        end
    end

    R(1) = 0;

    pv = L \ R;

    n = 0;
    for j = jmin:jmax
        for i = imin:imax
            n = n + 1;
            p(j, i) = pv(n);
        end
    end

    % Pressure correction for u
    for j = jmin:jmax
        for i = imin:imax
            u(j, i) = us(j, i) - dt / rho * ...
                (p(j, i) - p(j, i-1)) * dxi;
        end
    end

    % Pressure correction for v
    for j = jmin:jmax
        for i = imin:imax
            v(j, i) = vs(j, i) - dt / rho * ...
                (p(j, i) - p(j-1, i)) * dyi;
        end
    end

    % Boundary conditions after correction
    u(jmin:jmax, imin) = Uin;
    v(jmin:jmax, imin) = 0;

    u(jmin:jmax, imax+1) = u(jmin:jmax, imax);
    v(jmin:jmax, imax+1) = v(jmin:jmax, imax);

    u(jmin-1, :) = 0;
    u(jmax+1, :) = 0;
    v(jmin-1, :) = 0;
    v(jmax+1, :) = 0;

    u(solid) = 0;
    v(solid) = 0;

    if any(isnan(u(:))) || any(isnan(v(:))) || any(isnan(p(:)))
        error('NaN appeared at time step %d', st)
    end
end

theta = linspace(0, 2*pi, 200);

% Plot pressure
figure
contourf(xm(imin:imax), ym(jmin:jmax), p(jmin:jmax, imin:imax), 30)
colorbar
hold on
fill(xc + radius*cos(theta), yc + radius*sin(theta), 'k')
title('Pressure Around Cylinder')
xlabel('x')
ylabel('y')
axis equal tight

% Plot velocity magnitude
speed = sqrt(u.^2 + v.^2);

figure
contourf(xm(imin:imax), ym(jmin:jmax), speed(jmin:jmax, imin:imax), 30)
colorbar
hold on
fill(xc + radius*cos(theta), yc + radius*sin(theta), 'k')
title('Velocity Magnitude Around Cylinder')
xlabel('x')
ylabel('y')
axis equal tight