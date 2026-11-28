% IMPORTED_GEOMETRY_PANEL_FLOW
% Low-cost potential-flow solver for an imported 2D body geometry.
%
% The geometry file must contain x,y points ordered around the body.
% This script uses a constant-source panel method, so the contours follow
% the imported body instead of always using the analytic cylinder solution.

clear; close all; clc;

%%User inputs
geom= readmatrix('naca0012_geometry.csv');  % Change to your geometry CSV file
 xb = geom(:,1);
yb = geom(:,2);
U_inf = 0.5;                             % Free-stream velocity [m/s]
alpha_deg = 6;                           % Angle of attack [deg]
rho = 998.2;                             % Water density [kg/m^3]
Ngrid = 100;                             % Plot grid resolution

valid = isfinite(xb) & isfinite(yb);
xb = xb(valid);
yb = yb(valid);

% Close the body if needed.

if numel(xb) < 3
    error('The geometry file must contain at least three valid x,y points.');
end

% Remove repeated neighboring points because they create zero-length panels.
tolGeom = 1e-12;
keep = [true; hypot(diff(xb), diff(yb)) > tolGeom];
xb = xb(keep);
yb = yb(keep);

% Close the body if needed. If it is already closed, keep only one closure
% point at the end.
if hypot(xb(1) - xb(end), yb(1) - yb(end)) <= tolGeom
    xb(end) = xb(1);
    yb(end) = yb(1);
else
    xb(end+1) = xb(1);
    yb(end+1) = yb(1);
end

% Using ccw orientation so the normal definition below points outward.
signedArea = 0.5 * sum(xb(1:end-1).*yb(2:end) - xb(2:end).*yb(1:end-1));
if signedArea < 0
    xb = flipud(xb);
    yb = flipud(yb);
end

%%Panel geometry
x1 = xb(1:end-1);
y1 = yb(1:end-1);
x2 = xb(2:end);
y2 = yb(2:end);
Np = numel(x1);

xc = 0.5 * (x1 + x2);
yc = 0.5 * (y1 + y2);

dx = x2 - x1;
dy = y2 - y1;
S = hypot(dx, dy);
goodPanel = S > tolGeom;
x1 = x1(goodPanel);
y1 = y1(goodPanel);
x2 = x2(goodPanel);
y2 = y2(goodPanel);
xc = xc(goodPanel);
yc = yc(goodPanel);
dx = dx(goodPanel);
dy = dy(goodPanel);
S = S(goodPanel);
Np = numel(S);

if Np < 3
    error('The geometry has fewer than three nonzero panels after cleanup.');
end
tx = dx ./ S;
ty = dy ./ S;
nx = ty;          % outward normal for clockwise geometry
ny = -tx;

alpha = deg2rad(alpha_deg);
Ufx = U_inf * cos(alpha);
Ufy = U_inf * sin(alpha);

%%Build and solve source-panel system
A = zeros(Np, Np);
b = zeros(Np, 1);

for i = 1:Np
    for j = 1:Np
        if i == j
            A(i,j) = 0.5;
        else
            [uij, vij] = sourcePanelVelocity(xc(i), yc(i), x1(j), y1(j), x2(j), y2(j));
            A(i,j) = uij*nx(i) + vij*ny(i);
        end
    end
    b(i) = -(Ufx*nx(i) + Ufy*ny(i));
end

sigma = A \ b;
sourceBalance = sum(sigma .* S);
if any(~isfinite(A(:))) || any(~isfinite(b)) || any(~isfinite(sigma))
    error(['The panel solve produced NaN or Inf values. Check for duplicate ', ...
        'geometry points, intersecting panels, or an unclosed body.']);
end
%%Surface velocity and pressure coefficient
Vt = zeros(Np, 1);
for i = 1:Np
    Vt(i) = Ufx*tx(i) + Ufy*ty(i);
    for j = 1:Np
        if i ~= j
            [uij, vij] = sourcePanelVelocity(xc(i), yc(i), x1(j), y1(j), x2(j), y2(j));
            Vt(i) = Vt(i) + sigma(j) * (uij*tx(i) + vij*ty(i));
        end
    end
end

Cp_surface = 1 - (Vt ./ U_inf).^2;

%%Evaluate field on a grid around imported body
xRange = max(xb) - min(xb);
yRange = max(yb) - min(yb);

padX = 0.20 * xRange;
padY = 0.80 * max(yRange, 0.10 * xRange);

xmin = min(xb) - padX;
xmax = max(xb) + padX;
ymin = min(yb) - padY;
ymax = max(yb) + padY;

x = linspace(xmin, xmax, Ngrid);
y = linspace(ymin, ymax, Ngrid);
[X, Y] = meshgrid(x, y);

U = Ufx * ones(size(X));
V = Ufy * ones(size(Y));

for j = 1:Np
    [uj, vj] = sourcePanelVelocity(X, Y, x1(j), y1(j), x2(j), y2(j));
    U = U + sigma(j) * uj;
    V = V + sigma(j) * vj;
end

inside = inpolygon(X, Y, xb, yb);
U(inside) = NaN;
V(inside) = NaN;

speed = hypot(U, V);
Cp = 1 - (speed ./ U_inf).^2;
pressure_gauge = 0.5 * rho * U_inf^2 .* Cp;

%%Plots
figure('Color', 'w', 'Name', 'Imported Geometry Potential Flow');
tiledlayout(2, 2, 'Padding', 'compact', 'TileSpacing', 'compact');

nexttile;
contourf(X, Y, Cp, 40, 'LineStyle', 'none');
hold on;
fill(xb, yb, [0.2 0.2 0.2], 'EdgeColor', 'k', 'LineWidth', 1.4);
axis equal tight;
colorbar;
title('Pressure coefficient C_p');
xlabel('x [m]');
ylabel('y [m]');

nexttile;
contourf(X, Y, pressure_gauge, 40, 'LineStyle', 'none');
hold on;
fill(xb, yb, [0.2 0.2 0.2], 'EdgeColor', 'k', 'LineWidth', 1.4);
axis equal tight;
colorbar;
title('Gauge pressure [Pa]');
xlabel('x [m]');
ylabel('y [m]');

nexttile;
contour(X, Y, Cp, 35, 'LineWidth', 0.9);
hold on;
fill(xb, yb, [0.2 0.2 0.2], 'EdgeColor', 'k', 'LineWidth', 1.4);
axis equal tight;
colorbar;
title('C_p contour lines');
xlabel('x [m]');
ylabel('y [m]');

nexttile;
scatter(xc, yc, 28, Cp_surface, 'filled');
hold on;
plot(xb, yb, 'k-', 'LineWidth', 1.3);
axis equal tight;
grid on;
colorbar;
title('Surface C_p');
xlabel('x [m]');
ylabel('y [m]');

fprintf('Imported geometry panel-flow solution complete.\n');
fprintf('Panels: %d\n', Np);
fprintf('Free-stream speed: %.3f m/s\n', U_inf);
fprintf('Angle of attack: %.3f deg\n', alpha_deg);
fprintf('Net source strength check: %.3e m^2/s\n', sourceBalance);
fprintf('Minimum surface C_p: %.3f\n', min(Cp_surface));
fprintf('Maximum surface C_p: %.3f\n', max(Cp_surface));


%Lower surface and upper surface cp visualization 

upper = yc >= 0;
lower = yc <= 0;

x_upper = xc(upper);
Cp_upper = Cp_surface(upper);

x_lower = xc(lower);
Cp_lower = Cp_surface(lower);

% Sort by x so the plot is clean
[x_upper, iU] = sort(x_upper);
Cp_upper = Cp_upper(iU);

[x_lower, iL] = sort(x_lower);
Cp_lower = Cp_lower(iL);

figure;
plot(x_upper, Cp_upper, 'b-', 'LineWidth', 1.8);
hold on;
plot(x_lower, Cp_lower, 'r-', 'LineWidth', 1.8);

set(gca, 'YDir', 'reverse');   % common convention for airfoil Cp plots
grid on;

xlabel('x/c');
ylabel('C_p');
legend('Upper surface', 'Lower surface', 'Location', 'best');
title('Airfoil Surface Pressure Coefficient');