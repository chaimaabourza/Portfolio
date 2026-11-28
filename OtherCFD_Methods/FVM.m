clear; clc; close all

R = 0.0093; x0 = 0; y0 = 0;
D = 2*R;

xMin = -3*D; xMax = 12*D;
yMin = -4*D; yMax = 4*D;

rho = 998.2;
mu = 1.003e-3;
nu = mu/rho;


U0 = 0.01;
Re = rho * U0 * D/ mu ;

nx = 360; ny = 240;
x = linspace(xMin,xMax,nx);
y = linspace(yMin,yMax,ny);
dx = x(2)-x(1);
dy = y(2)-y(1);

[X,Y] = meshgrid(x,y);
solid = (X-x0).^2 + (Y-y0).^2 <= R^2;
fluid = ~solid;

rng(1)
U = U0*ones(ny,nx);
V = zeros(ny,nx);
wake = X > x0+R & X < x0+6*R & abs(Y-y0) < 2*R;
V(wake) = 1e-3*U0*randn(nnz(wake),1);
P = zeros(ny,nx);

CFL = 0.35;
t = 0;
tfStar = 20;
plotEveryStar = 0.05;
nextPlotStar = 0;

gifFile = 'fvm_vortex_shedding1000.gif';
firstFrame = true;

fprintf('FVM water cylinder: R = %.3g m, Re = %.0f, U = %.3e m/s\n',R,Re,U0)
fprintf('Final tStar = %.1f, physical time = %.3e s\n',tfStar,tfStar*D/U0)

while U0*t/D < tfStar
    tStar = U0*t/D;
    Uin = U0*(1-exp(-tStar/1.0));

    [U,V] = applyBC(U,V,solid,Uin);

    maxVel = max(hypot(U(fluid),V(fluid)));
    dtAdv = CFL*min(dx,dy)/max(maxVel,1e-14);
    dtDiff = 0.2*min(dx,dy)^2/nu;
    dt = min([dtAdv,dtDiff,(tfStar-tStar)*D/U0]);

    [convU,convV] = convectionFVM(U,V,dx,dy);
    lapU = laplacian(U,dx,dy);
    lapV = laplacian(V,dx,dy);

    Us = U + dt*(-convU + nu*lapU);
    Vs = V + dt*(-convV + nu*lapV);
    [Us,Vs] = applyBC(Us,Vs,solid,Uin);

    rhs = rho/dt*divergenceFVM(Us,Vs,dx,dy);
    rhs(solid) = 0;

    P = poissonJacobi(P,rhs,solid,dx,dy,90);
    P = P - mean(P(fluid));

    [dPdx,dPdy] = gradP(P,dx,dy);
    U = Us - dt*dPdx/rho;
    V = Vs - dt*dPdy/rho;
    [U,V] = applyBC(U,V,solid,Uin);

    t = t + dt;
    tStar = U0*t/D;

    if any(~isfinite(U(:))) || any(~isfinite(V(:))) || any(~isfinite(P(:)))
        error('NaN/Inf at tStar = %.4f',tStar)
    end
    if tStar >= nextPlotStar
        w = vorticity(U,V,dx,dy)*D/U0;

        figure(1); clf
        imagesc(x,y,w); set(gca,'YDir','normal')
        hold on
        th = linspace(0,2*pi,250);
        fill(x0+R*cos(th),y0+R*sin(th),[0.1 0.1 0.1],'EdgeColor','none')
        axis equal tight
        xlim([xMin xMax]); ylim([yMin yMax])
        caxis([-5 5])
        colorbar
        title(sprintf('FVM rigid cylinder, Re = %.0f, tStar = %.2f',Re,tStar))
        drawnow

        frame = getframe(gcf);
        im = frame2im(frame);
        [A,map] = rgb2ind(im,256);

        if firstFrame
            imwrite(A,map,gifFile,'gif','LoopCount',inf,'DelayTime',0.08);
            firstFrame = false;
        else
            imwrite(A,map,gifFile,'gif','WriteMode','append','DelayTime',0.08);
        end

        nextPlotStar = nextPlotStar + plotEveryStar;
    end
end

%% 

Cp = 2*(P - mean(P(fluid)))/(rho*U0^2);
Cp(solid) = NaN;

figure(2); clf
imagesc(x,y,Cp); set(gca,'YDir','normal')
hold on
th = linspace(0,2*pi,250);
fill(x0+R*cos(th),y0+R*sin(th),[0.1 0.1 0.1],'EdgeColor','none')
axis equal tight
xlim([xMin xMax]); ylim([yMin yMax])
caxis([-2 2])
colorbar
title('Pressure coefficient')

%% X- and Y-velocity plots

Uplot = U;
Vplot = V;
Uplot(solid) = NaN;
Vplot(solid) = NaN;

figure(3); clf
tiledlayout(2,1,'TileSpacing','compact');

% X-velocity
nexttile
imagesc(x,y,Uplot);
set(gca,'YDir','normal')
hold on
fill(x0+R*cos(th),y0+R*sin(th),[0.1 0.1 0.1], ...
    'EdgeColor','none');

axis equal tight
xlim([xMin xMax])
ylim([yMin yMax])
colormap(turbo)
colorbar
caxis([min(U(fluid)) max(U(fluid))])
title(sprintf('X-velocity, u (m/s), Re = %.0f',Re))
xlabel('x (m)')
ylabel('y (m)')

% Y-velocity
nexttile
imagesc(x,y,Vplot);
set(gca,'YDir','normal')
hold on
fill(x0+R*cos(th),y0+R*sin(th),[0.1 0.1 0.1], ...
    'EdgeColor','none');

axis equal tight
xlim([xMin xMax])
ylim([yMin yMax])
colormap(turbo)
colorbar

vMax = max(abs(V(fluid)));
if vMax == 0
    vMax = 1e-12;
end
caxis([-vMax vMax])

title(sprintf('Y-velocity, v (m/s), Re = %.0f',Re))
xlabel('x (m)')
ylabel('y (m)')

function [U,V] = applyBC(U,V,solid,Uin)
    U(:,1) = Uin;    V(:,1) = 0;
    U(:,end) = U(:,end-1); V(:,end) = V(:,end-1);
    U(1,:) = Uin;    V(1,:) = 0;
    U(end,:) = Uin;  V(end,:) = 0;
    U(solid) = 0;    V(solid) = 0;
end

function [convU,convV] = convectionFVM(U,V,dx,dy)
    [ny,nx] = size(U);
    ip = [2:nx nx]; im = [1 1:nx-1];
    jp = [2:ny ny]; jm = [1 1:ny-1];

    uE = 0.5*(U + U(:,ip)); uW = 0.5*(U(:,im) + U);
    vN = 0.5*(V + V(jp,:)); vS = 0.5*(V(jm,:) + V);

    fUE = max(uE,0).*U + min(uE,0).*U(:,ip);
    fUW = max(uW,0).*U(:,im) + min(uW,0).*U;
    fUN = max(vN,0).*U + min(vN,0).*U(jp,:);
    fUS = max(vS,0).*U(jm,:) + min(vS,0).*U;

    fVE = max(uE,0).*V + min(uE,0).*V(:,ip);
    fVW = max(uW,0).*V(:,im) + min(uW,0).*V;
    fVN = max(vN,0).*V + min(vN,0).*V(jp,:);
    fVS = max(vS,0).*V(jm,:) + min(vS,0).*V;

    convU = (fUE-fUW)/dx + (fUN-fUS)/dy;
    convV = (fVE-fVW)/dx + (fVN-fVS)/dy;
end

function L = laplacian(Q,dx,dy)
    [ny,nx] = size(Q);
    ip = [2:nx nx]; im = [1 1:nx-1];
    jp = [2:ny ny]; jm = [1 1:ny-1];

    L = (Q(:,ip)-2*Q+Q(:,im))/dx^2 + ...
        (Q(jp,:)-2*Q+Q(jm,:))/dy^2;
end

function div = divergenceFVM(U,V,dx,dy)
    [ny,nx] = size(U);
    ip = [2:nx nx]; im = [1 1:nx-1];
    jp = [2:ny ny]; jm = [1 1:ny-1];

    uE = 0.5*(U + U(:,ip));
    uW = 0.5*(U(:,im) + U);
    vN = 0.5*(V + V(jp,:));
    vS = 0.5*(V(jm,:) + V);

    div = (uE-uW)/dx + (vN-vS)/dy;
end

function P = poissonJacobi(P,rhs,solid,dx,dy,nIter)
    idx = 1/dx^2;
    idy = 1/dy^2;
    den = 2*(idx+idy);

    for it = 1:nIter
        Po = P;

        P(2:end-1,2:end-1) = ...
            ((Po(2:end-1,3:end)+Po(2:end-1,1:end-2))*idx + ...
             (Po(3:end,2:end-1)+Po(1:end-2,2:end-1))*idy - ...
              rhs(2:end-1,2:end-1))/den;

        P(:,1) = P(:,2);
        P(:,end) = 0;
        P(1,:) = P(2,:);
        P(end,:) = P(end-1,:);
        P = fillSolidPressure(P,solid);
    end
end

function P = fillSolidPressure(P,solid)
    fluid = ~solid;
    Pe = P(:,[2:end end]);  fe = fluid(:,[2:end end]);
    Pw = P(:,[1 1:end-1]);  fw = fluid(:,[1 1:end-1]);
    Pn = P([2:end end],:);  fn = fluid([2:end end],:);
    Ps = P([1 1:end-1],:);  fs = fluid([1 1:end-1],:);

    sumP = Pe.*fe + Pw.*fw + Pn.*fn + Ps.*fs;
    cnt = fe + fw + fn + fs;

    mask = solid & cnt > 0;
    P(mask) = sumP(mask)./cnt(mask);
end

function [dPdx,dPdy] = gradP(P,dx,dy)
    [ny,nx] = size(P);
    ip = [2:nx nx]; im = [1 1:nx-1];
    jp = [2:ny ny]; jm = [1 1:ny-1];

    dPdx = (P(:,ip)-P(:,im))/(2*dx);
    dPdy = (P(jp,:)-P(jm,:))/(2*dy);
end

function w = vorticity(U,V,dx,dy)
    [ny,nx] = size(U);
    ip = [2:nx nx]; im = [1 1:nx-1];
    jp = [2:ny ny]; jm = [1 1:ny-1];

    dVdx = (V(:,ip)-V(:,im))/(2*dx);
    dUdy = (U(jp,:)-U(jm,:))/(2*dy);
    w = dVdx - dUdy;
end