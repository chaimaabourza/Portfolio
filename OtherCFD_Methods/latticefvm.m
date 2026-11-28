clear; clc; close all

R = 0.9; x0 = 0; y0 = 0;
D = 2*R;

xMin = -3*D; xMax = 12*D;
yMin = -4*D; yMax = 4*D;

rhoWater = 998.2;
mu = 1.002e-3;
nuWater = mu/rhoWater;

Re = 1800;
Uphys = Re*nuWater/D;

DlbTarget = 80;          % increase to 100 or 120 if unstable
dx = D/DlbTarget;
dy = dx;

nx = round((xMax-xMin)/dx) + 1;
ny = round((yMax-yMin)/dy) + 1;

x = linspace(xMin,xMax,nx);
y = linspace(yMin,yMax,ny);
dx = x(2)-x(1);
dy = y(2)-y(1);

[X,Y] = meshgrid(x,y);
solid = (X-x0).^2 + (Y-y0).^2 <= R^2;

uLB = 0.08;
Dlb = D/dx;
nuLB = uLB*Dlb/Re;
tau = 3*nuLB + 0.5;
omega = 1/tau;

if tau <= 0.505
    warning('tau = %.5f is very close to 0.5. Increase DlbTarget if it becomes unstable.',tau)
end

dtPhys = uLB*dx/Uphys;

tfStar = 20;
plotEveryStar = 0.05;

nSteps = ceil(tfStar/(uLB/Dlb));
plotStep = max(1,round(plotEveryStar/(uLB/Dlb)));

cx = [0 1 0 -1 0 1 -1 -1 1];
cy = [0 0 1 0 -1 1 1 -1 -1];
wt = [4/9 1/9 1/9 1/9 1/9 1/36 1/36 1/36 1/36];
opp = [1 4 5 2 3 8 9 6 7];

rng(1)
ux0 = uLB*ones(ny,nx);
uy0 = zeros(ny,nx);

wake = X > x0+R & X < x0+6*R & abs(Y-y0) < 2*R;
uy0(wake) = 1e-3*uLB*randn(nnz(wake),1);

ux0(solid) = 0;
uy0(solid) = 0;

f = feq(ones(ny,nx),ux0,uy0,wt,cx,cy);

gifFile = 'vortex_shedding_Re1800_standard_LBM.gif';
firstFrame = true;

fprintf('Standard LBM, water, R = %.3g m, Re = %.0f\n',R,Re)
fprintf('Uphys = %.3e m/s, Dlb = %.1f, tau = %.6f, nx = %d, ny = %d\n',Uphys,Dlb,tau,nx,ny)
fprintf('Final tStar = %.1f, equivalent physical time = %.3e s\n',tfStar,tfStar*D/Uphys)

for step = 1:nSteps
    tPhys = step*dtPhys;
    tStar = step*uLB/Dlb;
    Uin = uLB*(1-exp(-tStar/1.0));

    [rho,ux,uy] = macro(f,cx,cy,solid);
    ux(:,1) = Uin;
    uy(:,1) = 0;
    ux(solid) = 0;
    uy(solid) = 0;

    % Collision
    f = f - omega*(f - feq(rho,ux,uy,wt,cx,cy));

    % Standard LBM streaming
    for k = 1:9
        f(:,:,k) = circshift(f(:,:,k),[cy(k),cx(k)]);
    end

    % Rigid cylinder bounce-back
    f = bounceBack(f,solid,opp);

    % Outer boundaries
    f = openBC(f,Uin,wt,cx,cy);

    if any(~isfinite(f(:)))
        error('NaN/Inf at tStar = %.4f, t = %.4e s',tStar,tPhys)
    end

    if mod(step,plotStep) == 0 || step == 1
        [rho,ux,uy] = macro(f,cx,cy,solid);
        w = vortStar(ux,uy,solid,Dlb,uLB);

        figure(1); clf
        imagesc(x,y,w); set(gca,'YDir','normal')
        hold on
        th = linspace(0,2*pi,250);
        fill(x0+R*cos(th),y0+R*sin(th),[0.1 0.1 0.1],'EdgeColor','none')
        axis equal tight
        xlim([xMin xMax]); ylim([yMin yMax])
        caxis([-20 20])
        colorbar
        title(sprintf('Standard LBM cylinder wake, Re = %.0f, tStar = %.2f',Re,tStar))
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
    end
end

[rho,ux,uy] = macro(f,cx,cy,solid);
cp = 2*((rho - mean(rho(~solid)))/3)/uLB^2;
cp(solid) = NaN;

figure(2); clf
imagesc(x,y,cp); set(gca,'YDir','normal')
hold on
th = linspace(0,2*pi,250);
fill(x0+R*cos(th),y0+R*sin(th),[0.1 0.1 0.1],'EdgeColor','none')
axis equal tight
xlim([xMin xMax]); ylim([yMin yMax])
caxis([-2 2])
colorbar
title('Pressure coefficient')

function f = bounceBack(f,solid,opp)
    fb = f;

    for k = 1:9
        q = f(:,:,k);
        qo = fb(:,:,opp(k));
        q(solid) = qo(solid);
        f(:,:,k) = q;
    end
end

function f = openBC(f,Uin,wt,cx,cy)
    [ny,nx,~] = size(f);

    rhoIn = ones(ny,1);
    fin = feq(rhoIn,Uin*ones(ny,1),zeros(ny,1),wt,cx,cy);

    rhoTop = ones(1,nx);
    fTop = feq(rhoTop,Uin*ones(1,nx),zeros(1,nx),wt,cx,cy);

    for k = 1:9
        f(:,1,k) = fin(:,1,k);
        f(:,end,k) = f(:,end-1,k);
        f(1,:,k) = fTop(1,:,k);
        f(end,:,k) = fTop(1,:,k);
    end
end

function f = feq(r,u,v,wt,cx,cy)
    f = zeros(size(u,1),size(u,2),9);
    usq = u.^2 + v.^2;

    for k = 1:9
        cu = 3*(cx(k)*u + cy(k)*v);
        f(:,:,k) = wt(k)*r.*(1 + cu + 0.5*cu.^2 - 1.5*usq);
    end
end

function [r,u,v] = macro(f,cx,cy,solid)
    r = sum(f,3);
    u = zeros(size(r));
    v = zeros(size(r));

    for k = 1:9
        u = u + cx(k)*f(:,:,k);
        v = v + cy(k)*f(:,:,k);
    end

    u = u./r;
    v = v./r;
    u(solid) = 0;
    v(solid) = 0;
end

function w = vortStar(u,v,solid,Dlb,uLB)
    dvdx = zeros(size(u));
    dudy = zeros(size(u));

    dvdx(:,2:end-1) = 0.5*(v(:,3:end)-v(:,1:end-2));
    dudy(2:end-1,:) = 0.5*(u(3:end,:)-u(1:end-2,:));

    w = (dvdx - dudy)*Dlb/uLB;
    w(solid) = NaN;
end