clear; clc; close all

R = 0.9; x0 = 0; y0 = 0;
xMin = -3; xMax = 3;
yMin = -2; yMax = 2;

rhoWater = 998.2;
mu = 1.002e-3;
nuWater = mu/rhoWater;

Re = 100;
D = 2*R;
Uphys = Re*nuWater/D;

nx = 400; ny = 300;
x = linspace(xMin,xMax,nx);
y = linspace(yMin,yMax,ny);
dx = x(2)-x(1);

[X,Y] = meshgrid(x,y);
cylinder = (X-x0).^2 + (Y-y0).^2 <= R^2;
walls = false(ny,nx);
walls([1 end],:) = true;
solid = cylinder | walls;

uLB = 0.08;
Dlb = D/dx;
nuLB = uLB*Dlb/Re;
tau = 3*nuLB + 0.5;
omega = 1/tau;

dtPhys = uLB*dx/Uphys;
tf = 10;
plotEvery = 0.1;
nSteps = ceil(tf/dtPhys);
plotStep = max(1,round(plotEvery/dtPhys));

cx = [0 1 0 -1 0 1 -1 -1 1];
cy = [0 0 1 0 -1 1 1 -1 -1];
wt = [4/9 1/9 1/9 1/9 1/9 1/36 1/36 1/36 1/36];
opp = [1 4 5 2 3 8 9 6 7];

ux0 = uLB*ones(ny,nx);
uy0 = zeros(ny,nx);
ux0(solid) = 0;
f = feq(ones(ny,nx),ux0,uy0,wt,cx,cy);

fprintf('Water case: R = %.4g m, U = %.4g m/s, Re = %.1f, dt = %.3g s\n',R,Uphys,Re,dtPhys)
gifFile = 'vortex_shedding.gif';
firstFrame = true;
for step = 1:nSteps
    t = step*dtPhys;
    Uin = uLB*(1-exp(-t/0.5));

    [rho,ux,uy] = macro(f,cx,cy,solid);
    ux(:,1) = Uin;
    uy(:,1) = 0;
    ux(solid) = 0;
    uy(solid) = 0;

    f = f - omega*(f - feq(rho,ux,uy,wt,cx,cy));

    for k = 1:9
        f(:,:,k) = circshift(f(:,:,k),[cy(k),cx(k)]);
    end

     for k = 1:9
        f(:,:,k) = circshift(f(:,:,k),[cy(k),cx(k)]);
    end
    
    fb = f;
    for k = 1:9
        fk = f(:,:,k);
        fopp = fb(:,:,opp(k));
        fk(solid) = fopp(solid);
        f(:,:,k) = fk;
    end
    rhoIn = sum(f(:,2,:),3);
    fin = feq(rhoIn,Uin*ones(ny,1),zeros(ny,1),wt,cx,cy);
    for k = 1:9
        f(:,1,k) = fin(:,1,k);
        f(:,end,k) = f(:,end-1,k);
    end

    if any(~isfinite(f(:)))
        error('NaN/Inf at t = %.4f s',t)
    end

    if mod(step,plotStep) == 0 || step == 1
        [rho,ux,uy] = macro(f,cx,cy,solid);
        w = vortStar(ux,uy,solid,Dlb,uLB);

        figure(1); clf
        imagesc(x,y,w); set(gca,'YDir','normal')
        hold on
        th = linspace(0,2*pi,200);
        fill(x0+R*cos(th),y0+R*sin(th),[0.1 0.1 0.1],'EdgeColor','none')
        axis equal tight
        xlim([xMin xMax]); ylim([yMin yMax])
        caxis([-5 5])
        colorbar
        title(sprintf('Rigid cylinder in water, Re = %.0f, t = %.2f s, t* = %.2f',Re,t,Uphys*t/D))
        drawnow
         yframe = getframe(gcf);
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
th = linspace(0,2*pi,200);
fill(x0+R*cos(th),y0+R*sin(th),[0.1 0.1 0.1],'EdgeColor','none')
axis equal tight
xlim([xMin xMax]); ylim([yMin yMax])
caxis([-2 2])
colorbar
title('Pressure coefficient')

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
