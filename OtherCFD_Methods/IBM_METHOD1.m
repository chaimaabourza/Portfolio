
%%% DOMAIN DEFINITION 

xe = 4.0; 
ye = 2.0;
nx = 200;
ny = 100;

dx= xe/nx;
dy=ye/ny;

nx_f= 2*nx; % # FINE GRID CELLS
ny_f= 2*ny; % # FINE GRID CELLS

dx_f = dx/2;
dy_f = dy/2;

x = repmat(dx/2:dx:xe-dx/2,ny,1); % CELL CENTERED LOCATION 
y = repmat((dy/2:dy:ye-dy/2)',1,nx);

xx = repmat(0:dx:xe,ny+1,1);
yy = repmat((0:dy:ye)',1,nx+1);

% FLUID PROPERTIES
rhoL= 1.0;
mu=0.01;
nu = mu/rhoL ; 

% INITIALIZATION 
u = zeros(ny+2, nx+2);
v = zeros(ny+2, nx+2);
u_old = u; 
v_old = v;
p = zeros(ny+2, nx+2);
div = zeros(ny+2,nx+2);

rho = zeros(ny+2,nx+2);
rho_f =zeros(ny_f+4,nx_f+4);

U= zeros(ny,nx);
V= zeros(ny,nx);
velMag=zeros(ny,nx);

vorticity=zeros(ny+2, nx+2);
Vorticity= zeros(ny,nx);
% COMPUTE FROM INLET (INLET VELOCITY)
initialVelocity= 4.0;

% TIME STEP - LINEAR ADVECTION DIFFUSION STABILITY

dt= min (0.25 * dx * dx / nu, 4.0* nu/initialVelocity/initialVelocity);

%STOPPING CRITERIA 

epsilon_t = 100 * dt; 

% IMMERSED RIGID COLUMN 
points = 50 ;
radius =0.9; 
Re= rhoL * initialVelocity * 2 * radius/mu;
xCent = xe/2.0;
yCent= ye/2.0;
rhoPsi= 998.2;

% FSI FORCES 

psi = zeros(ny+2, nx+2);
psi_f = zeros(ny_f+4, nx_f+4);

psiU = zeros(ny+2, nx+2);
psiV = zeros (ny+2, nx+2);


FSI_x = zeros(ny+2, nx+2);
FSI_y = zeros(ny+2, nx+2);

u_RBM = 0.0;
v_RBM = 0.0;

% INITIAL IB

[X, X_t,X_c] = initIBM(points, radius, xCent, yCent, dx,dy);

points = length(X);

% GRID BCs
ut=0.0;
ub=0.0;
vl=0.0;
vr=0.0;

ul = initialVelocity;
ur=0.0;
vt=0.0;
vb=0.0;

gx= 0;
gy=0.0;

% MAIN LOOP 

t  = 0.0 ; 
t_f = 10 ;
pldt=0.05;
plt=0.0;
fileNum = 0;

while t< t_f

    %BOUNDARY CONDITIONS 
    [u,v,u_old,v_old] = boundaryConditions(u,v,u_old,v_old,ut,ub,ul,ur,vt,vb,vl,vr,nx,ny);

    dt= stabilityCondition(u,v,nu,nx,ny,dx); %CFL

    [psi_f , psi_old_x_f, psi_old_y_f, psiX_f, psiY_f, xCent, yCent, u_old, v_old, FSI_x, FSI_y, u_RBM, v_RBM ]=...
     conservationMomentum(FSI_x, FSI_y, psi_f, rho_f, rhoPsi, rhoL, xCent, yCent, radius, u_RBM, v_RBM, u,v, nx,ny,nx_f, ny_f, dx,dy,dx_f,dy_f, dt,t);

    [rho_f] = setProperties(psi_f, rho_f , rhoPsi , rhoL, nx_f, ny_f);

  
    [u,v] = intermediateVelocity(u,v,u_old,v_old,FSI_x,FSI_y,mu, nx,ny ,dx, dy,dt);
    [p , a_p] = pressureSolve(u, v, rhoL, nx,ny,dx,dy,dt);

    [u,v,u_old,v_old]=accel(p,u,v,rhoL, nx, ny,dx,dy,dt);

    if plt > pldt


        for i=2:nx+1
            for j=2:ny+1
                vorticity(j,i) = sqrt(((v(j,i) -v(j,i-1))/dx - (u(j,i)- u(j-1, i))/dy)^2);


            end

        end
        for i = 1:nx
            for j = 1:ny
                Vorticity(j,i) = 0.5 * (vorticity(j+1,i+2));
            end
        end 

        figure(1)

        contourf(x,y,Vorticity,'LevelList',0:0.2:45);
        hold on
        fill(X(:,1), X(:,2), 'red', 'FaceAlpha', 0.6, 'EdgeColor', 'none');
        colorbar
        set(gcf, 'Position',[200 200 1200 400]);

        clim([0 45]);
        
        exportgraphics(gca, 'Example.gif', 'Append',true);

    end

    fileNum = fileNum + 1;
    [d(fileNum), dragForce(fileNum), pressureForce(fileNum), fsi(fileNum)] = dragCalculation( FSI_x, p, psi_f, u , v, mu ,rhoL, radius, initialVelocity, nx, ny,dx,dy);
    
    figure(2)
    plot(t,d(fileNum), 'ro')
    hold on 
    xlim([0 5]);
    xlabel("Time(s)");
    ylabel('Drag force');
    set(gcf, 'Position', [0 400 1000 380])
    exportgraphics(gca, 'FSItrial.gif', 'Append', true);
 
    t = t + dt;
    plt = plt + dt;

end 


% POST-PROCESSING 

dragForce = 0.0 ; 
ds = sqrt ((X(2,1) - X(1,1))^2 + (X(2,2) - X(1,2))^2);

for i=1:nx
    for j=1:ny
        U(j,i) = 0.5* (u(j+1,i+1) + u(j+1,i+2));
        V(j,i) = 0.5* (v(j+1,i+1) + v(j+2,i+1));
        velMag(j,i) = sqrt( U(j,i) ^2 + V(j,i)^2);
    end
end

div = calcDiv(div, u, v,nx,ny,dx,dy);
[m,ii,jj]= maxDiv(div,nx,ny) ; 











%% FUNCTIONS 

function [dragCoeffNum, dragForce, pressureForce, fsi ] = dragCalculation(FSI_x, p, psi_f, u , v, mu ,rhoL, radius, initialVelocity, nx, ny, dx,dy)
 pressureForce = 0.0 ;
 dragForce1 =0.0;
 dragForce2 = 0.0 ;
 convForce = 0.0 ;
 totalA = 0.0 ;
 fsi = 0.0;

 for i=2:nx+1 
     for j = 2:ny-1
     psi = 0.25 * ( psi_f (2*j , 2*i-1) + psi_f (2*j - 1, 2*i-1) + psi_f(2*j,2*i-2) + psi_f(2*j-1, 2*i-2));
         if psi > 0 
         psi=1.0;
         end 

     dragForce1 = dragForce1 + psi * ( u(j, i-1) - 2 * u(j,i) + u(j,i+1));
     pressureForce = pressureForce + psi * ( p(j,i) - p(j, i-1))*dx;
     
     u_e = 0.5 * ( u(j,i) + u(j,i+1));
     u_w = 0.5 * (u(j,i) + u(j,i-1));


     u_n = 0.5 * ( u(j,i) + u(j +1 ,i));
     u_s = 0.5 * (u(j,i) + u(j -1 ,i));

     v_n = 0.5 * (v(j+1, i-1) + v(j+1, i));
     v_s = 0.5 * (v(j,i-1) + v(j,i));
     convForce = convForce + psi * (u_e * u_e - u_w * u_w) /dx + psi * (u_n*v_n - u_s * v_s);
     
        if psi > 0 && psi < 1 
         fsi = fsi + FSI_x(j,i);
        end 
     end
 end

 dragForce = dragForce1+ dragForce2;
 dragForce_T = mu  * dragForce ;
 pressureForce2 = pressureForce;
 convForce2 = 0.0;

 totalForce = -convForce2 - pressureForce2 + dragForce_T;

 A = (0.5 * 2 * radius * rhoL * initialVelocity ^2);
 dragCoeffNum = totalForce;
 fsi = fsi * dx *dx /A;

end





function [u , v] = intermediateVelocity(u,v,u_old,v_old,FSI_x,FSI_y,mu, nx,ny,dx,dy,dt)

for i = 3:nx +1
    for j = 2:ny+1
       
        % VELOCITY INTERPOLATION
        u_e = 0.5 * (u_old(j, i) + u_old(j, i+1));
        u_w = 0.5 * (u_old(j, i - 1) + u_old(j, i));
        u_n = 0.5 * (u_old(j, i) + u_old(j + 1, i));
        u_s = 0.5 * (u_old(j, i) + u_old(j - 1, i));

        v_n= 0.5 * (v_old(j+1, i-1) + v_old(j+1,i));
        v_s= 0.5 * (v_old(j, i-1) + v_old(j,i));

        % DIVERGENCE OPERATORS 
        convection = - (u_e*u_e - u_w *u_w)/dx - (v_n*u_n - v_s * u_s)/dy;
        diffusion = mu * (u_old(j,i-1) - 2.0 * u_old(j,i) + u_old(j,i+1))/dx/dx...
            + mu * (u_old(j+1,i) - 2.0 * u_old(j,i) + u_old(j-1, i))/dy/dy;
        
        %CALCULATE INTERMEDIATE VELOCITY
        u(j,i) = u_old(j,i) + dt*(diffusion +convection +FSI_x(j,i));

    end 
end

for i = 2: nx +1
    for j = 3:ny+1
       
        % VELOCITY INTERPOLATION
        v_e = 0.5 * (v_old(j, i) + v_old(j, i+1));
        v_w = 0.5 * (v_old(j, i) + v_old(j, i-1));
        v_n = 0.5 * (v_old(j, i) + v_old(j + 1, i));
        v_s = 0.5 * (v_old(j, i) + v_old(j - 1, i));

        u_e= 0.5 * (u_old(j-1, i+1) + u_old(j,i+1));
        u_w= 0.5 * (u_old(j-1, i) + u_old(j,i));

        % DIVERGENCE OPERATORS 
        convection = - (u_e*v_e - u_w*v_w)/dx - (v_n*v_n - v_s * v_s)/dy;
        diffusion = mu * (v_old(j,i-1) - 2.0 * v_old(j,i) + v_old(j,i+1))/dx/dx...
            + mu * (v_old(j+1,i) - 2.0 * v_old(j,i) + v_old(j-1, i))/dy/dy;
        
        %CALCULATE INTERMEDIATE VELOCITY
        v(j,i) = v_old(j,i) + dt*(diffusion +convection +FSI_y(j,i));

    end 
end



end

function [dt] = stabilityCondition(u,v,nu,nx,ny,dx)
    maxVelMag = 0.0;
    for i = 1:nx+2
        for j=1:ny+2
            velMag = sqrt( u(j,i)^2 + v(j,i)^2);
            if velMag > maxVelMag
                maxVelMag = velMag;
            end
        end
    end
    dt1 = min (0.25 * dx * dx/nu, 4.0 * nu/maxVelMag/maxVelMag );
    dt2 = 0.3 * dx/maxVelMag; % CFL stability
    dt =min(dt1,dt2);
end

function [u, v, u_old, v_old] = boundaryConditions(~, ~, u_old, v_old, ut,ub,ul,ur,vt,vb,vl,vr,nx,ny)
    u_old(:,2) = ul ;
    u_old(:,nx+2) = u_old(:, nx+1);
    u_old(ny+2,:) = 2 * ut + u_old(ny+1,:);
    u_old(1,:) = 2*ub + u_old(2,:); 

    v_old(ny+2,:) = vt;
    v_old(2,:) = vb;
    v_old(:,1) = 2.0 * vl - v_old(:,2);
    v_old(:, nx+2) = 2.0 * vr - v_old(:, nx+1);

    u = u_old;
    v = v_old;
end

function [X, X_t, X_c] = initIBM(points,radius, xCent, yCent, dx,dy)
    X = zeros(points, 2);
    X_t = zeros(points, 2);
    X_c = zeros(points, points);
    dTheta = 2* pi/ points;
    theta = 0.0;
    for j=1:points
        theta = theta +dTheta;

        x = radius * sin(theta);
        y = radius * cos (theta);

        X(j,1) = xCent + x;
        X(j,2) = yCent + y;
    end

   X_t = X;

  % CONNECTIVITY MATRIX
   e = ones(points, 1);
  X_c = spdiags ([ e 0*e e], -1:1, points, points);

  X_c(1,end) = 1;
  X_c(end,1) = 1;
end

function [f_x , f_y] = targetPoint(X,X_t, f_x, f_y)


    points = length(X(:,1));
    k_t = 100;
    for i=1:points
        f_x(i) = -k_t*(X(i,1) - X_t(i,1));
        f_y(i) = -k_t*(X(i,2) - X_t(i,2));
    end
end

function [f_x, f_y] = springsHookean(X_c, X, f_x, f_y)
points = length(X(:,1));
k_s = 20;
r_l = 0.1 ; % spring resting length

    for j=1:points
        for i=1:points
           if X_c(j,i) == 1
            x_r = X(i,1);
            x_l = X(j,1);
            y_r = X(i,2);
            y_l = X(j,2);

            tempF_x = k_s * (sqrt ((x_r - x_l)^2 + (y_r - y_l)^2) - r_l) * (x_r - x_l);
            tempF_y = k_s * (sqrt ((x_r - x_l)^2 + (y_r - y_l)^2) - r_l) * (y_r - y_l);

            f_x(j) = f_x(j) + tempF_x;
            f_y(j) = f_y(j) + tempF_y;

          end
       end
   end
end

function [ f_x, f_y] = springsTorsional(X,f_x,f_y)
    points = length ( X(:,1));
    k_b = 20;
    theta = 20.0 * pi /180;

    for i = 2:points -1 
        X_l = X(i-1,1);
        X_m = X(i,1);
        X_r = X(i+1,1);

        Y_l = X(i-1,2);
        Y_m = X(i,2);
        Y_r = X(i+1,2);

        d_lm = sqrt ((X_l - X_m)^2 + (Y_l -Y_m)^2);
        d_rm = sqrt ((X_r - X_m)^2 + (Y_r -Y_m)^2);
        C= d_lm*d_rm*sin(theta);

        f_x(i)= k_b*((X_r - X_m) * (Y_m - Y_l) - (Y_r - Y_m) * (X_m - X_l) - C) * ((Y_m - Y_l) + (Y_r - Y_m));
        f_y(i)= k_b*((X_r - X_m) * (Y_m - Y_l) - (Y_r - Y_m) * (X_m - X_l) - C) * (-(X_r - X_m) + (X_m - X_l));

        
    end
end

function [u,v,FSI_x, FSI_y, f_x, f_y] = IBM_Classic(X_c,X,X_t, u,v,nx,ny,dx,dy)

            points= length(X(:,1));
            ds = dx ;
            f_x = zeros(points, 1);
            f_y = zeros(points, 1);
            E_x = zeros(points, 1);
            E_y = zeros(points, 1);

            FSI_x = zeros(ny+2, nx+2);
            FSI_y = zeros(ny+2, nx+2);
            [f_x,f_y] = targetPoint(X,X_t,f_x,f_y);

 for i = 2: nx+1
    for j = 2:ny+1
        for k = 1:points
            tx_X = dx * (i - 2);
            ty_X = dy * (j - 2) + 0.5 * dx;

            tx_Y = dx * (i - 2) + 0.5 * dx;
            ty_Y = dy * (j - 2);

            r_x_X = abs(X(k, 1) - tx_X) / dx;  
            r_y_X = abs(X(k, 2) - ty_X) / dy;  

            r_x_Y = abs(X(k, 1) - tx_Y) / dx;  
            r_y_Y = abs(X(k, 2) - ty_Y) / dy;  
            

            if r_x_X <= 2
                phi_x = 0.25 * ( 1 + cos( pi * r_x_X/2)) ;
            else
                phi_x = 0.0;
            end
           
            if r_y_X <= 2
                phi_y = 0.25 * ( 1 + cos( pi * r_y_X/2)) ;
            else
                phi_y = 0.0;
            end
            delta = phi_x * phi_y /dx/dy;
            FSI_x(j,i) = FSI_x(j,i) + f_x(k) * delta *ds;



             if r_x_Y <= 2
                phi_x = 0.25 * ( 1 + cos( pi * r_x_Y/2)) ;
            else
                phi_x = 0.0;
            end
           
            if r_y_Y <= 2
                phi_y = 0.25 * ( 1 + cos( pi * r_y_Y/2)) ;
            else
                phi_y = 0.0;
            end
            delta = phi_x * phi_y /dx/dy;
            FSI_y(j,i) = FSI_y(j,i) + f_y(k) * delta *ds;

        end
    end 
end
end 


function [X] = updateFiberModel(X,u,v,dx,dy,dt)
    points = length (X(:,1));

    for k = 1: points
        % Look in the vicinity to interpolate velocity of the fibers 

        x_left = round(X(k,1)/dx - 2, 'TieBreaker','minusinf');
        x_right = round(X(k,1)/dx + 2, 'TieBreaker','plusinf');

        y_bot = round(X(k,2)/dy - 2, 'TieBreaker','minusinf');
        y_top = round(X(k,2)/dy + 2, 'TieBreaker','plusinf');

        u_fiber = 0.0 ;
        v_fiber = 0.0 ;

        for i = x_left:x_right
            for j=y_bot:y_top

                tx_X = dx * (i - 2);
                ty_X = dy * (j - 2) + 0.5 * dx;

                tx_Y = dx * (i - 2) + 0.5 * dx ;
                ty_Y = dy * (j - 2) ; 

                r_x_X = abs (X(k,1) - tx_X) / dx;
                r_y_X = abs (X(k,2) - ty_X) / dy;

                r_x_Y = abs (X(k,1) - tx_Y) / dx;
                r_y_Y = abs (X(k,2) - ty_Y) / dy;
            if r_x_X <= 2
                phi_x = 0.25 * (1 + cos (pi * r_x_X/2));
            else
                phi_x = 0.0 ;
            end

            if r_y_X <= 2
                phi_y = 0.25 * (1 + cos (pi * r_y_X/2));
            else
                phi_y = 0.0;
            end

            delta = phi_x * phi_y /dx/dy ; 
            u_fiber = u_fiber + u(j,i) * delta * dx* dy ;

            if r_x_Y <= 2
                phi_x = 0.25 * (1 + cos (pi * r_x_Y/2));
            else
                phi_x = 0.0 ;
            end

            if r_y_Y <= 2
                phi_y = 0.25 * (1 + cos (pi * r_y_Y/2));
            else
                phi_y = 0.0;
            end

            delta = phi_x * phi_y /dx/dy ; 
            v_fiber = v_fiber + v(j,i) * delta * dx* dy ;
            end
        end
        X(k,1) = X(k,1) + u_fiber *dt;
        X(k,2) = X(k,2) + v_fiber *dt;

    end


end

function [p, a_p]= pressureSolve(u,v,rho,nx,ny,dx,dy,dt)
    
p = zeros(ny+2, nx+2);
for i=2:nx+1
    for j = 2:ny+1
        rhs(j,i) = ((u(j, i+1) - u(j,i))/dx + (v(j+1,i)- v(j,i))/dy)/dt;
    end 
end 

 ex = ones(nx,1);
 ey = ones(ny,1);
 Ax = spdiags([ey 0*ey ey], -1:1, ny,ny)/dx/dx;
 Ay = spdiags([ex 0*ex ex], -1:1, nx,nx)/dy/dy;

 Ix = speye(ny,ny);
 Iy = speye(nx,nx);

 Iy3 = speye(nx,nx);
 Iy3(1:nx-1,1:nx-1)=0;

 a1 =kron(Iy,Ax);
 a2 =kron(Ay,Ix);

 A3 = a1 + a2; 
 A4 = A3;

 middleCoeff = diag(sum(A4));

 A5 = A4 - middleCoeff;

 %BOUNDARY CONDITIONS
 Ax2 = spdiags([0*ey -ey 0*ey], -1:1, ny,ny)/dx/dx;
 Ax2(1,1) = -ey(1)/dx/dx;
 Ax2(ny,ny) = -ey(ny)/dx/dx;
 Iy2 = speye(nx,nx);
 Iy2(2:nx,2:nx) = 0;

 Ax22 = spdiags([0*ey -ey 0*ey], -1:1, ny,ny)/dx/dx;
 Ax22(ny,ny)= -ey(ny)/dx/dx; 

 a3 = kron(Iy2, Ax2)/ rho;
 a4 = kron(Iy3, Ax22) / rho;

 A6 = A5;
 A6 = A5 + a3 +a4; 

 b = zeros(ny,nx);
 for i =2:nx+1
     for j=2:ny+1
         b(j-1,i-1) = rhs(j,i);
     end
 end
 
 b2 = reshape(b,[ny*nx,1]);

 x2= A6\b2;
 x= reshape(x2, [ny,nx]);

     for i=2:nx+1
        for j=2:ny+1
         p(j,i) = x(j-1,i-1);
        end
    end
    a_p=1;
end

function [u,v,u_old, v_old] = accel (p,u, v ,rho, nx,ny,dx,dy,dt)
    for i = 3:nx+1
        for j=2:ny+1
            % Update u velocity 
            u(j,i) = rho * u(j,i) -dt* (p(j,i)-p(j,i-1))/dx;

            u(j,i) = u(j,i) / rho;
        end
    end

    for i=2:nx+1
        for j=3:ny+1

            v(j,i) = rho * v(j,i) -dt* (p(j,i)-p(j-1,i))/dx;

            v(j,i) = v(j,i) / rho;

            
        end
    end
    u_old =u;

    v_old = v;
end

function [psi_f,psi_old_x_f,psi_old_y_f,psiX_f,psiY_f,xCent,yCent,u,v,FSI_x,FSI_y,u_RBM,v_RBM] = conservationMomentum(FSI_x,FSI_y,psi_f,rho_f,rhoPsi,rhoL,xCent,yCent,radius,u_RBM,v_RBM,u,v,nx,ny,nx_f,ny_f,dx,dy,dx_f,dy_f,dt,t)
    u_RBM = 0.0;
    
    for i=2:nx+1
        for j=2:ny+1
            psiX(j,i) = 0.25*(psi_f(2*j,2*i-1) + psi_f(2*j-1,2*i-1) + psi_f(2*j,2*i-2) + psi_f(2*j-1,2*i-2));
        end
    end

    for i=2:nx+1
        for j=2:ny+1
    
            if psiX(j,i) > 0.0
                u(j,i) = u_RBM;
            end
        end
    end
    
    v_RBM = 0.0;

    for i=2:nx+1
        for j=2:ny+1
            psiY(j,i) = 0.25*(psi_f(2*j-1,2*i) + psi_f(2*j-1,2*i-1) + psi_f(2*j-2,2*i) + psi_f(2*j-2,2*i-1));
        end
    end

    for i=2:nx+1
        for j=2:ny+1
    
            if psiY(j,i) > 0
                FSI_y(j,i) = rhoPsi*(v_RBM - v(j,i))/dt;
                v(j,i) = v_RBM;
            end
        end
    end
end
    
    psiX = zeros(ny+2,nx+2);
    psiY = zeros(ny+2,nx+2);

    psi_old_x_f = psi_f;
    psi_old_y_f = psi_f;
    psiX_f = psi_f;
    psiY_f = psi_f;

% UTILITY FUNCTIONS

function div = calcDiv(div, u,v,nx,ny,dx,dy)
    for i = 2:nx-1
        for j=2:ny-1
            div(j,i) = (u(j,i+1) - u(j,i))/dx + (v(j+1,i)- v(j,i))/dy;
        end

    end
end

function [max,ii,jj] = maxDiv(div, nx,ny)
max = 0.0 ;
    for i=2:nx-1
        for j=2:ny-1
            if div(j,i) > max
            max = div(j,i);
            ii = i;
            jj = j;
            end
        end
    end
end

function [tau_b] = computeBedShearDepthAveraged(Ub, rhoL,Cf)
end
function [tau_c] = computeCriticalShields(rho_s, rhoL, g,d50, theta_c)
end

function [E] = computeErosionRate(tau_b,tau_c,M,nx,ny)

end

function [zb, scour] = updateBedElevation(zb,zb0,E,dt)
end
