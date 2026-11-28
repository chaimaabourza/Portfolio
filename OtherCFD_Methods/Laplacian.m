function L = Laplacian(nx, dxi, ny, dyi)

N = nx * ny;
L = zeros(N, N);

for j = 1:ny
    for i = 1:nx

        n = i + (j - 1) * nx;

        L(n, n) = 2 * dxi^2 + 2 * dyi^2;

        % West neighbor
        if i > 1
            nw = (i - 1) + (j - 1) * nx;
            L(n, nw) = -dxi^2;
        else
            % Neumann boundary condition
            L(n, n) = L(n, n) - dxi^2;
        end

        % East neighbor
        if i < nx
            ne = (i + 1) + (j - 1) * nx;
            L(n, ne) = -dxi^2;
        else
            % Neumann boundary condition
            L(n, n) = L(n, n) - dxi^2;
        end

        % South neighbor
        if j > 1
            ns = i + (j - 2) * nx;
            L(n, ns) = -dyi^2;
        else
            % Neumann boundary condition
            L(n, n) = L(n, n) - dyi^2;
        end

        % North neighbor
        if j < ny
            nn = i + j * nx;
            L(n, nn) = -dyi^2;
        else
            % Neumann boundary condition
            L(n, n) = L(n, n) - dyi^2;
        end

    end
end

% Fix one pressure value to remove singularity
L(1, :) = 0;
L(1, 1) = 1;

% LU-style decomposition object for faster solves
%L = decomposition(L);

end