
% Constraints and their analytical gradients
function [c, ceq, gradc, gradceq] = constraint_mt(Y, p)
nz = p.nz;  nu = p.nu;  N = p.N;  n = nz + nu;
h = Y(end)/(N-1);                                    % step depends on tf
Z = reshape([Y(1:end-1); zeros(nu,1)], n, N);
z = Z(1:nz, :);  u = Z(nz+1:end, :);

% Inequality: stay outside the obstacle (c <= 0)
c = p.r^2 - (z(1,:) - p.xc).^2 - (z(2,:) - p.yc).^2;
gradc = zeros(numel(Y), N);
for k = 1:N
    gradc((k-1)*n + (1:2), k) = -2*(z(1:2,k) - [p.xc; p.yc]);
end

% Equalities: [initial condition; Euler defects; final condition]
ceq = zeros((N+1)*nz, 1);
gradceq = zeros(numel(Y), (N+1)*nz);
ceq(1:nz) = z(:,1) - p.z0;
gradceq(1:nz, 1:nz) = eye(nz);
for k = 1:N-1
    iz = (k-1)*n + (1:nz);   iu = (k-1)*n + nz + (1:nu);
    inext = k*n + (1:nz);    ie = k*nz + (1:nz);
    fk = p.f(z(:,k), u(:,k));
    ceq(ie) = z(:,k+1) - z(:,k) - h*fk;
    gradceq(iz, ie) = -(eye(nz) + h*p.z_jac(z(:,k), u(:,k)))';
    gradceq(iu, ie) = -h*p.u_jac(z(:,k), u(:,k))';
    gradceq(inext, ie) = eye(nz);
    gradceq(end, ie) = -fk'/(N-1);                   % derivative w.r.t. tf
end
ie = N*nz + (1:nz);
ceq(ie) = z(:,N) - p.zf;
gradceq((N-1)*n + (1:nz), ie) = eye(nz);
end
