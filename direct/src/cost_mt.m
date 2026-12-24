function [J, gradJ] = cost_mt(Y, p)
iu = (p.nz + (1:p.nu))' + (p.nz + p.nu)*(0:p.N-2);   % input indices, nu x (N-1)
dU = diff(Y(iu), 1, 2);
J = Y(end) + p.w_du*sum(dU(:).^2);
gradJ = zeros(numel(Y), 1);
gradJ(iu) = 2*p.w_du*([zeros(p.nu,1), dU] - [dU, zeros(p.nu,1)]);
gradJ(end) = 1;
end