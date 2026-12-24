function [J, grad_J] = cost_function(z_decision, param)
N   = param.N;
nz  = param.nz;
nu  = param.nu;
h   = param.h;
lagrangian = param.lagrangian;
mayer      = param.mayer;

% Extraction of z and u from z_decision
z = zeros(nz, N); 
u = zeros(nu, N-1);

% We start from u1 and z1
% For every state
for ii = 0:N-1
    z(:, ii+1) = z_decision((1 + ii*(nu + nz)):(nz + ii*(nu + nz)));
end
% For every input
for ii = 0:N-2
    u(:, ii+1) = z_decision((1 + nz + ii*(nu + nz)):(nz + nu + ii*(nu + nz)));
end

% Compute the summation and the final cost
J = 0;
for ii = 1:N-1
    J = J + h * lagrangian(z(:, ii), u(:, ii)); 
end
J = mayer(z(:, end)) + J; % Addition of the final cost 

% Gradient computation
if nargout > 1
    % Extract gradient functions from param
    mayer_jac_z      = param.mayer_jac_z;
    lagrangian_jac_z = param.lagrangian_jac_z;
    lagrangian_jac_u = param.lagrangian_jac_u;

    % Initialize the gradient of the objective function
    % grad_J must have the same size as z_decision: [(N-1)*(nz + nu) + nz x 1]
    grad_J = zeros(length(z_decision), 1);

    % Gradient accumulation for the Lagrangian (summation part)
    for ii = 1:N-1
        % Evaluate gradients for the current step
        grad_L_z = lagrangian_jac_z(z(:, ii), u(:, ii));
        grad_L_u = lagrangian_jac_u(z(:, ii), u(:, ii));

        % Ensure they are column vectors
        grad_L_z = grad_L_z(:);
        grad_L_u = grad_L_u(:);

        % Column indices for the variables in z_decision
        idx_z_curr = (1:nz) + (ii-1)*(nu+nz);      % indices for z(:, ii)
        idx_u_curr = (1:nu) + (ii-1)*(nu+nz) + nz; % indices for u(:, ii)

        % Add contributions to the full gradient
        grad_J(idx_z_curr) = grad_J(idx_z_curr) + h * grad_L_z;
        grad_J(idx_u_curr) = grad_J(idx_u_curr) + h * grad_L_u;
    end

    % Gradient contribution from the Mayer term (final state z(:, end))
    grad_mayer = mayer_jac_z(z(:, end));
    grad_mayer = grad_mayer(:); % Ensure column vector

    % Column indices for the final state z(:, N)
    idx_z_final = (1:nz) + (N-1)*(nu+nz);

    % Add terminal condition gradient
    grad_J(idx_z_final) = grad_J(idx_z_final) + grad_mayer;
end
end