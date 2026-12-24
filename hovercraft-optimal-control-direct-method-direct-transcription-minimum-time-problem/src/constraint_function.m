function [c, ceq, g, grad] = constraint_function(z_decision, param)
c = []; % Inequality constraints
N   = param.N;
nz  = param.nz;
nu  = param.nu;
h   = param.h;
f   = param.f; 
z0  = param.z0;

% Initialize the values
z = zeros(nz, N); 
u = zeros(nu, N-1);

% We start from u1 and z1
for ii = 0:N-1
    z(:, ii+1) = z_decision((1 + ii*(nu + nz)):(nz + ii*(nu + nz)));
end
for ii = 0:N-2
    u(:, ii+1) = z_decision((1 + nz + ii*(nu + nz)):(nz + nu + ii*(nu + nz)));
end

% Constraints on the initial conditions
ceq = zeros(N*nz, 1); 
ceq(1:nz) = z(:, 1) - z0; 

% Forward Euler implementation
for ii = 1:N-1
    ceq((1:nz) + ii*nz) = z(:, ii+1) - (z(:, ii) + h * f(z(:, ii), u(:, ii)));  
end

% Gradient of the constraint
if nargout > 2
    z_jac = param.z_jac;
    u_jac = param.u_jac;

    g = []; % Gradient of inequality constraint (empty since c = [])

    % Initialize transposed gradient of equality constraints
    % ceq has N*nz rows, z_decision has (N-1)*(nz+nu)+nz columns
    grad_ceq_T = zeros(N*nz, (N-1)*(nu+nz) + nz); 

    % 1. Derivative of initial condition: ceq(1:nz) = z(:,1) - z0
    grad_ceq_T(1:nz, 1:nz) = eye(nz);

    % 2. Derivative of dynamics (Forward Euler)
    for ii = 1:N-1
        % Row indices for the current constraint block
        idx_ceq = (1:nz) + ii*nz;

        % Column indices for the variables in z_decision
        idx_z_curr = (1:nz) + (ii-1)*(nu+nz);      % z(:, ii)
        idx_u_curr = (1:nu) + (ii-1)*(nu+nz) + nz; % u(:, ii)
        idx_z_next = (1:nz) + ii*(nu+nz);          % z(:, ii+1)

        % Evaluate Jacobians for the current step
        J_z = z_jac(z(:, ii), u(:, ii));
        J_u = u_jac(z(:, ii), u(:, ii));

        % Assign partial derivatives
        % Derivata rispetto allo stato successivo z(:, ii+1)
        grad_ceq_T(idx_ceq, idx_z_next) = eye(nz);
        % Derivata rispetto allo stato corrente z(:, ii)
        grad_ceq_T(idx_ceq, idx_z_curr) = -eye(nz) - h * J_z;
        % Derivata rispetto all'input corrente u(:, ii)
        grad_ceq_T(idx_ceq, idx_u_curr) = -h * J_u;
    end

    % Transpose to match fmincon expected format [num_decision_vars x num_constraints]
    grad = grad_ceq_T.';
else
    g = [];
    grad = [];
end
end