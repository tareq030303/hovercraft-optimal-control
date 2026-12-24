%% HOVERCRAFT OPTIMAL CONTROL 
% Engineers45
clear all
close all
clc

%% Parameters
% Model parameters
nz = 6;              % Number of states (x, y, v, phi, theta, omega)
nu = 2;              % Number of inputs (u1, u2)
r = 1;               % [m] Obstacle radius
l = 5;               % [m]
m = 250;             % [kg]
cv = 60;             % [N*s / m]
ctheta = 40;         % [N*m*s / rad]
J_inertia = 150;     % [kg * m^2]
sigma = 0.2;   
alpha = 1/(sigma*sqrt(2*pi));

% Obstacle position
xc = 5; 
yc = 5;

% Time parameters (for Euler integration)
N  = 101;             % Number of time intervals / nodes
t0 = 0;               % Initial time
tf = 15;               % Final time
h  = (tf - t0)/(N-1); % Discretization step

% Initial and final conditions
z0 = [0; 0; 1; pi/4; 0; 0.01];        
zf = [10; 10; 1; pi/6; pi/3; 1];

% Weights and penalty coefficient
W = diag([1/30^2, 1/25^2])*0.01; % HP: maximum thrust 
P = diag([
    5;                 % x
    5;                 % y
    5;                 % v 
    1;                 % phi
    1;                 % theta
    1                  % omega
    ]);


%% Define the dynamics and the cost functional
% Input relations: u(1) = u1, u(2) = u2 -> T = u(1)+u(2), tau = u(2)-u(1)
f = @(z, u) [ 
            z(3) * cos(z(4)); 
            z(3) * sin(z(4));
            ((u(1) + u(2))*cos(z(5) - z(4)) - cv * z(3))/m;
            ((u(1) + u(2))*sin(z(5) - z(4)))/(m * z(3));
            z(6);
            (l*(u(2) - u(1)) - ctheta*z(6))/J_inertia
            ]; 

% Gaussian constraint of the system (obstacle penalty)
penalty = @(z) alpha * exp((r^2 - (z(1) - xc)^2 - (z(2) - yc)^2) / sigma);

% Cost deriving from the motor + obstacle penalty
lagrangian = @(z, u) 0.5 * (W(1,1) * u(1)^2 + W(2,2) * u(2)^2) + penalty(z);

% Define the Mayer cost
mayer = @(z) 0.5 * (z - zf)' * P * (z - zf); 

% =========================================================================
% Symbolic computation of Jacobians and Gradients
% Here we define symbolic variables to automatically compute the derivatives 
% required by fmincon to evaluate objective and constraint gradients.
% =========================================================================
syms x_sym y_sym v_sym phi_sym theta_sym omega_sym real
syms u1_sym u2_sym real

z_sym = [x_sym; y_sym; v_sym; phi_sym; theta_sym; omega_sym];
u_sym = [u1_sym; u2_sym];

% Symbolic dynamics
f_sym = [
    z_sym(3) * cos(z_sym(4));
    z_sym(3) * sin(z_sym(4));
    ((u_sym(1) + u_sym(2))*cos(z_sym(5) - z_sym(4)) - cv * z_sym(3))/m;
    ((u_sym(1) + u_sym(2))*sin(z_sym(5) - z_sym(4)))/(m * z_sym(3));
    z_sym(6);
    (l*(u_sym(2) - u_sym(1)) - ctheta*z_sym(6))/J_inertia
];

% Symbolic costs
penalty_sym = alpha * exp((r^2 - (z_sym(1) - xc)^2 - (z_sym(2) - yc)^2) / sigma);
lagrangian_sym = 0.5 * (W(1,1) * u_sym(1)^2 + W(2,2) * u_sym(2)^2) + penalty_sym;
mayer_sym = 0.5 * (z_sym - zf)' * P * (z_sym - zf);

% Compute analytical Jacobians and Gradients
z_jac_sym = jacobian(f_sym, z_sym);
u_jac_sym = jacobian(f_sym, u_sym);
grad_lagrangian_z_sym = jacobian(lagrangian_sym, z_sym);
grad_lagrangian_u_sym = jacobian(lagrangian_sym, u_sym);
grad_mayer_z_sym = jacobian(mayer_sym, z_sym);

% Convert symbolic expressions to anonymous functions for fast evaluation
z_jac = matlabFunction(z_jac_sym, 'Vars', {z_sym, u_sym});
u_jac = matlabFunction(u_jac_sym, 'Vars', {z_sym, u_sym});
grad_lagrangian_z = matlabFunction(grad_lagrangian_z_sym, 'Vars', {z_sym, u_sym});
grad_lagrangian_u = matlabFunction(grad_lagrangian_u_sym, 'Vars', {z_sym, u_sym});
grad_mayer_z = matlabFunction(grad_mayer_z_sym, 'Vars', {z_sym});
% =========================================================================

%%  Define the DECISION VECTOR "z_decision" and parameters
z0_decision = zeros((N-1)*(nz + nu) + nz, 1);      
for ii = 0:N-1 
    z_interp = z0 + (ii/(N-1))*(zf - z0); 
    z0_decision((1 + ii*(nu + nz)):(nz + ii*(nu + nz))) = z_interp; 
end

param.N   = N;
param.nz  = nz;
param.nu  = nu;
param.h   = h;
param.f   = f;                  
param.z0  = z0;
param.lagrangian = lagrangian;
param.mayer = mayer;

% Jacobians 
param.z_jac = z_jac;
param.u_jac = u_jac;

% Gradients
param.mayer_jac_z = grad_mayer_z;
param.lagrangian_jac_z = grad_lagrangian_z;
param.lagrangian_jac_u = grad_lagrangian_u;

%%  Define the values in discrete form (First discretize)
% MaxFunctionEvaluations is defining the number of iterations desired
options = optimoptions('fmincon', 'Algorithm', 'sqp', 'Display', 'iter', 'MaxFunctionEvaluations', 1e5, 'SpecifyObjectiveGradient', true, 'SpecifyConstraintGradient', true); 
    
% the values below can be modified to change how fmincon evolves
% 'OptimalityTolerance', 1e-4, ...      % Tolerance for the First-order optimality 
% (default 1e-6) 'StepTolerance', 1e-6);          % Tolerance for the Norm of step (default 1e-6) 

% Define objective function and non-linear constraints
ObjFun = @(z_decision) cost_function(z_decision, param);
NLcon  = @(z_decision) constraint_function(z_decision, param);

% =========================================================================
% Bounds definition
% These bounds are crucial to prevent division by zero in the dynamics 
% (e.g. dividing by v) and to limit the maximum thrust.
% =========================================================================
z_lb = [-30;      % x
        -30;      % y
        0.1;    % v
        -2*pi;  % phi
        -2*pi;  % theta
        -100     % omega
        ]; % v >= 0.1 m/s to prevent division by 0
z_ub = [ 30;    % x
        30;     % y
        70;     % v
        2*pi;   % phi
        2*pi;   % theta
        100];    % omega

u_lb = [0; 0];                                % Non-negative thrust
u_ub = [50; 50];                             % Maximum thrust limits

lb = zeros((N-1)*(nz + nu) + nz, 1);
ub = zeros((N-1)*(nz + nu) + nz, 1);

for ii = 0:N-2
     lb((1 + ii*(nu + nz)):(nz + ii*(nu + nz))) = z_lb;
     ub((1 + ii*(nu + nz)):(nz + ii*(nu + nz))) = z_ub;
     lb((1 + nz + ii*(nu + nz)):(nz + nu + ii*(nu + nz))) = u_lb;
     ub((1 + nz + ii*(nu + nz)):(nz + nu + ii*(nu + nz))) = u_ub;
end
lb((1 + (N-1)*(nu + nz)):(nz + (N-1)*(nu + nz))) = z_lb;
ub((1 + (N-1)*(nu + nz)):(nz + (N-1)*(nu + nz))) = z_ub;
% =========================================================================

%% Optimize the problem (Then optimize)
% Solve NONLINEAR PROGRAMMING PROBLEM
[z_opt_decision, J_opt] = fmincon(ObjFun, z0_decision, [], [], [], [], lb, ub, NLcon, options);
% [z_opt_decision, J_opt] = fmincon(ObjFun, z0_decision, [], [], [], [], [], [], NLcon, options);


%% Unpack and Plot the results
% Initialize the optimal values 
z_opt = zeros(nz, N);
u_opt = zeros(nu, N-1);

% Define the vector of states
for ii = 0:N-1
    z_opt(:, ii+1) = z_opt_decision((1 + ii*(nu + nz)):(nz + ii*(nu + nz)));
end

% Define the vector of inputs (up to N-1 nodes)
for ii = 0:N-2
    u_opt(:, ii+1) = z_opt_decision((1 + nz + ii*(nu + nz)):(nz + nu + ii*(nu + nz)));
end

t_grid = linspace(t0, tf, N);

%% Plot the figures
% Plot the evolution of the states
figure;
subplot(2,1,1); 
plot(t_grid, z_opt, 'LineWidth', 1.5); grid on;
ylabel('z(t) States'); 
legend('x', 'y', 'v', '\phi', '\theta', '\omega');

% Plot the evolution of the inputs
subplot(2,1,2); 
plot(t_grid(1:end-1), u_opt, 'LineWidth', 1.5); grid on;
ylabel('u(t) controls'); xlabel('Time [s]');
legend('u_1', 'u_2');

%% Plot the trajectory
% Obstacle trajectory 
figure('Name', '2D Spatial Trajectory');
plot(z_opt(1, :), z_opt(2, :), 'b-', 'LineWidth', 2); hold on; grid on;
plot(z0(1), z0(2), 'go', 'MarkerSize', 8, 'MarkerFaceColor', 'g'); % Initial point
plot(zf(1), zf(2), 'ro', 'MarkerSize', 8, 'MarkerFaceColor', 'r'); % Final point

% Drawing of the obstacle
th_circle = linspace(0, 2*pi, 100);
x_obs = xc + r * cos(th_circle);
y_obs = yc + r * sin(th_circle);
fill(x_obs, y_obs, 'r', 'FaceAlpha', 0.3, 'EdgeColor', 'r', 'LineWidth', 1.5);
xlabel('x [m]'); ylabel('y [m]');
title('Optimized 2D trajectory');
legend('Trajectory', 'Beginning (z_0)', 'Final destination(z_f)', 'Obstacle', 'Location', 'best');
axis equal;


%% MINIMUM TIME PROBLEM:  min tf
%  s.t. Euler dynamics, z(0) = z0, z(tf) = zf, bounds, obstacle as hard constraint

param.zf = zf;  
param.r = r + 0.2;  %%% WICHTIG!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
param.xc = xc;  
param.yc = yc;
param.w_du = 1e-2/u_ub(1)^2;    % tiny weight on input jumps, avoids chattering (0 = pure min tf)

% Decision vector: [z_decision; tf]
% Initial guess: linear states bent above the obstacle, half of max thrust, tf as before
Y0 = [z0_decision; tf];
ix = 1:(nz+nu):numel(z0_decision);                       % indices of x (y = ix+1)
bend = 2*sin(pi*(0:N-1)'/(N-1));
Y0(ix)   = Y0(ix)   - bend;
Y0(ix+1) = Y0(ix+1) + bend;
Y0([ix(1:end-1)+nz, ix(1:end-1)+nz+1]) = u_ub(1)/2;

lb_mt = [lb; 1];                                         % 1 <= tf <= 30 s
ub_mt = [ub; 30];
options_mt = optimoptions(options, 'MaxIterations', 1000);

ObjFun_mt = @(Y) cost_mt(Y, param);
NLcon_mt  = @(Y) constraint_mt(Y, param);
Y_opt = fmincon(ObjFun_mt, Y0, [], [], [], [], lb_mt, ub_mt, NLcon_mt, options_mt);
tf_min = Y_opt(end);

%% Unpack and Plot the minimum time results
Z_mt = reshape([Y_opt(1:end-1); zeros(nu,1)], nz+nu, N); % pad the missing last input
z_mt = Z_mt(1:nz, :);
u_mt = Z_mt(nz+1:end, 1:N-1);
t_mt = linspace(t0, t0 + tf_min, N);
fprintf('Minimum time: tf = %.3f s (fixed-time case: %.1f s)\n', tf_min, tf);

figure('Name', 'Minimum time - states and inputs');
subplot(2,1,1);
plot(t_mt, z_mt, 'LineWidth', 1.5); grid on;
ylabel('z(t) States');
legend('x', 'y', 'v', '\phi', '\theta', '\omega');
subplot(2,1,2);
plot(t_mt(1:end-1), u_mt, 'LineWidth', 1.5); grid on;
ylabel('u(t) controls'); xlabel('Time [s]');
legend('u_1', 'u_2');

figure('Name', 'Minimum time - 2D trajectory');
plot(z_mt(1, :), z_mt(2, :), 'b-', 'LineWidth', 2); hold on; grid on;
plot(z_opt(1, :), z_opt(2, :), 'k--');                   % comparison with fixed time
plot(z0(1), z0(2), 'go', 'MarkerSize', 8, 'MarkerFaceColor', 'g');
plot(zf(1), zf(2), 'ro', 'MarkerSize', 8, 'MarkerFaceColor', 'r');
fill(x_obs, y_obs, 'r', 'FaceAlpha', 0.3, 'EdgeColor', 'r', 'LineWidth', 1.5);
xlabel('x [m]'); ylabel('y [m]');
title(sprintf('Minimum time trajectory (t_f = %.2f s)', tf_min));
legend('Minimum time', 'Fixed time', 'Beginning (z_0)', 'Final destination (z_f)', 'Obstacle', 'Location', 'best');
axis equal;