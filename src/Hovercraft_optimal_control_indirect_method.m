%% HOVERCRAFT OPTIMAL CONTROL PROJECT
% Tareq El Kajjyouy
% Politecnico di Milano 

close all
clear all
clc

%% Plot settings
set(groot, ...
    'defaultTextInterpreter', 'latex', ...
    'defaultAxesTickLabelInterpreter', 'latex', ...
    'defaultLegendInterpreter', 'latex', ...
    'defaultAxesFontSize', 14, ...
    'defaultLineLineWidth', 2, ...
    'defaultAxesTitleFontSizeMultiplier', 20/14, ...
    'defaultAxesTitleFontWeight', 'bold');

%% Define the parameters
% System's data
r = 1;  % [m]
l = 5; % [m]
m = 250; % [kg]
cv = 60; % [N*s / m]
ctheta = 40; % [N*m*s / rad]
J_inertia = 150; % [kg * m^2]

sigma = 0.2;
alpha = 1/(sigma*sqrt(2*pi));

% Initial and final conditions
% z = state = [x, y, v, phi, theta, omega]
z0 = [0; 0; 1; pi/4; 0; 0.1];        
zf = [10; 10; 1; pi/4; pi/4; 1];
xc = (z0(1) + zf(1)) / 2;
yc = (z0(2) + zf(2)) / 2;


% Weights and penalty coefficient
W = diag([1/100^2, 1/40^2])*0.01; % HP: maximum thrust 
P = diag([
    1; % x
    1; % y
    10;                % v 
    1;                 % phi
    1;                 % theta
    1                  % omega
    ]);


% Variables for loop and LBFGS algorithm
max_iter = 300; % maximum number of iterations
step1 = 1e-3; % speed of control adjustment (gradient descent method) (i.e. our tau)
step2 = 0.3; % speed of control adjustment (LBFGS algorithm)
eps = 1e-2; % exit tolerance condition
mem = 5; % mem-step memorized (LBFGS algorithm) 

% Initialize variables for LBFGS algorithm
S_u=[];
Y_u=[];
g_old=0;
u_old=0;

%% Define the variables
% States of the system
syms x y theta phi omega v real
z = [x; y; v; phi; theta; omega];

% Input of the system - T and tau are defined by the problem as such
syms u1 u2 real
u = [u1; u2];
T = u1 + u2;
tau = u2 - u1;

% Define the Lagrange multipliers
syms lmb1 lmb2 lmb3 lmb4 lmb5 lmb6 real
lmb = [lmb1; lmb2; lmb3; lmb4; lmb5; lmb6];

% Define the parameters (IT MIGHT BECOME USEFUL)
% syms m w1 w2 alpha xc yc r sigma real
% syms x_f y_f real
% syms P11 P22 P33 P44 P55 P66 real


%% Define the dynamics and cost functional
% State equations dot_z = f(z, u)
f = [v * cos(phi); 
     v * sin(phi);
     (T*cos(theta - phi)- cv * v)/m;
     (T*sin(theta - phi))/(m*v);
     omega;
     (l*tau - ctheta*omega)/J_inertia]; % there's no "@", so it is not seen as a function.

% Gaussian constraint of the system 
penalty = alpha * exp((r^2 - (x - xc)^2 - (y - yc)^2) / sigma);

% Cost deriving from the motor
lagrangian = 1/2 * (W(1, 1) * u1^2 + W(2, 2) * u2^2) + penalty;

% Mayer value (i.e. terminal cost, penalty for the end) => distance of =!
% Take care of dimensioning problem ("apple and orange")
% It has to be positive definite
% pvalue = 60;
% P = diag([pvalue, pvalue, pvalue, 2*pi, 2*pi, pvalue]);  
% mayer = 1/2 * (z - zf)' * P * (z - zf); % WE NEED TO HIGHLIGHT THAT IT IS z (at final time instant)

%% Development of Hamiltonian and determination of optimality condition
% The Hamiltonian is needed in order to find the optimum
hamiltonian = lagrangian + lmb' * f; % H(z, u, lambda) = L(z, u) + lambda^T * f(z, u)

% 1. Calculate the derivative lambda_dot = - dH/dz
dH_dz = jacobian(hamiltonian, z)';           % The function is only one, and the variables are more. As a result, I am expecting to obtain a vector of derivatives.
lmb_dot = -dH_dz;

% This will NOT be used here! we need to apply it only after the definition of x* (i.e the forward integration)
% 2. Calculate the value of lambda_f, i.e. lambda(t_f) = d(phi)/dz
% lmb_tf = jacobian(mayer, z)';                % The output is again a vector.

% This will NOT be used here! we need to apply it only after the definition of lambda* (i.e the backward integration)
% 3. Calculate the derivative dH/du
% dH_du = jacobian(hamiltonian, u)';           % The output is again a vector.

%% Discretize the time
% Define time and starting u
t0 = 0; % [s]
t1 = 15; % [s]
N = 10*t1;
Tu = linspace(t0, t1, N)'; % define the temporal discretized vector associated to u
time = linspace(t0, t1, N)'; % time discretization
% u_guess = ones(2, N)/4; % staring guessed control action as null vector
u_guess = ones(N, 2)*30;
% Prepare the ODE solution
% options = odeset('RelTol', 1e-4, 'AbsTol',[1e-4 1e-4 1e-4]); % define the accuracy of the ode45 solution

for ii = 1:max_iter
    %% Forward integration
    % Apply things 
    f_num = matlabFunction(f, 'Vars', {z, u});
    u_fun = @(t) interp1(Tu, u_guess, t, 'linear', 'extrap')';
    % Integrate the equation
    ode_sys = @(t, z) f_num(z, u_fun(t));
    [t_sol, z_sol] = ode45(ode_sys, time, z0);
    
    % This solution is highly dependent on the initial conditions z0
    % and this makes sense! Indeed, the control action is null, so the system
    % is not moving. 
    % Changing z0 implies a different behavior (as we can see from the plots),
    % but changing zf is not giving any difference, since there exists no
    % input.
    
    %% Backward integration
    % Up to now, we have only integrated forward.
    % We now need to integrate backward for the lambda.
    
    % 2. Define the final lambda
    zf_sol = z_sol(end, :).';   % extract the final state condition obtained with forward integration
    lmb_tf = P*(zf_sol - zf);   % defined as the derivative of the Mayer term wrt z_sol
    % lmb_dot = -dH_dz;
    time_back = flip(time);     % inverse
    
    % Backward integration
    lmb_dot_num = matlabFunction(lmb_dot, 'Vars', {lmb, z, u}); % We added also "z" as it is lmb_dot=lmb_dot(z)
    
    % Interpolate both functions (i.e. the variables) which are inside the matlabFunction
    u_fun = @(t) interp1(Tu, u_guess, t, 'linear', 'extrap')';
    z_fun = @(t) interp1(time, z_sol, t, 'linear', 'extrap')'; % We interpolate it because we need it to do in backward
    
    % Define the ODE to be solved
    ode_back = @(t, lmb) lmb_dot_num(lmb, z_fun(t), u_fun(t));  % we define lmb and t only because: t of what we integrate, lambda is the function to integrate
    % I also impose that my function has 2 of its 3 variables set at their optimal condition (i.e. z*, u*... but u* is not guaranteed... it must be guessed)
    
    % Calculate the ODE
    [t_back, lmb_sol] = ode45(ode_back, time_back, lmb_tf);   % lmb_tf acts as an initial condition although it's a final condition (thanks to time_back)
    
    %% Define the last optimal condition
    % 3. Define the components of the last optimality condition (i.e. L_u + lmb_sol.T * B = 0)
    dL_du_sym = jacobian(lagrangian, u);
    B_sym = jacobian(f, u);
    
    % Apply again matlabFunction
    dL_du_num = matlabFunction(dL_du_sym, 'Vars', {z, u});
    B_num = matlabFunction(B_sym, 'Vars', {z, u});
    
    % Define the derivative of the Hamiltonian wrt u (we use "lmb_sol" as we found them)
    dH_du = zeros(N, 2);

    for k = 1:N
        % Be careful that t_back is reversed, we need to align lmb_sol to the time t_sol (forward)
        lmb_k = lmb_sol(N - k + 1, :)'; 
        z_k = z_sol(k, :)';
        u_k = u_guess(k, :)';
    
        dH_du(k, :) = dL_du_num(z_k, u_k) + lmb_k' * B_num(z_k, u_k); % B_num(z_k, u_k)' * lmb_k;
    end
    
    % Evaluate the norm
    dH_du_norm = norm(dH_du); % this gives us the norm 2. We must try with more norms and be able to explain why you choose one wrt others and their info.
    
    if dH_du_norm <= eps

        disp([num2str(ii), ': Optimality has been reached --> Residual: ', num2str(dH_du_norm)]);
        break

    else
        disp([num2str(ii), ': Residual (', num2str(dH_du_norm), ') > Threshold (', num2str(eps), ')']);
        
        % Extraction and interpolation of the gradient
        gk1 = interp1(t_sol, dH_du(:, 1), Tu);  % First row of our dH/du
        gk2 = interp1(t_sol, dH_du(:, 2), Tu);  % Second row of our dH/du
        gk = [gk1, gk2]; % dimension: N x 2     % Our final dH/du; it is a matrix.

        % transform matrix into a vector (from (N x 2) to (2*N x 1))
        gk_vec = gk(:);                         
        u_guess_vec = u_guess(:);

        % pk_vec = -gk_vec;
        % u_new_vec = u_guess_vec + step1 * pk_vec;
        % u_old_vec = u_guess_vec;
        % g_old_vec = gk_vec;

        % First iteration: gradient descent method
        if ii == 1
            pk_vec = -gk_vec;
            u_new_vec = u_guess_vec + step1 * pk_vec;
            u_old_vec = u_guess_vec;
            g_old_vec = gk_vec;
        else
            % From second iteration on: LBFGS algorithm
            s = u_guess_vec - u_old_vec; 
            y = gk_vec - g_old_vec; 

            curv = s' * y;
            if curv > 1e-12 
                S_u = [S_u, s];
                Y_u = [Y_u, y];

                if size(S_u, 2) > mem 
                    S_u = S_u(:, end-mem+1:end);
                    Y_u = Y_u(:, end-mem+1:end);
                end
            end

            kS = size(S_u, 2);
            k = min([kS, mem]);

            if k == 0
                pk_vec = -gk_vec;
            else
                S = S_u(:, end-k+1:end); 
                Y = Y_u(:, end-k+1:end); 
                etha = zeros(k, 1); 
                rho  = zeros(k, 1); 
                q = gk_vec;

                % First loop L-BFGS
                for j = k:-1:1
                    ys = Y(:,j)' * S(:,j);
                    rho(j) = 1 / ys;
                    etha(j) = rho(j) * (S(:,j)' * q);
                    q = q - etha(j) * Y(:,j);
                end

                gamma = (S(:,k)' * Y(:,k)) / (Y(:,k)' * Y(:,k));
                h = gamma * q;

                % Second loop L-BFGS
                for j = 1:k
                    beta = rho(j) * (Y(:,j)' * h);
                    h = h + S(:,j) * (etha(j) - beta);
                end

                pk_vec = -h;
            end

            u_old_vec = u_guess_vec;
            g_old_vec = gk_vec;
            u_new_vec = u_guess_vec + step2 * pk_vec;
        end

        % Reshape u_guess to original dimension (N x 2)
        u_guess = reshape(u_new_vec, N, 2);
    end
end

%% Plot states and control over time
figure;
subplot(3,1,1);
plot(t_sol, z_sol(:,1), 'b', t_sol, z_sol(:,2), 'c--');
ylim('padded');
grid on; ylabel('Position [m]'); legend('$x(t)$', '$y(t)$', Location='best');

subplot(3,1,2);
plot(t_sol, z_sol(:,3), 'r');
ylim('padded');
grid on; ylabel('Velocity [m/s]'); legend('$v(t)$', Location='best');

subplot(3,1,3);
plot(time, u_guess(:, 1), 'm', time, u_guess(:, 2), 'g--');
ylim('padded');
grid on; xlabel('Time [s]'); ylabel('Control Action [N]'); legend('$u_1(t)$', '$u_2(t)$', Location='best');
sgtitle(['Iteration number: ', num2str(ii), '/', num2str(max_iter)]);

figure;
subplot(3,1,1);
plot(t_sol, z_sol(:,4), 'b', t_sol, z_sol(:,5), 'c--');
ylim([0, 2*pi]);
yticks(0:pi/2:2*pi);
grid on; ylabel('Angle [rad]'); legend('$\phi(t)$', '$\theta(t)$', Location='best');

subplot(3,1,2);
plot(t_sol, z_sol(:,6), 'r');
ylim('padded');
grid on; ylabel('Angular velocity [rad/s]'); legend('$\omega(t)$', Location='best');

subplot(3,1,3);
plot(time, u_guess(:, 1), 'm', time, u_guess(:, 2), 'g--');
ylim('padded');
grid on; xlabel('Time [s]'); ylabel('Control Action [N]'); legend('$u_1(t)$', '$u_2(t)$', Location='best');
sgtitle(['Iteration number: ', num2str(ii), '/', num2str(max_iter)]);

%% Plot hovercraft path 
figure;
hold on;
grid on; axis equal;

% 1. Drawing of the constraint circle using the variables xc, yc and r defined in the workspace
theta_c = linspace(0, 2*pi, 200);
x_circle = xc + r * cos(theta_c);
y_circle = yc + r * sin(theta_c);
plot(x_circle, y_circle, 'r-');

% 2. Plot of the trajectory and of the initial/final points
plot(z_sol(:,1), z_sol(:,2), 'k:');
plot(z0(1), z0(2), 'go', 'MarkerFaceColor', 'g');
plot(zf(1), zf(2), 'ro', 'MarkerFaceColor', 'r');

% 3. Schematic drawing of the hovercraft at the initial position (z0)
x_init = z0(1); 
y_init = z0(2); 
theta_init = z0(5);

% Local coordinates of the width segment (centered in the origin, placed vertically in the local frame)
line_x_local = [0, 0];
line_y_local = [-l, l];;

% Rotation matrix based on the orientation phi_init
R_phi = [cos(theta_init), -sin(theta_init); sin(theta_init), cos(theta_init)];

% Rotation of the segment
line_rot = R_phi * [line_x_local; line_y_local];

% Translation to the initial position and drawing of the line
plot(x_init + line_rot(1,:), y_init + line_rot(2,:), 'k-');

% Arrow for the direction of motion/velocity (phi)
phi_init = z0(4);
quiver(x_init, y_init, 0.8*cos(phi_init), 0.8*sin(phi_init), 0, 'Color', [0 0.5 0], 'MaxHeadSize', 0.5);

xlabel('x [m]'); ylabel('y [m]');
legend('Constraint Circle', 'Trajectory', 'Initial position', 'Target position', 'Hovercraft Body', 'Velocity', 'Location', 'best');
title('Hovercraft Trajectory and Obstacle Constraint');
subtitle(['Iteration ', num2str(ii), '/', num2str(max_iter)]);
hold off;



%% Add a constraint 

% Define the position of the constraint
xc2 = 7; 
yc2 = 4;  

% Define the penalty
penalty2 = alpha * exp((r^2 - (z(1) - xc2)^2 - (z(2) - yc2)^2) / sigma);

% Define the lagrangian
lagrangian2 = lagrangian + penalty2;

% Define the hamiltonian
hamiltonian2 = lagrangian2 + lmb' * f;

% Solve one of the optimality solutions
lmb_dot_num2 = matlabFunction(-jacobian(hamiltonian2, z)', 'Vars', {lmb, z, u});

%% Same algorithm with the new Hamiltonian
u_guess2 = ones(N, 2)*30;
S_u = []; Y_u = [];
for ii2 = 1:max_iter
    u_fun = @(t) interp1(Tu, u_guess2, t, 'linear', 'extrap')';
    [~, z_sol2] = ode45(@(t, Z) f_num(Z, u_fun(t)), time, z0);
    z_fun = @(t) interp1(time, z_sol2, t, 'linear', 'extrap')';
    [~, lmb_sol2] = ode45(@(t, L) lmb_dot_num2(L, z_fun(t), u_fun(t)), flip(time), P*(z_sol2(end,:)' - zf));
    lmb_sol2 = flip(lmb_sol2);
    for k = 1:N
        dH_du(k,:) = dL_du_num(z_sol2(k,:)', u_guess2(k,:)') + lmb_sol2(k,:) * B_num(z_sol2(k,:)', u_guess2(k,:)');
    end
    fprintf('%d: Residual = %g\n', ii2, norm(dH_du));
    if norm(dH_du) <= eps, break, end

    % L-BFGS
    q = dH_du(:);
    if ii2 > 1
        s = u_guess2(:) - u_old;  dg = q - g_old;
        if s'*dg > 1e-12, S_u = [S_u, s]; Y_u = [Y_u, dg]; end
        if size(S_u, 2) > mem, S_u(:,1) = []; Y_u(:,1) = []; end
    end
    u_old = u_guess2(:); g_old = q;
    K = size(S_u, 2); a = zeros(K, 1);
    for j = K:-1:1
        a(j) = (S_u(:,j)'*q) / (Y_u(:,j)'*S_u(:,j));
        q = q - a(j)*Y_u(:,j);
    end
    if K > 0, q = q * (S_u(:,K)'*Y_u(:,K)) / (Y_u(:,K)'*Y_u(:,K)); end
    for j = 1:K
        q = q + S_u(:,j) * (a(j) - (Y_u(:,j)'*q) / (Y_u(:,j)'*S_u(:,j)));
    end
    if ii2 == 1, st = step1; else, st = step2; end
    u_guess2(:) = u_guess2(:) - st*q;
end

%% Define the cost, final error and distances wrt the center (data)
L_num2 = matlabFunction(lagrangian2, 'Vars', {z, u});
L_t = arrayfun(@(k) L_num2(z_sol2(k,:)', u_guess2(k,:)'), (1:N)');
e_f = z_sol2(end,:)' - zf;
J_tot = trapz(time, L_t) + 0.5 * e_f' * P * e_f
err_pos = norm(e_f(1:2))
d1 = min(hypot(z_sol2(:,1) - xc,  z_sol2(:,2) - yc))
d2 = min(hypot(z_sol2(:,1) - xc2, z_sol2(:,2) - yc2))

%% Define the plot
figure(3); hold on;
plot(xc2 + r*cos(theta_c), yc2 + r*sin(theta_c), 'm-', 'DisplayName', 'Constraint 2');
plot(z_sol2(:,1), z_sol2(:,2), 'b-', 'DisplayName', 'Trajectory with 2 constraints');
hold off;