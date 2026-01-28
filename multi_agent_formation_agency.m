%% multi-agent formation implementation
close all; clear; clc;

%% experiment parametrs
MAXITERS = 200; MAXITER_AGENT = 1;
ALPHA = 0.6; BETA = ALPHA^2; GAMA = 1e6;
MU = 1; ETA = 1; %0.2; 
ALGO = {'D-SCAMPL', 'D-MSSCA', 'D-SMPL', 'DEEPSTORM'};

%% simulation experiment
env_type = 'sim'; 
T = 20;
num_ensembles = 10; % number of ocean ensembles
num_agecies = 3;
% define velocity function
velocityFcn = @(x,y) oceanVelFunStoA(x,y,num_ensembles,num_agecies);
% create an OceanEnv object with custom limits and velocity function
% ocean = OceanEnv([-2.5 2.5], [-2.5 2.5], velocityFcn, num_ensembles, 50);
ocean = OceanEnvD(env_type, velocityFcn, T, num_ensembles, num_agecies);

% ocean obstacles
% ocean.num_obs = 2;
% if ocean.num_obs == 1
%     ocean.x_obs = [0.25; -0.5];
%     ocean.r_obs = 0.7;
% elseif ocean.num_obs == 2
%     % ocean.x_obs = [[100; 50], [100; 150]];
%     % ocean.r_obs = [35; 35];
%     ocean.x_obs = [[100; 50], [100; 150]];
%     ocean.r_obs = [25; 25];
% end

fprintf('Generated Ocean Environment\n')

% problem parameters
problem.num_agents = 4;                 % number of agents
problem.T = T;                          % number of waypoints
problem.Tf = 600; % 15;                 % time horizon
problem.dt = problem.Tf/problem.T;      % time resolution

problem.start = [{[20;50]};{[50;50]};{[50;20]};{[20;20]}]; 
problem.goal = [{[150;180]};{[180;180]};{[180;150]};{[150;150]}];
problem.r = 5;                          % radius of agent
problem.v = 1;                          % maximum velocity of agent

% formation parameters
problem.formation_constraint = true;
problem.formation_weight = 0;

% formation graph
g1 = [1 2 3 4]; g2 = [2 3 4 1]; G = digraph(g2,g1); F = full(incidence(G)); b = 30*[1 0; 0 -1; -1 0; 0 1];
problem.problem_data.G = G; % formation digraph
problem.problem_data.F = F; % formation graph matrix m x num_agents
problem.problem_data.b = b; % formation graph bias 2m x 1
problem.problem_data.lambda = [1 problem.formation_weight]./norm([1 problem.formation_weight]); % [energy_weight formation_weight]

T = problem.T;
problem.problem_data.F_f = kron(F,eye(2*T)); % formation graph matrix m x num_agents
problem.problem_data.b_f = reshape(repmat(b,1,T)',size(b,1)*2*T,1); % formation graph bias 2m x 1

% auxilary matrix
problem.problem_data.A = kron(-[eye(T-1) zeros(T-1,1)] + [zeros(T-1,1) eye(T-1)],eye(2));

% divide poses into blocks
for n = 1:problem.num_agents
    problem.blocks{n} = (n-1)*problem.T+1 : n*problem.T;
end

% options
options.mu = MU; options.eta = ETA;
options.ALPHA = ALPHA; options.BETA = BETA; options.GAMA = GAMA;

options.maxiter = MAXITERS;
options.maxiter_agent = MAXITER_AGENT;
options.vel_constraints = 0.5; % 1 for 'all'; % 0.5 for 'tightened'; % 0 for 'none'
options.verbose = true;
% options.algo = ALGO;

% initial guess (aStar)
t_init = tic;
[X_init, fVal_init, gradnorms_init, constraints_init] = ocean.genProbInit(problem, 0.5);
% Xinit = genProbInit(problem);
tout_init = toc(t_init);

% Optimize! IPM with velocity constraints for all ensemble members
% t_ipm = tic;
% [X_ipm, fVal_ipm, gradnorms_ipm, constraints_ipm] = ocean.solveIPM(problem, X_init, 1);
% tout_ipm = toc(t_ipm);

X_costa = cell(numel(ALGO),1);
fVals_costa = cell(numel(ALGO),1);
gradnorms_costa = cell(numel(ALGO),1);
constraints_costa = cell(numel(ALGO),1);
tall_costa = cell(numel(ALGO),1);
tout_costa = cell(numel(ALGO),1);

% Optimize! Centrally
for i = 1:numel(ALGO)
    options.algo = ALGO{i};
    fprintf("Running %s\n",options.algo);
    t_costa = tic;
    [X_costa{i}, fVals_costa{i}, gradnorms_costa{i}, constraints_costa{i}, tall_costa{i}] = decentralizedAgency(ocean, problem, X_init, options);
    tout_costa{i} = toc(t_costa);
end

fprintf('Init  | Time %.4f | Cost %.4f | Constraint %.4f\n', tout_init, fVal_init, constraints_init)
for i = 1:numel(ALGO)
    fprintf('CoSTA %s | Time %.4f | Cost %.4f | Constraint %.4f\n', ALGO{i}, tout_costa{i}, fVals_costa{i}(end), constraints_costa{i}(end))
end

% plot
ocean.plotVelocity({X_costa{1}{1},X_costa{2}{1},X_costa{3}{1},X_costa{4}{1}},ALGO,problem)

figure; hold on
for i = 1:numel(ALGO)
    plot(fVals_costa{i},'Linewidth',1.5)
    xlabel('Iterations','FontWeight','bold')
    ylabel('$\frac{1}{n} \sum_{i=1}^{n} U(x_i^t)$','Interpreter','latex')
end
legend(ALGO); set(gca, 'FontWeight', 'bold');
xlim([0 MAXITERS])

figure; hold on
for i = 1:numel(ALGO)
    plot(constraints_costa{i}(1:30),'Linewidth',2)
    xlabel('Iterations','FontWeight','bold')
    ylabel('Constraint Violation','FontWeight','bold')
end
legend(ALGO); set(gca, 'FontWeight', 'bold');
axes('Position',[0.535 0.35 0.35 0.35])
box on; hold on
for i = 1:numel(ALGO)
    plot(constraints_costa{i}(1:30),'Linewidth',2)
end
set(gca, 'YScale', 'log'); set(gca, 'FontWeight', 'bold');


figure; hold on
for i = 1:numel(ALGO)
    plot(tall_costa{i},fVals_costa{i},'Linewidth',1.5)
    xlabel('Time (s)','FontWeight','bold')
    ylabel('$\frac{1}{n} \sum_{i=1}^{n} U(x_i^t)$','Interpreter','latex')
end
legend(ALGO); set(gca, 'FontWeight', 'bold');
xlim([0 min(cellfun(@max,tall_costa))])


figure; hold on
for i = 1:numel(ALGO)
    plot(tall_costa{i}(tall_costa{i}<=100),constraints_costa{i}(tall_costa{i}<=100),'Linewidth',1.5)
    xlabel('Time (s)','FontWeight','bold')
    ylabel('Constraint Violation','FontWeight','bold')
end
legend(ALGO); set(gca, 'FontWeight', 'bold');
axes('Position',[0.535 0.35 0.35 0.35])
box on; hold on
for i = 1:numel(ALGO)
    plot(tall_costa{i}(tall_costa{i}<=80),constraints_costa{i}(tall_costa{i}<=80),'Linewidth',1.5)
end
set(gca, 'YScale', 'log'); set(gca, 'FontWeight', 'bold');
