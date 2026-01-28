function Xnext = solveFullProblem(Xin, ocean, problem, options)
% solve single agent problem using CoSTA

num_agents = problem.num_agents;
T = problem.T;
dt = problem.dt;
start = problem.start;
goal = problem.goal;
r = problem.r; v = problem.v;

block_indices = problem.block_indices;

A = problem.problem_data.A; % 2(T-1) x 2T
F = problem.problem_data.F; % m x num_agents
b = problem.problem_data.b; % 2m x 1
lambda = problem.problem_data.lambda; % cost function weight

step_size = options.step_size;
maxiter_agent = options.maxiter_agent;
L = options.L; % smoothness parameter for constraints
kb = options.kb; cb = options.cb; w = options.w;

num_obs = ocean.num_obs;
x_obs = ocean.x_obs;
r_obs = ocean.r_obs;

num_en = ocean.num_ensembles;

if (problem.formation_weight ~= 0) || problem.formation_constraint 
    F_f = problem.problem_data.F_f;
    b_f = problem.problem_data.b_f;
end

pointsIn = reshape(Xin,2*T*num_agents,1);

% max velocity constraint
H_gt = cell((T-1),num_agents); k_gt = cell((T-1),num_agents); d_gt = zeros((T-1),num_agents);
% obstacle avoidance constraint
H_go = cell(T,num_obs,num_agents); k_go = cell(T,num_obs,num_agents); d_go = zeros(T,num_obs,num_agents);
% agent collision avoidance constraint
nco = nchoosek(num_agents,2);
H_gi = cell(T,nco); k_gi = cell(T,nco); d_gi = zeros(T,nco);

Xnew = Xin; Xold = Xin;
grad_f = zeros(2*T*num_agents,1); grad_f_old = zeros(2*T*num_agents,1);

for iter = 1:maxiter_agent

    idx = randi([1 num_en],1); % sample random index of ensemble

    for ik = 1:num_agents
        Iik = block_indices{ik};

        X = Xnew(:,Iik); X_ = Xold(:,Iik);% X_ = Xnew(:,setdiff(1:size(Xnew,2),Iik));
        if (problem.formation_weight ~= 0) || problem.formation_constraint
            Fn = F(:,ik); Fn_f = F_f(:,2*T*(ik-1)+1:2*T*ik);
        end

        % objective function (energy + formation)
        points = X; points_ = X_;
        pointsV = reshape(X,2*T,1); pointsV_ = reshape(X_,2*T,1);
        vel = reshape(ocean.getVelocityAtPoints(points(:,1:end-1)),2*(T-1),1,num_en); vel_ = reshape(ocean.getVelocityAtPoints(points_(:,1:end-1)),2*(T-1),1,num_en);
        grad_vel = ocean.computeVelGradient(points(:,1:end-1)); grad_vel_ = ocean.computeVelGradient(points_(:,1:end-1));
        
        % average gradient
        % for i = 1:num_en
        %     grad_z = cellfun(@(x) x(:,:,idx),grad_vel,'UniformOutput',false);  
        %     grad_f(2*(ik-1)*T+1:2*ik*T) = grad_f(2*(ik-1)*T+1:2*ik*T) + (1/num_en)*2*(A - [blkdiag(grad_z{:}) zeros(2*(T-1),2)]*dt)'*(A*pointsV- vel(:,:,idx)*dt);
        % end
        % instance of gradient
        grad_z = cellfun(@(x) x(:,:,idx),grad_vel,'UniformOutput',false);  
        grad_f(2*(ik-1)*T+1:2*ik*T) = grad_f(2*(ik-1)*T+1:2*ik*T) + (1/num_en)*2*(A - [blkdiag(grad_z{:}) zeros(2*(T-1),2)]*dt)'*(A*pointsV- vel(:,:,idx)*dt);
        if problem.formation_weight ~= 0
            grad_f(2*(ik-1)*T+1:2*ik*T) = lambda(1)*grad_f(2*(ik-1)*T+1:2*ik*T) + 2*lambda(2)*Fn_f'*(F_f*reshapePoses(Xnew,problem)-b_f);
            % grad_f(2*(ik-1)*T+1:2*ik*T) = 2*lambda(1)*(A - [blkdiag(grad_vel{:}) zeros(2*(T-1),2)]*dt)'*(A*pointsV- vel*dt) + 2*lambda(2)*Fn_f'*(F_f*reshapePoses(Xnew,problem)-b_f);
        end
        % old gradient at current realization
        if iter > 1
            grad_z = cellfun(@(x) x(:,:,idx),grad_vel_,'UniformOutput',false);  
            grad_f_old(2*(ik-1)*T+1:2*ik*T) = grad_f_old(2*(ik-1)*T+1:2*ik*T) + (1/num_en)*2*(A - [blkdiag(grad_z{:}) zeros(2*(T-1),2)]*dt)'*(A*pointsV_- vel_(:,:,idx)*dt);
            if problem.formation_weight ~= 0
                grad_f_old(2*(ik-1)*T+1:2*ik*T) = lambda(1)*grad_f_old(2*(ik-1)*T+1:2*ik*T) + 2*lambda(2)*Fn_f'*(F_f*reshapePoses(Xold,problem)-b_f);
            end
        end

        % max velocity constraint
        % H_gt = cell(T-1,1); k_gt = cell(T-1,1); d_gt = zeros(T-1,1);
        for t = 1:T-1
            At = zeros(2,2*T); At(:,2*(t-1)+1:2*t+2) = A(2*(t-1)+1:2*t,2*(t-1)+1:2*t+2);
            Bt = zeros(2,2*(T-1)); Bt(:,2*(t-1)+1:2*t) = eye(2);             
            grad_z = cellfun(@(x) mean(x,3),grad_vel,'UniformOutput',false);
            H_gt{t,ik} = 0.5*L*(At'*At); % (At'*At); 
            k_gt{t,ik} = 2*(At - Bt*[blkdiag(grad_z{:}) zeros(2*(T-1),2)]*dt)'*(At*pointsV-Bt*mean(vel,3)*dt) - L*(At'*At)*pointsV; % -2*At'*Bt*vel*dt;
            d_gt(t,ik) = norm(At*pointsV-Bt*mean(vel,3)*dt)^2 - k_gt{t,ik}'*pointsV - 0.5*L*pointsV'*(At'*At)*pointsV - ((v-ocean.Delta_v)*dt)^2; % (vel'*(Bt'*Bt)*vel - v^2)*dt^2;
        end

        % H_gt = []; k_gt = []; d_gt = [];

        % obstacle avoidance constraint
        for o = 1:num_obs
            for t = 1:T
                At = zeros(2,2*T); At(:,2*(t-1)+1:2*t) = eye(2);
                H_go{t,o,ik} = 0.5*L*(At'*At);
                k_go{t,o,ik} = 2*(At'*At)*(repmat(x_obs(:,o),T,1)-pointsV) - L*(At'*At)*pointsV;
                d_go(t,o,ik) = (1+0.5*L)*pointsV'*(At'*At)*pointsV - x_obs(:,o)'*x_obs(:,o) + (r_obs(o)+r)^2;
            end
        end
    end

    % agent collision avoidance constraint
    count = 1;
    for i = 1:num_agents-1
        for j = i+1:num_agents
            for t = 1:T
                At = zeros(2,2*T*num_agents); At(:,2*t-1+2*(i-1)*T:2*t+2*(i-1)*T) = eye(2); At(:,2*t-1+2*(j-1)*T:2*t+2*(j-1)*T) = - eye(2);
                Pt = (At'*At);
                H_gi{t,count} = 0.5*L*Pt;
                k_gi{t,count} = -(L+2)*Pt*pointsIn;
                d_gi(t,count) = (1+0.5*L)*pointsIn'*Pt*pointsIn + 4*r^2;
            end
            count = count + 1;
        end
    end

    w = w + mean((grad_f).^2);
    eta = kb*(w^(-1/3));
    bt = cb*(eta.^2);
    
    if iter == 1
        z = grad_f;
    else
        z = grad_f + (1-bt).*(z - grad_f_old); 
    end
    
    % solving the surrogate problem
    cvx_begin quiet
        variable x(2*T*num_agents,1)
        % objective 
        minimize( z'*x + options.mu*(x-pointsIn)'*(x-pointsIn) );
        subject to
            
            for ik = 1:num_agents
                P = zeros(2*T,2*num_agents*T); P(:,2*(ik-1)*T+1:2*ik*T:2*(ik-1)*T+1:2*ik*T) = eye(2*T);
                % velocity constraint 
                for t = 1:T-1
                    x'*P'*H_gt{t,ik}*P*x + k_gt{t,ik}'*P*x + d_gt(t,ik) <= 0;
                end
                % obstacle constraint
                for o = 1:num_obs
                    for t = 1:T
                        x'*P'*H_go{t,o,ik}*P*x + k_go{t,o,ik}'*P*x + d_go(t,o,ik) <= 0;
                    end
                end
                % boundary constraint
                x(2*(ik-1)*T+1:2*(ik-1)*T+2) == start{ik}; x(2*ik*T-1:2*ik*T) == goal{ik};
            end
            
            % agent collision constraint
            count = 1;
            for i = 1:num_agents-1
                for j = i+1:num_agents
                    for t = 1:T
                        x'*H_gi{t,count}*x + k_gi{t,count}'*x + d_gi(t,count) <= 0;
                    end
                    count = count + 1;
                end
            end
            
            % formation constraint
            if problem.formation_constraint
                F_f*x == b_f;
            end

            repmat([ocean.X_lim(1); ocean.Y_lim(1)],T*num_agents,1) <= x <= repmat([ocean.X_lim(2); ocean.Y_lim(2)],T*num_agents,1);
            
    cvx_end      
    
    Xold = Xnew;
    
    % update step
    % eta = step_size/sqrt(iter);
    % eta = step_size;      
    Xnew = (1-eta)*Xnew + eta*reshape(x,2,T*num_agents);
    
    costs = ocean.cost_fn(Xnew, problem);
    gradnorms = ocean.gradnorm_fn(Xnew, problem);
    [constraint, constraint_eq] = ocean.constraint_fn(Xnew, problem, 1);
    constraints = norm(double(constraint > sqrt(eps))) + norm(constraint_eq);
                        
    if options.verbose && mod(iter, 1) == 0
       fprintf('iter %i | cost = %.3g | gradnorm = %.3g | constraints = %.3g \n', iter, costs, gradnorms, constraints); 
    end
end

Xnext = Xnew;
% Xnext(:,Iik) = X;

% cvx_problem.objective = 0;
% cvx_problem.constraints = 0;

% write plotting function for visualization
    
end