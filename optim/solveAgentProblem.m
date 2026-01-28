function Xnext = solveAgentProblem(Xin, ik, Iik, ocean, problem, options)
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
lambda = problem.problem_data.lambda; % formation weight

step_size = options.step_size;
maxiter_agent = options.maxiter_agent;
L = options.L; % smoothness parameter for constraints

num_obs = ocean.num_obs;
x_obs = ocean.x_obs;
r_obs = ocean.r_obs;

num_en = ocean.num_ensembles;

Fn = F(:,ik);
% F_n = F(:,setdiff(1:num_agents,ik));
% FnT = kron(F(:,ik),eye(2*T));
% F_nT = kron(F(:,setdiff(1:num_agents,ik)),eye(2*T));
F_f = problem.problem_data.F_f;
b_f = problem.problem_data.b_f;
Fn_f = F_f(:,2*T*(ik-1)+1:2*T*ik);

X = Xin(:,Iik); X_ = Xin(:,setdiff(1:size(Xin,2),Iik));
for iter = 1:maxiter_agent
    % objective function (energy + formation)
    points = X;
    pointsV = reshape(X,2*T,1);
    vel = reshape(ocean.getVelocityAtPoints(points(:,1:end-1)),2*(T-1),1,num_en);
    grad_vel = ocean.computeVelGradient(points(:,1:end-1));
    
    grad_f = 0;
    % for i = 1:num_en
    %     grad_z = cellfun(@(x) x(:,:,i),grad_vel,'UniformOutput',false);  
    %     grad_f = grad_f + (1/num_en)*2*(A - [blkdiag(grad_z{:}) zeros(2*(T-1),2)]*dt)'*(A*pointsV- vel(:,:,i)*dt);
    % end
    i = randi([1 num_en],1);
    grad_z = cellfun(@(x) x(:,:,i),grad_vel,'UniformOutput',false);  
    grad_f = grad_f + (1/num_en)*2*(A - [blkdiag(grad_z{:}) zeros(2*(T-1),2)]*dt)'*(A*pointsV- vel(:,:,i)*dt);
    
    grad_f = lambda(1)*grad_f + 2*lambda(2)*Fn_f'*(F_f*reshapePoses(Xin,problem)-b_f);
    % grad_f = 2*lambda(1)*(A - [blkdiag(grad_vel{:}) zeros(2*(T-1),2)]*dt)'*(A*pointsV- vel*dt) + 2*lambda(2)*Fn_f'*(F_f*reshapePoses(Xin,problem)-b_f);
    
    % max velocity constraint
    H_gt = cell(T-1,num_en); k_gt = cell(T-1,num_en); d_gt = zeros(T-1,num_en);
    for t = 1:T-1
        At = zeros(2,2*T); At(:,2*(t-1)+1:2*t+2) = A(2*(t-1)+1:2*t,2*(t-1)+1:2*t+2);
        Bt = zeros(2,2*(T-1)); Bt(:,2*(t-1)+1:2*t) = eye(2); 
        if options.vel_constraints
            for i = 1:num_en
                grad_z = cellfun(@(x) x(:,:,i),grad_vel,'UniformOutput',false);
                H_gt{t,i} = 0.5*L*(At'*At); % (At'*At); 
                k_gt{t,i} = 2*(At - Bt*[blkdiag(grad_z{:}) zeros(2*(T-1),2)]*dt)'*(At*pointsV-Bt*vel(:,:,i)*dt) - L*(At'*At)*pointsV; % -2*At'*Bt*vel*dt;
                d_gt(t,i) = norm(At*pointsV-Bt*vel(:,:,i)*dt)^2 - k_gt{t,i}'*pointsV - 0.5*L*pointsV'*(At'*At)*pointsV - (v*dt)^2; % (vel'*(Bt'*Bt)*vel - v^2)*dt^2;
            end
        else
            grad_z = cellfun(@(x) mean(x,3), grad_vel,'UniformOutput',false);
            H_gt{t,1} = 0.5*L*(At'*At); % (At'*At); 
            k_gt{t,1} = 2*(At - Bt*[blkdiag(grad_z{:}) zeros(2*(T-1),2)]*dt)'*(At*pointsV-Bt*mean(vel,3)*dt) - L*(At'*At)*pointsV; % -2*At'*Bt*vel*dt;
            d_gt(t,1) = norm(At*pointsV-Bt*mean(vel,3)*dt)^2 - k_gt{t,1}'*pointsV - 0.5*L*pointsV'*(At'*At)*pointsV - ((v-ocean.Delta_v)*dt)^2; % (vel'*(Bt'*Bt)*vel - v^2)*dt^2;
        end
    end

    % H_gt = []; k_gt = []; d_gt = [];

    % obstacle avoidance constraint
    H_go = cell(T,num_obs); k_go = cell(T,num_obs); d_go = zeros(T,num_obs);
    for o = 1:num_obs
        for t = 1:T
            At = zeros(2,2*T); At(:,2*(t-1)+1:2*t) = eye(2);
            H_go{t,o} = 0.5*L*(At'*At);
            k_go{t,o} = 2*(At'*At)*(repmat(x_obs(:,o),T,1)-pointsV) - L*(At'*At)*pointsV;
            d_go(t,o) = (1+0.5*L)*pointsV'*(At'*At)*pointsV - x_obs(:,o)'*x_obs(:,o) + (r_obs(o)+r)^2;
        end
    end

    % agent collision avoidance constraint
    H_gi = cell(T,num_agents-1); k_gi = cell(T,num_agents-1); d_gi = zeros(T,num_agents-1);
    count = 1;
    for n = setdiff(1:num_agents,ik)
        x_neighbor = Xin(:,block_indices{n});
        for t = 1:T
            At = zeros(2,2*T); At(:,2*(t-1)+1:2*t) = eye(2);
            x_neighbor_t = x_neighbor(:,t);
            H_gi{t,count} = 0.5*L*(At'*At);
            k_gi{t,count} = 2*(At'*At)*(repmat(x_neighbor_t,T,1)-pointsV) - L*(At'*At)*pointsV;
            d_gi(t,count) = (1+0.5*L)*pointsV'*(At'*At)*pointsV - x_neighbor_t'*x_neighbor_t + 4*r^2;
        end
        count = count + 1;
    end

    cvx_begin quiet
        variable x(2*T,1)
        minimize( grad_f'*x + options.mu*(x-pointsV)'*(x-pointsV) );
        subject to
            % velocity constraint
            for t = 1:T-1
                if options.vel_constraints
                    for i = 1:num_en
                        x'*H_gt{t,i}*x + k_gt{t,i}'*x + d_gt(t,i) <= 0;
                    end
                else
                    x'*H_gt{t,1}*x + k_gt{t,1}'*x + d_gt(t,1) <= 0;
                end
            end
            % obstacle constraint
            for o = 1:num_obs
                for t = 1:T
                    x'*H_go{t,o}*x + k_go{t,o}'*x + d_go(t,o) <= 0;
                end
            end
            % agent collision constraint
            for n = 1:num_agents-1
                for t = 1:T
                    x'*H_gi{t,n}*x + k_gi{t,n}'*x + d_gi(t,n) <= 0;
                end
            end
            % boundary constraint
            x(1:2) == start{ik}; x(end-1:end) == goal{ik};
    cvx_end      
    alpha = step_size/sqrt(iter);
    % update step      
    X = (1-alpha)*X + alpha*reshape(x,2,T);
    Xin(:,Iik) = X;
end

Xnext = Xin;
Xnext(:,Iik) = X;

% cvx_problem.objective = 0;
% cvx_problem.constraints = 0;

% write plotting function for visualization

end