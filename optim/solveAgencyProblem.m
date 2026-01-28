function [Xnext, algo_params] = solveAgencyProblem(Xin, ocean, problem, options, algo_params, agency_idx)
    % solve single agent problem using CoSTA
    
    num_agents = problem.num_agents;
    num_agencies = ocean.num_agecies;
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
    
    maxiter_agent = options.maxiter_agent;
    % L = options.L; % smoothness parameter for constraints
    % kb = options.kb; cb = options.cb; w = options.w;
    
    W = algo_params.W;
    XEst = algo_params.XEst;
    YEst = algo_params.YEst;
    ZEst = algo_params.ZEst;

    XHat = algo_params.XHat;
    
    num_en = ocean.num_ensembles;
    
    if (problem.formation_weight ~= 0) || problem.formation_constraint 
        F_f = problem.problem_data.F_f;
        b_f = problem.problem_data.b_f;
    end
    
    pointsIn = reshape(Xin,2*T*num_agents,1);
    
    % max velocity constraint
    H_gt = cell((T-1),num_agents); k_gt = cell((T-1),num_agents); d_gt = zeros((T-1),num_agents);
    k_g = cell(1,num_agents);

    Xnew = Xin; Xold = algo_params.XEst_old{agency_idx};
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
            vel = reshape(ocean.getVelocityAtPointsAg(points(:,1:end-1),agency_idx),2*(T-1),1,num_en); vel_ = reshape(ocean.getVelocityAtPointsAg(points_(:,1:end-1),agency_idx),2*(T-1),1,num_en);
            grad_vel = ocean.computeVelGradientAg(points(:,1:end-1),agency_idx); grad_vel_ = ocean.computeVelGradientAg(points_(:,1:end-1),agency_idx);
            
            % instance of gradient
            grad_z = cellfun(@(x) x(:,:,idx),grad_vel,'UniformOutput',false);  
            grad_f(2*(ik-1)*T+1:2*ik*T) = grad_f(2*(ik-1)*T+1:2*ik*T) + (1/num_en)*2*(A - [blkdiag(grad_z{:}) zeros(2*(T-1),2)]*dt)'*(A*pointsV- vel(:,:,idx)*dt);
            if problem.formation_weight ~= 0
                grad_f(2*(ik-1)*T+1:2*ik*T) = lambda(1)*grad_f(2*(ik-1)*T+1:2*ik*T) + 2*lambda(2)*Fn_f'*(F_f*reshapePoses(Xnew,problem)-b_f);
                % grad_f(2*(ik-1)*T+1:2*ik*T) = 2*lambda(1)*(A - [blkdiag(grad_vel{:}) zeros(2*(T-1),2)]*dt)'*(A*pointsV- vel*dt) + 2*lambda(2)*Fn_f'*(F_f*reshapePoses(Xnew,problem)-b_f);
            end
            % old gradient at current realization
            grad_z = cellfun(@(x) x(:,:,idx),grad_vel_,'UniformOutput',false);  
            grad_f_old(2*(ik-1)*T+1:2*ik*T) = grad_f_old(2*(ik-1)*T+1:2*ik*T) + (1/num_en)*2*(A - [blkdiag(grad_z{:}) zeros(2*(T-1),2)]*dt)'*(A*pointsV_- vel_(:,:,idx)*dt);
            if problem.formation_weight ~= 0
                grad_f_old(2*(ik-1)*T+1:2*ik*T) = lambda(1)*grad_f_old(2*(ik-1)*T+1:2*ik*T) + 2*lambda(2)*Fn_f'*(F_f*reshapePoses(Xold,problem)-b_f);
            end
    
            % max velocity constraint
            % H_gt = cell(T-1,1); k_gt = cell(T-1,1); d_gt = zeros(T-1,1); 
            k_g{ik} = zeros(T-1,2*T);
            for t = 1:T-1
                At = zeros(2,2*T); At(:,2*(t-1)+1:2*t+2) = A(2*(t-1)+1:2*t,2*(t-1)+1:2*t+2);
                Bt = zeros(2,2*(T-1)); Bt(:,2*(t-1)+1:2*t) = eye(2);             
                % grad_z = cellfun(@(x) mean(x,3),grad_vel,'UniformOutput',false);
                % H_gt{t,ik} = 0.5*L*(At'*At); % (At'*At); 
                % k_gt{t,ik} = 2*(At - Bt*[blkdiag(grad_z{:}) zeros(2*(T-1),2)]*dt)'*(At*pointsV-Bt*mean(vel,3)*dt) - L*(At'*At)*pointsV; % -2*At'*Bt*vel*dt;
                k_gt{t,ik} = 2*(At'*At)*pointsV;
                k_g{ik}(t,:) = k_gt{t,ik}'; 
                d_gt(t,ik) = -0.5*k_gt{t,ik}'*pointsV - ((v-ocean.max_v)*dt)^2; % (vel'*(Bt'*Bt)*vel - v^2)*dt^2;
            end

        end

        % real max velocity constaint
        H_t = cell(T-1,1); d_t = zeros(T-1,1); 
        for t = 1:T-1
            At = zeros(1,T); At(t) = -1; At(t+1) = 1; At = kron(At,eye(2));
            H_t{t} = At'*At;
            d_t(t) = ((v-ocean.max_v)*dt)^2;
        end
    
        alp = options.ALPHA; bt = options.BETA;

        if algo_params.num_updates == 1
            ZEst = repmat({reshape(grad_f,2,T*num_agents)},num_agencies,1);
            YEst = repmat({reshape(grad_f,2,T*num_agents)},num_agencies,1);
        end

        gama = options.GAMA;

        pi_ = reshapePoses(YEst{agency_idx} - ZEst{agency_idx},problem);
        z = reshapePoses(ZEst{agency_idx},problem);
        y = reshapePoses(YEst{agency_idx},problem);
        
        % solving the surrogate problem
        cvx_begin quiet
            variable x(2*T*num_agents,1)
            % objective 
            if strcmp(options.algo,'D-SCAMPL')
                minimize ( (z+pi_)'*x + 0.5*options.mu*(x-pointsIn)'*(x-pointsIn) + gama*g_plus_new(x,pointsIn,H_t,d_t,problem) ); % + gama*g_plus(x,k_g,d_gt,problem) ); % dMLSSCA
            elseif strcmp(options.algo,'D-SMPL')
                minimize ( y'*x + (0.5/options.eta)*(x-pointsIn)'*(x-pointsIn) + gama*g_plus_new(x,pointsIn,H_t,d_t,problem) ); % + gama*g_plus(x,k_g,d_gt,problem) ); % dSMProxLinear
            elseif strcmp(options.algo,'D-MSSCA')
                minimize ( (z+pi_)'*x + 0.5*options.mu*(x-pointsIn)'*(x-pointsIn) );
            elseif strcmp(options.algo,'DEEPSTORM')
                minimize( y'*x + (0.5/options.eta)*(x-pointsIn)'*(x-pointsIn) );
            end
            subject to
                
                % formation constraint
                if problem.formation_constraint
                    F_f*x == b_f;
                end

                % boundary constraint
                for ik = 1:num_agents
                    x(2*(ik-1)*T+1:2*(ik-1)*T+2) == start{ik}; x(2*ik*T-1:2*ik*T) == goal{ik};
                end
                repmat([ocean.X_lim(1); ocean.Y_lim(1)],T*num_agents,1) <= x <= repmat([ocean.X_lim(2); ocean.Y_lim(2)],T*num_agents,1);

                if (strcmp(options.algo,'D-MSSCA') || strcmp(options.algo,'DeepSTORM'))                 
                    % for ik = 1:num_agents
                    %     % P = zeros(2*T,2*num_agents*T); P(:,2*(ik-1)*T+1:2*ik*T:2*(ik-1)*T+1:2*ik*T) = eye(2*T);
                    %     for t = 1:T-1
                    %         x(2*(ik-1)*T+1:2*(ik-1)*T+2*T)'*H_t{t}*x(2*(ik-1)*T+1:2*(ik-1)*T+2*T) - d_t(t) <= 0;
                    %     end
                    % end
                    g_quad(x,H_t, d_t, problem) <= 0;
                % else
                    % g_plus_new(x,pointsIn,H_t,d_t,problem) <= 0;
                end

        cvx_end      

        % fprintf("\n LCost = %f, gama*CV = %f", (z+pi_)'*x + options.mu*(x-pointsIn)'*(x-pointsIn), gama*g_plus(x,k_g,d_gt,problem))
        % fprintf("LCV+ = %f\n", nnz(g_lin_new(x,pointsIn,H_t,d_t,problem)>0))
        % fprintf("QCV = %f\n", nnz(g_quad(x,H_t, d_t, problem)>0))
        
        Xold = Xnew;
        
        % update step
        % eta = step_size/sqrt(iter);
        % eta = step_size;      
        % Xnew = (1-eta)*Xnew + eta*reshape(x,2,T*num_agents);
        
        % algo_params.XEst_old = algo_params.XEst;

        % if strcmp(options.algo,'dMLSSCA')
        %     % dMLSSCA
        %     XHat = XEst;
        %     XHat{agency_idx} = reshape(x,2,T*num_agents);
        %     x_ = zeros(2*T*num_agents,1);
        %     for j = 1:num_agencies
        %         x_ = x_ + W(agency_idx,j).*(reshapePoses(XEst{j},problem) + alp*(reshapePoses(XHat{j},problem) - reshapePoses(XEst{j},problem))); 
        %     end
        % else
        %     % dSMProxLinear
        %     XHat = algo_params.XHat;
        %     XHat{agency_idx} = reshape(x,2,T*num_agents);
        %     x_ = zeros(2*T*num_agents,1);
        %     for j = 1:num_agencies
        %         x_ = x_ + W(agency_idx,j)*reshapePoses(XHat{j},problem); 
        %     end
        % end
        % XEst{agency_idx} = reshape(x_,2,T*num_agents);

        XHat{agency_idx} = reshape(x,2,T*num_agents);

        % local gradient tracking
        zo = reshapePoses(ZEst{agency_idx},problem);
        z = grad_f + (1-bt).*(zo - grad_f_old);
        
        ZEsto = ZEst;
        ZEst{agency_idx} = reshape(z,2,T*num_agents); 
        
        % global gradient tracking (to be done outside in the main loop)
        % y = zeros(2*T*num_agents,1);
        % for j = 1:num_agencies
        %     y = y + W(agency_idx,j).*(reshapePoses(YEst{j},problem) + reshapePoses(ZEst{j},problem) - reshapePoses(ZEsto{j},problem)); 
        % end
        % YEst{agency_idx} = reshape(y,2,T*num_agents);

        % piEst{agency_idx} = YEst{agency_idx} - ZEst{agency_idx};
        % pi_ = reshapePoses(piEst{agency_idx},problem);

        
        algo_params.XEst = XEst;
        algo_params.YEst = YEst;
        algo_params.ZEst = ZEst;
        algo_params.ZEsto = ZEsto;
        % algo_params.piEst = piEst;
        algo_params.XHat = XHat;

        algo_params.XEst_old{agency_idx} = XEst{agency_idx};
        
        % costs = ocean.cost_fn(XEst, problem);
        % gradnorms = ocean.gradnorm_fn(XEst, problem);
        % [constraint, constraint_eq] = ocean.constraint_fn_ag(XEst, problem, 0.5);
        % constraints = sum(double(constraint > sqrt(eps))) + norm(constraint_eq);

        % algo_params.fVals(algo_params.num_updates+1) = costs;
        % algo_params.gradnorms(algo_params.num_updates+1) = gradnorms;
        % algo_params.constraints(algo_params.num_updates+1) = constraints;
                            
        % if options.verbose && mod(iter, 1) == 0
        %    fprintf('iter %i | cost = %.3g | gradnorm = %.3g | constraints = %.3g \n', algo_params.num_updates, costs, gradnorms, constraints); 
        % end
    end
    
    Xnext = Xnew;
    % Xnext(:,Iik) = X;
    
    % cvx_problem.objective = 0;
    % cvx_problem.constraints = 0;
    
    % write plotting function for visualization
        
    end

    function y = g_plus(x,k_g,d_gt,problem)
        
        num_agents = problem.num_agents; T = problem.T;
        k = []; d = []; y = [];

        for ik = 1:num_agents
            % P = zeros(2*T,2*num_agents*T); P(:,2*(ik-1)*T+1:2*ik*T:2*(ik-1)*T+1:2*ik*T) = eye(2*T);
            % k = [k; k_g{ik}*P]; d = [d; d_gt(:,ik)];

            y = [y; k_g{ik}*x(2*(ik-1)*T+1:2*(ik-1)*T+2*T)+d_gt(:,ik)];
        end

        % y = max([k*x+d;0]);
        y = max([y;0]);

    end

    function y = g_plus_new(x,xk,H_t,d_t,problem)
        
        num_agents = problem.num_agents; T = problem.T;
        y = [];
        
        for ik = 1:num_agents
            P = zeros(2*T,2*num_agents*T); P(:,2*(ik-1)*T+1:2*ik*T:2*(ik-1)*T+1:2*ik*T) = eye(2*T);
            for t = 1:T-1
                % y((ik-1)*(T-1)+t) = 2*xk(2*(ik-1)*T+1:2*(ik-1)*T+2*T)'*H_t{t}*x(2*(ik-1)*T+1:2*(ik-1)*T+2*T) - xk(2*(ik-1)*T+1:2*(ik-1)*T+2*T)'*H_t{t}*xk(2*(ik-1)*T+1:2*(ik-1)*T+2*T) - d_t(t);
                % y = [y; 2*(P*xk)'*H_t{t}*P*x - (P*xk)'*H_t{t}*P*xk - d_t(t)];
                y = [y; 2*xk(2*(ik-1)*T+1:2*(ik-1)*T+2*T)'*H_t{t}*x(2*(ik-1)*T+1:2*(ik-1)*T+2*T) - xk(2*(ik-1)*T+1:2*(ik-1)*T+2*T)'*H_t{t}*xk(2*(ik-1)*T+1:2*(ik-1)*T+2*T) - d_t(t)];
            end
        end

        y = max([y;0]);
    end

    function y = g_lin(x,k_g,d_gt,problem)
        
        num_agents = problem.num_agents; T = problem.T;
        k = []; d = [];

        for ik = 1:num_agents
            P = zeros(2*T,2*num_agents*T); P(:,2*(ik-1)*T+1:2*ik*T:2*(ik-1)*T+1:2*ik*T) = eye(2*T);
            k = [k; k_g{ik}*P]; d = [d; d_gt(:,ik)];
        end

        y = k*x+d;
    end

    function y = g_lin_new(x,xk,H_t,d_t,problem)
        
        num_agents = problem.num_agents; T = problem.T;
        y = [];
        
        for ik = 1:num_agents
            P = zeros(2*T,2*num_agents*T); P(:,2*(ik-1)*T+1:2*ik*T:2*(ik-1)*T+1:2*ik*T) = eye(2*T);
            for t = 1:T-1
                % y((ik-1)*(T-1)+t) = 2*xk(2*(ik-1)*T+1:2*(ik-1)*T+2*T)'*H_t{t}*x(2*(ik-1)*T+1:2*(ik-1)*T+2*T) - xk(2*(ik-1)*T+1:2*(ik-1)*T+2*T)'*H_t{t}*xk(2*(ik-1)*T+1:2*(ik-1)*T+2*T) - d_t(t);
                % y = [y; 2*(P*xk)'*H_t{t}*P*x - (P*xk)'*H_t{t}*P*xk - d_t(t)];
                y = [y; 2*(xk(2*(ik-1)*T+1:2*(ik-1)*T+2*T))'*H_t{t}*x(2*(ik-1)*T+1:2*(ik-1)*T+2*T) - (xk(2*(ik-1)*T+1:2*(ik-1)*T+2*T))'*H_t{t}*xk(2*(ik-1)*T+1:2*(ik-1)*T+2*T) - d_t(t)];
            end
        end
    end

    function y = g_quad(x,H_t, d_t, problem)

        num_agents = problem.num_agents; T = problem.T;
        % y = zeros(num_agents*(T-1),1); 
        y = [];
        
        for ik = 1:num_agents
            for t = 1:T-1
                % y((ik-1)*(T-1)+t) = x(2*(ik-1)*T+1:2*(ik-1)*T+2*T)'*H_t{t}*x(2*(ik-1)*T+1:2*(ik-1)*T+2*T) - d_t(t);
                y = [y; x(2*(ik-1)*T+1:2*(ik-1)*T+2*T)'*H_t{t}*x(2*(ik-1)*T+1:2*(ik-1)*T+2*T) - d_t(t)];
            end
        end
    end