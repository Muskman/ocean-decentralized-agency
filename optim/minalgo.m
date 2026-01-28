function xk = minalgo(X,ocean,problem,objective_weight,vel_constraints)

    T = problem.T; 
    N = problem.num_agents;
            
    if objective_weight == 0
        % solve the feasibility problem
        energy_fun = @(x) zero_fn(x);
    elseif objective_weight == 1
        % solve problem with objective
        energy_fun = @(x) ocean.cost_fn(x, problem);
        % energy_fun = @(x) minObj(x,N,K,T,std_noise,opts);
    end
    
    % lb = -2.5*ones(2,N*T); ub = 2.5*ones(2,N*T);
    lb = [ocean.X_lim(1); ocean.Y_lim(1)]*ones(1,N*T); ub = [ocean.X_lim(2); ocean.Y_lim(2)]*ones(1,N*T);
    A = []; b = []; Aeq = []; beq = [];
    % nonlcon = @(x) minConstr(x,N,T,x_obs,r_obs+r_a,opts);
    nonlcon = @(x) ocean.constraint_fn(x, problem, vel_constraints);    
    
    options = optimoptions('fmincon','Display','iter','Algorithm','interior-point','MaxFunctionEvaluations',8e3,'EnableFeasibilityMode',true,'SubproblemAlgorithm','cg');
    % options = optimoptions('fmincon','SpecifyObjectiveGradient',true,'Display','iter','Algorithm','interior-point','MaxFunctionEvaluations',5e3,'EnableFeasibilityMode',true,'SubproblemAlgorithm','cg');
    
    xk = fmincon(energy_fun,X,A,b,Aeq,beq,lb,ub,nonlcon,options);
end


function [cost, grad_cost] = zero_fn(x)
    cost = 0;
    grad_cost = zeros(size(x));
end 





    