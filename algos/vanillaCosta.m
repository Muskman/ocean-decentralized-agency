function [Xout, fVal, gradnorms, constraints] = vanillaCosta(ocean, problem, Xinit, options)
    % for repeatable experiments
    % rng(0);
    
    % read problem
    num_agents = problem.num_agents;
    
    for n = 1:num_agents
        my_indices = [];
        for ii = problem.blocks{n}
            first = (ii-1)*1+1;
            last  = ii*1;
            my_indices = [my_indices first:last];
        end
        block_indices{n} = my_indices;
    end
    problem.block_indices = block_indices;
    
    
    %% begin iteration
    % current belief of the world for all robots
    costs = ocean.cost_fn(Xinit, problem);
    gradnorms = ocean.gradnorm_fn(Xinit, problem);
    
    % estimate to output
    Xout = Xinit; 
    XEst = Xinit;
    
    % count of number of updates
    num_updates = 1;
    
    for iter = 2 : options.maxiter + 1
        % solve for all agents
        num_updates = num_updates + 1; 
        
        % initialize
        Xin = XEst;
        
        % Apply centralized SCA
        % Xnext = ApplyRiemannianCoordinateDescent(Q, Xin, Iik, d, options.stepsize);
        Xnext = solveFullProblem(Xin, ocean, problem, options);
        
        %% Save and evaluate 
        XEst = Xnext;
        
        % world belief
        Xout = Xnext;
        costs(iter) = ocean.cost_fn(Xout, problem);
        gradnorms(iter) = ocean.gradnorm_fn(Xout, problem);
                            
        if options.verbose && mod(iter, 1) == 0
           fprintf('iter %i | cost = %.3g | gradnorm = %.3g \n', iter, costs(iter), gradnorms(iter)); 
        end
    end
    
    fVal = ocean.cost_fn(Xout,problem);
    [constraints, constraints_eq] = ocean.constraint_fn(Xout, problem, options.vel_constraints);
    constraints = norm(double(constraints>0)) + norm(constraints_eq);
    
    end