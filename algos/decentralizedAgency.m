function [Xout, fVals, gradnorms, constraints, tall] = decentralizedAgency(ocean, problem, Xinit, options)
    % for repeatable experiments
    % rng(0);
    
    % read problem
    num_agents = problem.num_agents;
    num_agecies = ocean.num_agecies;
    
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
    % estimates for all robots over all iterations
    Xlist = repmat({Xinit},num_agecies,options.maxiter + 1);
    % current belief of the world for all robots
    XEst = repmat({Xinit},num_agecies,1);
    YEst = repmat({0*Xinit},num_agecies,1);
    ZEst = repmat({0*Xinit},num_agecies,1); ZEsto = ZEst;
    piEst = repmat({Xinit},num_agecies,1);

    W = [0.8 0.1 0.1; 0.1 0.9 0; 0 0.1 0.9];

    algo_params.W = W;
    algo_params.XEst = XEst;
    algo_params.YEst = YEst;
    algo_params.ZEst = ZEst;
    algo_params.ZEsto = ZEsto;
    algo_params.piEst = piEst;
    algo_params.XEst_old = XEst;

    algo_params.XHat = XEst;
    

    % costs = ocean.cost_fn(Xinit, problem);
    fVals = zeros(options.maxiter + 1,1);
    fVals(1) = ocean.cost_fn(XEst,problem);
    
    gradnorms = zeros(options.maxiter + 1,1);
    gradnorms(1) = ocean.gradnorm_fn(XEst, problem);
    
    [constraint, constraint_eq] = ocean.constraint_fn_ag(XEst, problem, 0.5);
    constraints(1) = constraint; % sum(double(constraint>sqrt(eps))) + norm(constraint_eq);
    
    algo_params.fVals = fVals;
    algo_params.gradnorms = gradnorms;
    algo_params.constraints = constraints;

    % estimate to output
    Xout = Xinit; 

    % count of number of updates for each agent + 1
    update_agecies = zeros(num_agecies,1);

    % step sizes
    alp = options.ALPHA; bt = options.BETA;

    % count of number of updates
    num_updates = 0; tall = zeros(options.maxiter+1,1);
    t = tic; tall(1) = 0;
    
    for iter = 2 : options.maxiter + 1

        num_updates = num_updates + 1; 
        algo_params.num_updates = num_updates;

        for agency_idx = 1:num_agecies
            % select the agency (cyclically)
            % agency_idx = mod(iter,num_agecies)+1;
            update_agecies(agency_idx) = update_agecies(agency_idx) + 1; 
            
            % initialize
            Xin = XEst{agency_idx};
            
            % Solve for agency using linearized SCA
            % Xnext = ApplyRiemannianCoordinateDescent(Q, Xin, Iik, d, options.stepsize);
            [Xnext, algo_params]  = solveAgencyProblem(Xin, ocean, problem, options, algo_params, agency_idx);
            
            %% Save and evaluate 
            % XEst{agency_idx} = Xnext;
            % YEst{agency_idx} = Ynext;
            % ZEst{agency_idx} = Znext;
            % piEst{agency_idx} = Ynext - Znext;

            XEst = algo_params.XEst;
            YEst = algo_params.YEst;
            ZEst = algo_params.ZEst;
            ZEsto = algo_params.ZEsto;
            XHat = algo_params.XHat;
            piEst = algo_params.piEst;

            % costs(iter) = ocean.cost_fn(Xout, problem);
            % gradnorms(iter) = ocean.gradnorm_fn(Xout, problem);
                                
            % if options.verbose && mod(iter, 1) == 0
            %    fprintf('iter %i | cost = %.3g | gradnorm = %.3g \n', iter, costs(iter), gradnorms(iter)); 
            % end
        end
        % perform concensus
        % x update
        algo_params.XEst_old = XEst;
        XTemp = cellfun(@(a,b) a+alp*(b-a), XEst, XHat, 'UniformOutput', false);
        XEst_ = repmat({zeros(size(XEst{1}))},size(XEst));
        for agency_idx = 1:num_agecies
            for j = 1:num_agecies
                XEst_{agency_idx} = XEst_{agency_idx} + W(agency_idx,j)*XTemp{j};
            end
        end
        XEst = XEst_;

        % local gradient tracking
        % to be done inside solve agency problem for each agent

        % global gradient tracking
        YTemp =  cellfun(@(a,b,c) a+(b-c), YEst, ZEst, ZEsto, 'UniformOutput', false);
        YEst_ = repmat({zeros(size(YEst{1}))},size(YEst));
        for agency_idx = 1:num_agecies
            for j = 1:num_agecies
                YEst_{agency_idx} = YEst_{agency_idx} + W(agency_idx,j)*YTemp{j};
            end
        end
        YEst = YEst_;

        algo_params.XEst = XEst;
        algo_params.YEst = YEst;
        algo_params.ZEst = ZEst;
        algo_params.piEst = piEst;

        costs = ocean.cost_fn(XEst, problem);
        gradnorms = ocean.gradnorm_fn(XEst, problem);
        [constraint, constraint_eq] = ocean.constraint_fn_ag(XEst, problem, 0.5);
        constraints = constraint; % sum(double(constraint > sqrt(eps))) + norm(constraint_eq);

        algo_params.fVals(algo_params.num_updates+1) = costs;
        algo_params.gradnorms(algo_params.num_updates+1) = gradnorms;
        algo_params.constraints(algo_params.num_updates+1) = constraints;
        
        a = mean(cell2mat(cellfun(@(a,b) norm(a-b,"fro"), algo_params.XEst, algo_params.XEst_old, 'UniformOutput', false)));

        if options.verbose && mod(iter, 1) == 0
           fprintf('iter %i | cost = %.3g | gradnorm = %.3g | constraints = %.3g | a = %.3g \n', algo_params.num_updates, costs, gradnorms, constraints, a); 
        end

        % keyboard
        tall(iter) = toc(t);
    end

    % world belief
    Xout = XEst;
    
    fVals = algo_params.fVals;
    gradnorms = algo_params.gradnorms;
    constraints = algo_params.constraints;

    end