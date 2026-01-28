% stochastic ocean environment for multi-agency simulation
classdef OceanEnvD
    properties
        env_type        % Type of environment 'real' or 'sim'
        num_agecies     % Number of acencies collaborating on the problem
        X_lim           % Limits for X-axis [X_min, X_max]
        Y_lim           % Limits for Y-axis [Y_min, Y_max]
        GridX           % X coordinates of the grid
        GridY           % Y coordinates of the grid
        VelocityFcn     % Function handle for velocity
        num_ensembles   % Number of ocean ensembles
        U               % X-component of velocity
        V               % Y-component of velocity
        U_derivatives   % Analytical derivatives of U
        V_derivatives   % Analytical derivatives of V
        max_v           % max ocean current speed
        Delta_v         % max deviation in ocean speed from mean
        % num_obs
        % x_obs
        % r_obs
        T
    end
    
    methods
        % Constructor to initialize the ocean environment
        function obj = OceanEnvD(env_type, velocityFcn, T, num_ensembles, num_agecies)
            
            obj.num_ensembles = num_ensembles;
            obj.num_agecies = num_agecies;

            if strcmp(env_type,'sim')
                obj.env_type = 'sim';
                X_lim = [1 200]; Y_lim = [1 200]; gridSize = 200;

                if nargin < 4
                    num_ensembles = 100;  % Default ensemble size
                end
                
                % Assign user-specified limits
                obj.X_lim = X_lim;
                obj.Y_lim = Y_lim;
                
                % Create a grid within the specified limits
                [obj.GridX, obj.GridY] = meshgrid(linspace(X_lim(1), X_lim(2), gridSize), ...
                                                linspace(Y_lim(1), Y_lim(2), gridSize));
                                            
                % Store the user-specified velocity function handle
                obj.VelocityFcn = velocityFcn;
                
                % Initialize the velocity field
                [obj.U, obj.V] = obj.computeVelocity();
                
                obj.max_v = max(cell2mat(cellfun(@(x,y) max(sqrt(x.^2+y.^2),[],'all'), obj.U, obj.V, "UniformOutput", false)));

                Um = cellfun(@(x) mean(x,3), obj.U, "UniformOutput", false); Vm = cellfun(@(x) mean(x,3), obj.V, "UniformOutput", false);
                Delta_U = cellfun(@(x, y) max(abs(x-y),[],'all'),obj.U,Um,"UniformOutput",false);
                Delta_V = cellfun(@(x, y) max(abs(x-y),[],'all'),obj.V,Vm,"UniformOutput",false);
                obj.Delta_v = cellfun(@(x, y) sqrt(x^2+y^2),Delta_U,Delta_V,"UniformOutput",false);
                
                % Delta_U = max(abs(obj.U-Um),[],'all'); Delta_V = max(abs(obj.V-Vm),[],'all');
                % obj.Delta_v = sqrt(Delta_U^2+Delta_V^2);
                
                % Compute symbolic derivatives of the velocity components
                obj = obj.computeSymbolicDerivatives();
                obj.T = T;
            elseif strcmp(env_type,'real')
                read_real_ocean_data;
            else
                error('Invalid environment type');
            end
        end
        
        % Method to compute velocity using the provided velocity function on grid points
        function [U, V] = computeVelocity(obj)
            % Call the velocity function provided by the user
            [U, V] = obj.VelocityFcn(obj.GridX, obj.GridY);
        end
        
        % Method to plot the velocity field
        function plotVelocity(obj, out, names, problem)
            % Create a quiver plot to visualize the velocity field
            figure; ah = axes;

            Um = cellfun(@(x) mean(x,3), obj.U, "UniformOutput", false); Vm = cellfun(@(x) mean(x,3), obj.V, "UniformOutput", false);
            % mean field over all ensembles and agencies
            Um = mean(cat(4,Um{:}),4); Vm = mean(cat(4,Vm{:}),4);
            % Um = mean(obj.U,3); Vm = mean(obj.V,3);
            mag = sqrt(Um.^2+Vm.^2);
            contourf(obj.GridX, obj.GridY,mag,'LineColor','none','HandleVisibility','off');
            
            colmap = flipud(cmap('b',100,65,5));
            caxis([0,max(max(mag))]); colormap (colmap); %parula
            
            htb = colorbar;
            htb.Label.String = 'Magnitude of ocean currents';
            htb.Label.FontWeight = 'bold';
            hold on; d = 8;
            c = quiver(obj.GridX(1:d:end,1:d:end), obj.GridY(1:d:end,1:d:end), Um(1:d:end,1:d:end), Vm(1:d:end,1:d:end),'k','LineWidth',0.8);
            
            % plotting trajectory
            T = problem.T;
            hold on; 
            % for i = 1:obj.num_obs
            %     circles(obj.x_obs(1,i), obj.x_obs(2,i), obj.r_obs(i), 'linewidth',1.5 , 'facecolor','#BC9354','HandleVisibility','off')
            % end

            p = zeros(1, length(out)); d = [0 ceil(T/2) T-1];
            for i = 1:length(out)
                X = out{i}; co = zeros(1,3); co(i) = 1; x_a = []; y_a = [];
                for j = 1:problem.num_agents
                    p(i) = plot(X(1,(j-1)*T+1:j*T),X(2,(j-1)*T+1:j*T),'LineWidth',2,'Color',co);
                    % plot(X(1,(j-1)*T+1:j*T),X(2,(j-1)*T+1:j*T),'LineWidth',2,'Color',co);
                    % plot(x_cost(2*(j-1)*T+1:2:2*j*T-1),x_cost(2*(j-1)*T+2:2:2*j*T),'LineWidth',2,'Color',[0, 1, 0])
                    % plot(x_cs(2*(j-1)*T+1:2:2*j*T-1),x_cs(2*(j-1)*T+2:2:2*j*T),'LineWidth',2,'Color','m')
                    % plot(x_minCon(2*(j-1)*T+1:2:2*j*T-1),x_minCon(2*(j-1)*T+2:2:2*j*T),'LineWidth',2,'Color','r')
                    if j==1
                        shape_str = "square";
                    else
                        shape_str = "diamond";
                    end
                    s = plot(X(1,(j-1)*T+1),X(2,(j-1)*T+1),shape_str,'MarkerEdgeColor','k','MarkerFaceColor',"y",'MarkerSize',10);
                    g = plot(X(1,j*T),X(2,j*T),shape_str,'MarkerEdgeColor','k','MarkerFaceColor',"#A2142F",'MarkerSize',10);

                    % x1 = x_cost((2*j-1)*T-1); y1 = x_cost((2*j-1)*T); u1 = diff(x_cost((2*j-1)*T-1:2:(2*j-1)*T+1)); v1 = diff(x_cost((2*j-1)*T:2:(2*j-1)*T+2));
                    % x2 = x_cs((2*j-1)*T-1); y2 = x_cs((2*j-1)*T); u2 = diff(x_cs((2*j-1)*T-1:2:(2*j-1)*T+1)); v2 = diff(x_cs((2*j-1)*T:2:(2*j-1)*T+2));
                    % q1 = quiver(x1,y1,u1,v1,'LineWidth',10,'Color',[0, 1, 0],'HandleVisibility','off'); 
                    % q2 = quiver(x2,y2,u2,v2,'LineWidth',10,'Color','m','HandleVisibility','off');

                    axis equal
                    xlabel('Distance (m)','fontweight','bold'); ylabel('Distance (m)','fontweight','bold');

                    x_a = [x_a X(1,(j-1)*T+1+d)']; y_a = [y_a X(2,(j-1)*T+1+d)'];
                    
                    % q1.NodeChildren(2).Visible = 'off';
                    % q2.NodeChildren(2).Visible = 'off';
                end

                if problem.formation_constraint || (problem.formation_weight~=0)
                    G = problem.problem_data.G;
                    for l = 1:length(d)
                        plot(G,'XData',x_a(l,:),'YData',y_a(l,:),'EdgeColor','w','LineWidth',5,'HandleVisibility','off')
                    end
                end
                
            end
            % legend({'Currents', names{:}, 'Start','Goal'},'NumColumns',2,'fontweight','bold','fontsize',8,'Location','northwest'); legend boxoff
            % keyboard
            lh = legend(ah, [c p s g],'Avg. Currents', names{:}, 'Start','Goal');
            lh.Location='NorthEast';
            lh.NumColumns = 3;
            lh.FontSize = 8;
            lh.FontWeight = 'bold';
            lh.Box = 'off';
        end
        
        % Method to update the velocity field dynamically
        function obj = updateVelocity(obj, newVelocityFcn)
            % Update the velocity function and recalculate velocity
            obj.VelocityFcn = newVelocityFcn;
            [obj.U, obj.V] = obj.computeVelocity();
            
            % Recompute the symbolic derivatives
            obj = obj.computeSymbolicDerivatives();
        end

        % Method to return velocity at specific points
        function vel = getVelocityAtPoints(obj, points)
            U_points = cell(obj.num_agecies,1);
            V_points = cell(obj.num_agecies,1);

            for j = 1:obj.num_agecies

                % Initialize velocity matrices
                U_points{j} = zeros(1,size(points, 2),obj.num_ensembles);
                V_points{j} = zeros(1,size(points, 2),obj.num_ensembles);

                % Loop over each specified point
                for i = 1:size(points, 2)
                    x = points(1, i);
                    y = points(2, i);
                    
                    % Compute velocity at the point (x, y) using the velocity function
                    [u_p, v_p] = obj.VelocityFcn(x, y);
                    U_points{j}(1,i,:) = u_p{j};
                    V_points{j}(1,i,:) = v_p{j};
                end
            end
            vel = [U_points; V_points];
        end

        % Method to return velocity at specific points for specific agency
        function vel = getVelocityAtPointsAg(obj, points, agency_id)
            
            % Initialize velocity matrices
            U_points = zeros(1,size(points, 2),obj.num_ensembles);
            V_points = zeros(1,size(points, 2),obj.num_ensembles);

            % Loop over each specified point
            for i = 1:size(points, 2)
                x = points(1, i);
                y = points(2, i);
                
                % Compute velocity at the point (x, y) using the velocity function
                [u_p, v_p] = obj.VelocityFcn(x, y);
                U_points(1,i,:) = u_p{agency_id};
                V_points(1,i,:) = v_p{agency_id};
            end
            
            vel = [U_points; V_points];
        end
        
        % Method to compute the symbolic derivatives of the velocity field
        function obj = computeSymbolicDerivatives(obj)
            syms x y
            
            % Create symbolic expressions for the velocity function
            [U_sym, V_sym] = obj.VelocityFcn(x, y);

            dUdx_sym = cell(obj.num_agecies,1);
            dUdy_sym = cell(obj.num_agecies,1);
            dVdx_sym = cell(obj.num_agecies,1);
            dVdy_sym = cell(obj.num_agecies,1);

            % Compute the symbolic derivatives of U and V with respect to x and y
            for j = 1:obj.num_agecies
                for i = 1:obj.num_ensembles
                    dUdx_sym{j,1}(:,:,i) = gradient(U_sym{j}(:,:,i), x);
                    dUdy_sym{j,1}(:,:,i) = gradient(U_sym{j}(:,:,i), y);
                    dVdx_sym{j,1}(:,:,i) = gradient(V_sym{j}(:,:,i), x);
                    dVdy_sym{j,1}(:,:,i) = gradient(V_sym{j}(:,:,i), y);
                end
            
                % Convert the symbolic expressions to function handles
                obj.U_derivatives.dUdx{j,1} = matlabFunction(dUdx_sym{j}, 'Vars', {x, y});
                obj.U_derivatives.dUdy{j,1} = matlabFunction(dUdy_sym{j}, 'Vars', {x, y});
                obj.V_derivatives.dVdx{j,1} = matlabFunction(dVdx_sym{j}, 'Vars', {x, y});
                obj.V_derivatives.dVdy{j,1} = matlabFunction(dVdy_sym{j}, 'Vars', {x, y});
            end
        end

        % Method to compute the functional derivatives of the real velocity field
        function obj = computeRealDerivatives(obj)
            
            [dx, ~] = gradient(obj.GridX); [~, dy] = gradient(obj.GridY);
            [dUdx, dUdy] = gradient(obj.U); 
            [dVdx, dVdy] = gradient(obj.V);

            dUdx = dUdx./dx;
            dUdy = dUdy./dy;
            dVdx = dVdx./dx;
            dVdy = dVdy./dy;
            
            % Compute the derivatives function of U and V with respect to x and y
            obj.U_derivatives.dUdx = @(x,y) interp2(obj.GridX, obj.GridY, dUdx, x, y, "cubic");
            obj.U_derivatives.dUdy = @(x,y) interp2(obj.GridX, obj.GridY, dUdy, x, y, "cubic");
            obj.V_derivatives.dVdx = @(x,y) interp2(obj.GridX, obj.GridY, dVdx, x, y, "cubic");
            obj.V_derivatives.dVdy = @(x,y) interp2(obj.GridX, obj.GridY, dVdy, x, y, "cubic");

        end

        
        % Method to compute the gradient of the velocity field using analytical derivatives
        function grad = computeVelGradient(obj, points)
            % Initialize gradient matrices
            grad = cell(1, size(points, 2));
            
            % Loop over each specified point
            for i = 1:size(points, 2)       
                x = points(1,i);
                y = points(2,i);
                
                % Compute the gradient at the point (x, y) using the symbolic derivatives
                dUdx = obj.U_derivatives.dUdx(x, y);
                dUdy = obj.U_derivatives.dUdy(x, y);
                dVdx = obj.V_derivatives.dVdx(x, y);
                dVdy = obj.V_derivatives.dVdy(x, y);

                grad{i} = [dUdx, dVdx; dUdy, dVdy];
            end
            % idx = randi([1,obj.num_ensembles],1); % random realization of ensemble
            % grad_z = cellfun(@(x) x(:,:,idx),grad,'UniformOutput',false);  
            % grad = blkdiag(grad_z{:}); % an instance of ocean gradient at the random realization
        end

        % Method to compute the gradient of the velocity field using analytical derivatives for specific agency
        function grad = computeVelGradientAg(obj, points, agency_id)
            % Initialize gradient matrices
            grad = cell(1, size(points, 2));
            
            % Loop over each specified point
            for i = 1:size(points, 2)       
                x = points(1,i);
                y = points(2,i);
                
                % Compute the gradient at the point (x, y) using the symbolic derivatives
                dUdx = obj.U_derivatives.dUdx{agency_id}(x, y);
                dUdy = obj.U_derivatives.dUdy{agency_id}(x, y);
                dVdx = obj.V_derivatives.dVdx{agency_id}(x, y);
                dVdy = obj.V_derivatives.dVdy{agency_id}(x, y);

                grad{i} = [dUdx, dVdx; dUdy, dVdy];
            end
            % idx = randi([1,obj.num_ensembles],1); % random realization of ensemble
            % grad_z = cellfun(@(x) x(:,:,idx),grad,'UniformOutput',false);  
            % grad = blkdiag(grad_z{:}); % an instance of ocean gradient at the random realization
        end

        % cost function for a trajectory
        function [costs, grad_cost] = cost_fn(obj, X, problem)
            % included all ensemble data as well
            costs = 0; grad_cost = zeros(numel(X{1}),1); T = problem.T; dt = problem.dt; A = problem.problem_data.A; num_en = obj.num_ensembles;
            for j = 1:obj.num_agecies
                for n = 1:problem.num_agents
                    points = X{j}(:,(n-1)*T+1:n*T); T = size(points,2);
                    costs = costs + (1/obj.num_agecies)*mean(sum(vecnorm(diff(points,1,2) - getVelocityAtPointsAg(obj, points(:,1:end-1),j)*dt,2,1)))./dt;
                    
                    grad = computeVelGradientAg(obj, points(:,1:end-1),j); vel = reshape(getVelocityAtPointsAg(obj, points(:,1:end-1),j),2*(T-1),1,num_en);
                    for i = 1:num_en
                        grad_z = cellfun(@(x) x(:,:,i),grad,'UniformOutput',false);  
                        grad_cost(2*(n-1)*T+1:2*n*T) = grad_cost(2*(n-1)*T+1:2*n*T) + (1/obj.num_agecies)*(1/num_en)*(2*(A - [blkdiag(grad_z{:}) zeros(2*(T-1),2)]*dt)'*(A*reshape(points,2*T,1)- vel(:,:,i)*dt));
                    end
                end
            end

            costs = costs/obj.num_agecies;
            grad_cost = grad_cost/obj.num_agecies;
            
            if problem.formation_weight ~= 0
                F_f = problem.problem_data.F_f; b_f = problem.problem_data.b_f; lambda = problem.problem_data.lambda; 
                costs =  lambda(1)*costs + lambda(2)*norm(F_f*reshapePoses(X,problem) - b_f);
                grad_cost = lambda(1)*grad_cost + lambda(2)*(2*F_f'*(F_f*reshapePoses(X,problem)-b_f));
            end

            grad_cost = reshape(grad_cost,size(X{1}));
        end

        % gradientNorm of cost function for a trajectory
        function gradnorm = gradnorm_fn(obj, X, problem)
            % include ensemble data as well
            gradnorm = 0; T = problem.T; dt = problem.dt; A = problem.problem_data.A; num_en = obj.num_ensembles;
            for j = 1:obj.num_agecies
                for n = 1:problem.num_agents
                    points = X{j}(:,(n-1)*T+1:n*T); T = size(points,2);
                    grad = computeVelGradientAg(obj, points(:,1:end-1),j); vel = reshape(getVelocityAtPointsAg(obj, points(:,1:end-1),j),2*(T-1),1,num_en);
                    for i = 1:num_en
                        grad_z = cellfun(@(x) x(:,:,i),grad,'UniformOutput',false);  
                        gradnorm = gradnorm + (1/num_en)*norm(2*(A - [blkdiag(grad_z{:}) zeros(2*(T-1),2)]*dt)'*(A*reshape(points,2*T,1)- vel(:,:,i)*dt));
                    end
                end
            end
            gradnorm = gradnorm/obj.num_agecies;
            if problem.formation_weight ~= 0
                F_f = problem.problem_data.F_f; b_f = problem.problem_data.b_f; lambda = problem.problem_data.lambda;
                gradnorm = lambda(1)*gradnorm + lambda(2)*norm(2*F_f'*(F_f*reshapePoses(X,problem)-b_f));
            end
        end

        % constraints for the trajectory
        function [y, y_eq] = constraint_fn(obj, X, problem, vel_constraints, agency_id)
            % include ensemble data as well
            y = []; y_eq = [];
            
            % obstacle 
            % for i = 1:obj.num_obs
            %     y = [y -vecnorm(X-repmat(obj.x_obs(:,i),1,size(X,2)),2,1)+obj.r_obs(i)+problem.r];
            % end
            % inter agent
            % for i = 1:problem.num_agents-1
            %     for j = i+1:problem.num_agents
            %         y = [y -vecnorm(X(:,problem.blocks{i})-X(:,problem.blocks{j}),2,1)+2*problem.r];
            %     end
            % end
            
            % max velocity and boundary
            for n = 1:problem.num_agents
                if vel_constraints == 1   
                    % consider velocity constaints for each ensemble member
                    vel = obj.getVelocityAtPoints(X(:,problem.blocks{n}(1:end-1)));
                    y_temp = vecnorm(X(:,problem.blocks{n}(:,2:end)) - X(:,problem.blocks{n}(1:end-1)) - vel*problem.dt,2,1)-(problem.v)*problem.dt;
                    y = [y reshape(y_temp,1,size(y_temp,2)*obj.num_ensembles)];
                elseif vel_constraints == 0.5   
                    % consider tightned velocity constaint
                    vel = mean(obj.getVelocityAtPoints(X(:,problem.blocks{n}(1:end-1))),3);
                    y_temp = vecnorm(X(:,problem.blocks{n}(:,2:end)) - X(:,problem.blocks{n}(1:end-1)) - vel(:,:,1)*problem.dt,2,1)-(problem.v-obj.Delta_v)*problem.dt;
                    y = [y y_temp];
                end
                y_eq = [y_eq (X(1:2,problem.blocks{n}(1)) - problem.start{n})' (X(1:2,problem.blocks{n}(end)) - problem.goal{n})'];
            end
            
            % formation
            if problem.formation_constraint 
                y_eq = [y_eq (problem.problem_data.F_f*reshapePoses(X,problem) - problem.problem_data.b_f)'];
            end
        end

        % constraints for the trajectory adapted to agency
        function [y, y_eq] = constraint_fn_ag(obj, X, problem, vel_constraints)
            % include ensemble data as well
            y = []; y_eq = [];
            
            % new max velocity and boundary
            
            for j = 1:obj.num_agecies
                y_a = [];
                for n = 1:problem.num_agents
                    if vel_constraints == 1   
                        % consider velocity constaints for each ensemble member
                        vel = obj.getVelocityAtPointsAg(X{j}(:,problem.blocks{n}(1:end-1)),j);
                        y_temp = vecnorm(X{j}(:,problem.blocks{n}(:,2:end)) - X{j}(:,problem.blocks{n}(1:end-1)) - vel*problem.dt,2,1)-(problem.v)*problem.dt;
                        y_a = [y_a reshape(y_temp,1,size(y_temp,2)*obj.num_ensembles)];
                    elseif vel_constraints == 0.5
                        % consider tightned velocity constaint
                        y_temp = vecnorm(X{j}(:,problem.blocks{n}(:,2:end)) - X{j}(:,problem.blocks{n}(1:end-1)),2,1)-(problem.v - obj.max_v)*problem.dt;
                        y_a = [y_a y_temp];
                    end
                    % y_eq = [y_eq (X{j}(1:2,problem.blocks{n}(1)) - problem.start{n})' (X{j}(1:2,problem.blocks{n}(end)) - problem.goal{n})'];
                end

                y = [y; y_a];
            
                % formation
                if problem.formation_constraint 
                    % y_eq = [y_eq (problem.problem_data.F_f*reshapePoses(X{j},problem) - problem.problem_data.b_f)'];
                end
            end
            
            y = [y zeros(size(y,1),1)];
            y = mean(max(y,[],2));
        end

        % function to initialize the TP problem
        function [Xinit, fval, gradnorms, constraints] = genProbInit(obj, problem, vel_constraints)
            num_agents = problem.num_agents;
            start = problem.start;
            goal = problem.goal;
            T = problem.T;
            
            % straignt line initialization
            Xinit = zeros(2,T*num_agents);
            for n = 1:num_agents
                x_sl_1 = start{n}(1):(goal{n}(1)-start{n}(1))/T:goal{n}(1);
                x_sl_2 = start{n}(2):(goal{n}(2)-start{n}(2))/T:goal{n}(2);
                x_sl_temp = [x_sl_1; x_sl_2];
                x_sl_temp(:,T/2) = []; 
                x_sl_temp(:,1) = start{n};
                x_sl_temp(:,end) = goal{n};
                Xinit(:,(n-1)*T+1:n*T) =  x_sl_temp;
            end
            
            % aStar initialization
            % Xinit = findOMap(obj,problem);
            
            % fmincon initialization
            % objective_weight = 0;
            % Xinit = minalgo(Xinit, obj, problem, objective_weight, vel_constraints);

            fval = cost_fn(obj,repmat({Xinit},obj.num_agecies,1),problem);
            gradnorms = gradnorm_fn(obj,repmat({Xinit},obj.num_agecies,1),problem);
            [constraint, constraint_eq] = constraint_fn_ag(obj,repmat({Xinit},obj.num_agecies,1),problem,0.5);
            constraints = sum(double(constraint > sqrt(eps))) + norm(constraint_eq);

            % fval = 0; gradnorms = 0; constraints = 0;
        end

        % function to fully solve the TP problem using IPM
        function [Xipm, fval, gradnorms, constraints] = solveIPM(obj, problem, Xinit, vel_constraints)
            
            objective_weight = 1;
            Xipm = minalgo(Xinit, obj, problem, objective_weight, vel_constraints);

            fval = cost_fn(obj,Xipm,problem);
            gradnorms = gradnorm_fn(obj,Xipm,problem);
            [constraint, constraint_eq] = constraint_fn(obj,Xipm,problem,1);
            constraints = norm(double(constraint > sqrt(eps))) + norm(constraint_eq);
        end
    end
end
