function [u_, v_] = oceanVelFunStoA(x, y, num_en, num_agecies) 
    
    % simple non-convex
    % u =  0.8 * (1-2*(x.^2)).* exp(-(x.^2 + y.^2));
    % v = 0.8 * (-2*x.*y.* exp(-(x.^2 + y.^2)));

    % vortex
    % vort = [40 120; 60 40; 100 70; 150 30; 150 100]';
    % omega = [20 -10 -10 -10 -20]*4;
    % delta = [20 10 10 10 20];

    % u_ = zeros(size(x),num_en); v_ = zeros(size(x),num_en);

    % vort_start = [[100; 50], [100; 150]];
    % vort_end = [[100; 50], [100; 150]];

    u_ = cell(num_agecies,1); v_ = cell(num_agecies,1);
    for j = 1:num_agecies
        % slightly different votrex prediction for each agency
        vort = [[100; 50], [100; 150], [70; 70]];
        % vort = vort_start*(1-t/T) + vort_end*(t/T);
        vort = vort + repmat(0.5,size(vort)) + 1*5*unifrnd(-1,1,size(vort));
        omega = [-10 10 -5]*2*2.8*1.1; omega = omega.*(1 + 1*1*unifrnd(-0.1,0.1,size(omega))); 
        delta = [20 20 10];

        for k = 1:num_en
            u = 0; v = 0;
            for i = 1:size(vort,2)
                q = (x - vort(1,i)).^2 + (y - vort(2,i)).^2; 
                u = u - omega(i)*(0.5/pi)*(y - vort(2,i)).*(1-exp(-(q/delta(i)^2)))./q;
                v = v + omega(i)*(0.5/pi)*(x - vort(1,i)).*(1-exp(-(q/delta(i)^2)))./q;
            end

            u = u + 0.001*x/num_en; v = v + 0.001*y/num_en;
            % add noise to ensembeles around the predictions

            % if k == 1
            %     u_ = sym([size(u),num_en]); v_ = zeros([size(v),num_en]);
            % end

            u_{j}(:,:,k) = u; v_{j}(:,:,k) = v;
        end
    end

    % unsteady double-gyre [1]
    % d = 0.2;
    % w = pi/40;
    % l = 0.1;

    % t = 0.01;

    % e = unifrnd(0,0.2);
    % A = unifrnd(0,0.1);

    % a = (d + e)*sin(w*t);
    % b = 1 - 2*(d+e)*sin(w*t);
    % f = a*(x/300).^2+b*(x/300);

    % u = pi*(l+A)*sin(pi*f).*cos(pi*(y/300));
    % v = pi*(l+A)*cos(pi*f).*sin(pi*(y/300)).*(2*a*(x/300)+b);

end


% [1] Shadden, Shawn C., Francois Lekien, and Jerrold E. Marsden. "Definition and properties of Lagrangian coherent structures from finite-time Lyapunov exponents in two-dimensional aperiodic flows." Physica D: Nonlinear Phenomena 212.3-4 (2005): 271-304.
