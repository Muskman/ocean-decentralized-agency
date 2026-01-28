function Xinit = genProbInit(problem)
% function to initialize the TP problem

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
end