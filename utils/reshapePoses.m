function x = reshapePoses(X,problem)
% vertically stack poses for all agents into a single vector
num_agents = problem.num_agents;
T = problem.T; blocks = problem.blocks;

x = zeros(2*T*num_agents,1);
for n = 1:num_agents
    x(2*T*(n-1)+1:2*T*n) = reshape(X(:,blocks{n}),2*T,1);
end

end