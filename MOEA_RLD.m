classdef MOEA_RLD < ALGORITHM
% MOEA-RLD: Adaptive Dual-Space Reward-driven Learning Discriminator
%
%   Reference implementation of the algorithm proposed in:
%     Z. Xue, K. Cheng, X. Liu, Y. Li, and G. Xin, "Adaptive Dual-Space
%     Discriminator for Real-World Large-Scale Multi-Objective
%     Optimization," 2026. (Please cite the published version once
%     available.)
%
%   MOEA-RLD coordinates an objective-space selection strategy (SDE) and a
%   decision-space selection strategy (SOM) through a lightweight,
%   non-parametric actor-critic reward-driven discriminator (RLD), and
%   integrates the two branches with a cross-generational population pool.
%
%   If you use this code, please cite the paper above.

    methods
        function main(Algorithm, Problem)

            %% Parameter initialization
            % SOM parameters: D = neurons per latent dimension,
            % tau0 = base learning rate, H = neighborhood mating pool size.
            [D, tau0, H] = Algorithm.ParameterSet( ...
                repmat(ceil(Problem.N.^(1/(Problem.M-1))), 1, Problem.M-1), 0.7, 5);

            % Uniform reference vectors and population sizing.
            [V, Problem.N] = UniformPoint(Problem.N, Problem.M);
            Problem.N      = prod(D);

            % Initial population from the problem definition.
            Population = Problem.Initialization();

            %% SOM grid construction and pairwise distance precomputation
            % Initial neighborhood radius and training set; W stores the
            % neuron weight vectors (one per neuron, initialized from S).
            sigma0 = sqrt(sum(D.^2)/(Problem.M-1))/2;
            S      = Population.decs;
            W      = S;

            % Build the SOM lattice coordinates Z and the pairwise lattice
            % distance matrix LDis; B caches the H nearest lattice
            % neighbors of each neuron (excluding itself).
            D = arrayfun(@(S) 1:S, D, 'UniformOutput', false);
            eval(sprintf('[%s]=ndgrid(D{:});', sprintf('c%d,', 1:length(D))));
            eval(sprintf('Z=[%s];',           sprintf('c%d(:),', 1:length(D))));
            LDis  = pdist2(Z, Z);
            [~,B] = sort(LDis, 2);
            B     = B(:, 2:min(H+1, end));

            %% A2C state and reward bookkeeping
            % w_A / w_B           : Actor weights for the SDE and SOM branches.
            % V_old_A / V_old_B   : previous Critic estimates per branch.
            % RewardBuffer_*      : rolling reward windows used by the Critic warm-up.
            % trainingGapCounter  : counts main-loop generations between Critic updates.
            w_A = 0.5;  w_B = 0.5;
            V_old_A = 0; V_old_B = 0;
            RewardBuffer_A = []; RewardBuffer_B = [];
            trainingGapCounter = 0;

            %% Main evolutionary loop
            while Algorithm.NotTerminated(Population)

                % --- Compute policy probability and pick a selection branch -----------
                % weight_combine acts as the probability of activating the SDE branch.
                weight_combine = w_combine(w_A, w_B);

                f_a = 0; f_b = 0;                 % branch flags
                Population_temp = Population;     % snapshot of the previous generation
                Fitness = calFitness(Population.objs);

                randomPro = rand();
                if randomPro < weight_combine

                    %% Branch A: SDE-based mating selection (objective space)
                    f_a = 1;

                    % Build random non-overlapping pairs whose total count
                    % is the largest even number not exceeding |Population|.
                    if length(Population) >= 2
                        Rank = randperm(length(Population), floor(length(Population)/2)*2);
                    else
                        Rank = [1, 1];
                    end

                    % Split into tentative Loser / Winner halves and then
                    % swap so that the lower SDE fitness wins each pair.
                    Loser  = Rank(1:end/2);
                    Winner = Rank(end/2+1:end);
                    Change = Fitness(Loser) >= Fitness(Winner);
                    Temp   = Winner(Change);
                    Winner(Change) = Loser(Change);
                    Loser(Change)  = Temp;

                else

                    %% Branch B: SOM-based mating selection (decision space)
                    f_b   = 1;
                    Winner = [];
                    Loser  = [];

                    % Refresh the SOM training set with the current
                    % population so that W tracks the evolving topology.
                    S = Population.decs;

                    % SOM training pass: for each sample, decay sigma and
                    % tau over the elapsed budget, find the best matching
                    % neuron, and pull its neighborhood toward the sample.
                    for s = 1 : size(S, 1)
                        sigma  = sigma0 * (1 - (Problem.FE+s)/Problem.maxFE);
                        tau    = tau0   * (1 - (Problem.FE+s)/Problem.maxFE);
                        [~,u1] = min(pdist2(S(s,:), W));
                        U      = LDis(u1,:) < sigma;
                        W(U,:) = W(U,:) + tau .* repmat(exp(-LDis(u1,U))', 1, size(W,2)) ...
                                              .* (repmat(S(s,:), sum(U), 1) - W(U,:));
                    end

                    % Associate each solution with a distinct neuron by
                    % iteratively matching a randomly chosen unassigned
                    % solution to its nearest unassigned neuron.
                    A  = 1 : size(Population, 2);
                    U  = 1 : size(Population, 2);
                    XU = zeros(1, size(Population, 2));
                    for i = 1 : size(Population, 2)
                        x        = randi(length(A));
                        [~,u]    = min(pdist2(Population(A(x)).dec, W(U,:)));
                        XU(U(u)) = A(x);
                        A(x)     = [];
                        U(u)     = [];
                    end

                    % Within each neuron's lattice neighborhood, compete
                    % against a randomly drawn neighbor; lower SDE fitness
                    % becomes the Winner of that pair.
                    for neuron = 1 : size(Population, 2)
                        centerSolution = XU(neuron);

                        max_nu         = size(B, 2);
                        randomIndex    = randi([1, max_nu]);
                        randomSolution = XU(B(neuron, randomIndex));

                        if Fitness(centerSolution) > Fitness(randomSolution)
                            Winner = [Winner, centerSolution];
                            Loser  = [Loser,  randomSolution];
                        else
                            Winner = [Winner, randomSolution];
                            Loser  = [Loser,  centerSolution];
                        end
                    end

                    % For each Winner-Loser pair, draw one additional peer
                    % uniformly at random from the population, excluding
                    % both members of that pair. The peer feeds the damped
                    % exploration term used by Operator_div.
                    numPairs = numel(Loser);
                    allIdx   = 1 : numel(Population);
                    PeerIdx  = zeros(1, numPairs);
                    for k = 1 : numPairs
                        pool       = setdiff(allIdx, [Winner(k), Loser(k)]);
                        PeerIdx(k) = pool(randi(numel(pool)));
                    end

                end

                %% Offspring generation
                % SOM branch couples with the diversity-oriented generator,
                % SDE branch couples with the convergence-oriented generator.
                if f_b
                    Offspring = Operator_div(Problem, Population(Loser), ...
                                                      Population(Winner), ...
                                                      Population(PeerIdx));
                else
                    Offspring = Operator_cov(Problem, Population(Loser), ...
                                                      Population(Winner));
                end

                %% Environmental selection and population pool
                % Environmental selection filters the union of the current
                % population and the offspring; the pool then merges that
                % output with the previous-generation snapshot and the raw
                % offspring to preserve cross-generational diversity.
                Population = EnvironmentalSelection([Population, Offspring], V, ...
                                                    (Problem.FE/Problem.maxFE)^2);
                Population = Pop_Pool(Population, Population_temp, Offspring, Problem);

                %% Critic and Actor update (every t_rate generations)
                % trainingGapCounter increments once per generation. When it
                % reaches a multiple of t_rate (=10), the active branch's
                % Critic and Actor are updated using the NCR-based reward.
                trainingGapCounter = trainingGapCounter + 1;

                if mod(trainingGapCounter, 10) == 0

                    if f_a == 1

                        % NCR reward computed between the snapshot of the
                        % previous generation and the current population.
                        [r_a, C_BA, C_AB] = ComparePop(Population_temp, Population);

                        % Rolling reward window of length 3 used by the
                        % Critic warm-up phase.
                        if length(RewardBuffer_A) >= 3
                            RewardBuffer_A = [RewardBuffer_A(2:end), r_a];
                        else
                            RewardBuffer_A = [RewardBuffer_A, r_a];
                        end

                        rt_mean_A         = mean(RewardBuffer_A);
                        [V_new_A, A_A]    = a_update_critic(r_a, rt_mean_A, V_old_A, trainingGapCounter);
                        w_A               = w_update_actor(A_A, w_A);
                        V_old_A           = V_new_A;
                        r_temp            = r_a;

                    elseif f_b == 1

                        % NCR reward for the SOM branch.
                        [r_b, C_BA, C_AB] = ComparePop(Population_temp, Population);

                        if length(RewardBuffer_B) >= 3
                            RewardBuffer_B = [RewardBuffer_B(2:end), r_b];
                        else
                            RewardBuffer_B = [RewardBuffer_B, r_b];
                        end

                        rt_mean_B         = mean(RewardBuffer_B);
                        [V_new_B, A_B]    = a_update_critic(r_b, rt_mean_B, V_old_B, trainingGapCounter);
                        w_B               = w_update_actor(A_B, w_B);
                        V_old_B           = V_new_B;
                        r_temp            = r_b;

                    end

                end

            end
        end
    end
end

%% ---------------------------------------------------------------------
%  Helper: shift-based density (SDE) fitness with a small epsilon to
%  protect against divide-by-zero when an objective axis has zero range.
%  Returns one fitness value per individual; lower is better.
%% ---------------------------------------------------------------------
function Fitness = calFitness(PopObj)
    N    = size(PopObj, 1);
    fmax = max(PopObj, [], 1);
    fmin = min(PopObj, [], 1);
    span = max(fmax - fmin, eps);
    PopObj = (PopObj - repmat(fmin, N, 1)) ./ repmat(span, N, 1);

    Dis = inf(N);
    for i = 1 : N
        SPopObj = max(PopObj, repmat(PopObj(i,:), N, 1));
        for j = [1:i-1, i+1:N]
            Dis(i,j) = norm(PopObj(i,:) - SPopObj(j,:));
        end
    end
    Fitness = min(Dis, [], 2);
end
