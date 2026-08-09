classdef MOEA_RLD < ALGORITHM
% MOEA_RLD
% State-aware recurrent adaptive operator selection for large-scale
% multi-objective optimization. The controller coordinates the SDE and SOM
% search paths using direct population feedback and relative action credit.

    methods
        function main(Algorithm,Problem)
            [D,tau0,H,entropyBonus,learnRate,r_frac,K_max] = Algorithm.ParameterSet( ...
                repmat(ceil(Problem.N.^(1/(Problem.M-1))),1,Problem.M-1), ...
                0.7,5,0,0.01,0.1,30);

            assert(r_frac > 0 && K_max >= 1, ...
                'r_frac and K_max must be positive.');
            [V,Problem.N] = UniformPoint(Problem.N,Problem.M);
            Problem.N = prod(D);
            Population = Problem.Initialization();
            BANK = updateBank([],Population,r_frac,K_max,[]);

            sigma0 = sqrt(sum(D.^2)/(Problem.M-1))/2;
            S = Population.decs;
            W = S;

            D = arrayfun(@(S)1:S,D,'UniformOutput',false);
            eval(sprintf('[%s]=ndgrid(D{:});',sprintf('c%d,',1:length(D))));
            eval(sprintf('Z=[%s];',sprintf('c%d(:),',1:length(D))));
            LDis = pdist2(Z,Z);
            [~,B] = sort(LDis,2);
            B = B(:,2:min(H+1,end));

            %% Controller initialization
            cfg.numActions = 2;
            cfg.use_cache_only = true;
            cfg.zero_on_miss = true;
            cfg.feature_mask = [1 0 0 1 1 1 1];
            cfg.minimize = false;

            State('reset');
            prev_pi = 0;
            State('push_cache',struct('have',true, ...
                'ndr_prev2cur',0,'c_ba',0,'c_ab',0));
            cfg.current_fitness = calFitness(Population.objs);
            s0_raw = State(Population,prev_pi,cfg);
            prev_survF1 = 0;
            prev_decDiv = decisionDiversity(Population.decs);
            s0 = [s0_raw.*feature_weights(0,cfg.feature_mask); ...
                prev_survF1;prev_decDiv;0];

            inputSize = numel(s0);
            layers = [
                sequenceInputLayer(inputSize,"Name","input", ...
                    "Normalization","none")
                lstmLayer(16,"OutputMode","sequence","Name","lstm")
                fullyConnectedLayer(2,"Name","fc_out")
            ];
            dlnet = dlnetwork(layerGraph(layers));
            idxW = strcmp(dlnet.Learnables.Layer,'fc_out') & ...
                strcmp(dlnet.Learnables.Parameter,'Weights');
            idxB = strcmp(dlnet.Learnables.Layer,'fc_out') & ...
                strcmp(dlnet.Learnables.Parameter,'Bias');
            dlnet.Learnables.Value{idxW} = dlarray(zeros( ...
                size(dlnet.Learnables.Value{idxW}), ...
                'like',dlnet.Learnables.Value{idxW}));
            dlnet.Learnables.Value{idxB} = dlarray(zeros( ...
                size(dlnet.Learnables.Value{idxB}), ...
                'like',dlnet.Learnables.Value{idxB}));

            qA = 0; qB = 0; qInitA = false; qInitB = false;
            dirBeta = 0.99;
            advScale = 3;
            trainingGap = 5;
            temperature = 0.7;
            probClip = [0.1,0.9];
            X_buffer = [];
            actions_buffer = [];
            advantages_buffer_A = [];
            advantages_buffer_B = [];
            trainingGapCounter = 0;

            rewardLambda = 0.5;
            diversityDecay = 0.95;
            emaVar_d = 0;
            emaInit_d = false;

            %% Main evolutionary loop
            terminatedByPlatEMO = false;
            try
                while Algorithm.NotTerminated(Population)
                    Population_temp = Population;
                    populationSizeBefore = numel(Population_temp);
                    if populationSizeBefore < 1
                        error('MOEA_RLD:EmptyPopulation', ...
                            'APD returned an empty population.');
                    end
                    Fitness = calFitness(Population.objs);

                    cfg.current_fitness = Fitness;
                    progress = min(max(Problem.FE/Problem.maxFE,0),1);
                    state_raw = State(Population,prev_pi,cfg);
                    state_t = [state_raw.*feature_weights( ...
                        progress,cfg.feature_mask);prev_survF1; ...
                        prev_decDiv;progress];
                    X_buffer = [X_buffer,state_t]; %#ok<AGROW>
                    [action,pi_vec] = predictLSTMAction( ...
                        dlnet,X_buffer,temperature,probClip);
                    if action == 1
                        if length(Population) >= 2
                            Rank = randperm(length(Population), ...
                                floor(length(Population)/2)*2);
                        else
                            Rank = [1,1];
                        end
                        Loser = Rank(1:end/2);
                        Winner = Rank(end/2+1:end);
                        Change = Fitness(Loser) >= Fitness(Winner);
                        Temp = Winner(Change);
                        Winner(Change) = Loser(Change);
                        Loser(Change) = Temp;
                    else
                        Winner = [];
                        Loser = [];
                        S = Population.decs;
                        for s = 1:size(S,1)
                            sigma = sigma0*(1-(Problem.FE+s)/Problem.maxFE);
                            tau = tau0*(1-(Problem.FE+s)/Problem.maxFE);
                            [~,u1] = min(pdist2(S(s,:),W));
                            U = LDis(u1,:) < sigma;
                            W(U,:) = W(U,:) + tau.*repmat( ...
                                exp(-LDis(u1,U))',1,size(W,2)).* ...
                                (repmat(S(s,:),sum(U),1)-W(U,:));
                        end

                        K = numel(Population);
                        A = 1:K;
                        U = 1:size(W,1);
                        XU = zeros(1,size(W,1));
                        for i = 1:K
                            x = randi(length(A));
                            [~,u] = min(pdist2(Population(A(x)).dec,W(U,:)));
                            XU(U(u)) = A(x);
                            A(x) = [];
                            U(u) = [];
                        end

                        occupied = find(XU > 0);
                        for ii = 1:numel(occupied)
                            neuron = occupied(ii);
                            centerSolution = XU(neuron);
                            activeNeighbors = B(neuron,XU(B(neuron,:)) > 0);
                            if isempty(activeNeighbors)
                                other = occupied(occupied ~= neuron);
                                if isempty(other)
                                    randomSolution = centerSolution;
                                else
                                    [~,nearest] = min(LDis(neuron,other));
                                    randomSolution = XU(other(nearest));
                                end
                            else
                                randomIndex = randi(numel(activeNeighbors));
                                randomSolution = XU(activeNeighbors(randomIndex));
                            end
                            if Fitness(centerSolution) > Fitness(randomSolution)
                                Winner = [Winner,centerSolution]; %#ok<AGROW>
                                Loser = [Loser,randomSolution]; %#ok<AGROW>
                            else
                                Winner = [Winner,randomSolution]; %#ok<AGROW>
                                Loser = [Loser,centerSolution]; %#ok<AGROW>
                            end
                        end
                        targetPairs = floor(numel(Population)/2);
                        if numel(Loser) > targetPairs
                            keep = randperm(numel(Loser),targetPairs);
                            Loser = Loser(keep);
                            Winner = Winner(keep);
                        end

                        numPairs = numel(Loser);
                        allIdx = 1:numel(Population);
                        PeerIdx = zeros(1,numPairs);
                        for k = 1:numPairs
                            pool = setdiff(allIdx,[Winner(k),Loser(k)]);
                            if isempty(pool)
                                PeerIdx(k) = Winner(k);
                            else
                                PeerIdx(k) = pool(randi(numel(pool)));
                            end
                        end
                    end
                    if action == 2
                        Offspring = Operator_div(Problem,Population(Loser), ...
                            Population(Winner),Population(PeerIdx));
                    else
                        Offspring = Operator_cov(Problem,Population(Loser), ...
                            Population(Winner));
                    end
                    expectedOffspring = 2*floor(Problem.N/2);
                    assert(numel(Offspring) == expectedOffspring, ...
                        'MOEA_RLD:UnequalBranchCost', ...
                        'Branch %d produced %d offspring; expected %d.', ...
                        action,numel(Offspring),expectedOffspring);
                    BANK = updateBank(BANK,[Population_temp,Offspring], ...
                        r_frac,K_max,[]);
                    Population = EnvironmentalSelection( ...
                        [Population_temp,Offspring,BANK],V, ...
                        (Problem.FE/Problem.maxFE)^2,Problem.N);
                    populationSizeAfter = numel(Population);
                    if populationSizeAfter < 1
                        error('MOEA_RLD:BadPopulation', ...
                            'Fixed-N APD returned %d individuals; expected %d.', ...
                            populationSizeAfter,Problem.N);
                    end
                    assert(populationSizeAfter == Problem.N, ...
                        'Fixed-N APD returned %d individuals; expected %d.', ...
                        populationSizeAfter,Problem.N);
                    %% Controller update
                    trainingGapCounter = trainingGapCounter+1;
                    [reward_ndr,C_BA,C_AB] = ComparePop( ...
                        Population_temp,Population);
                    State('push_cache',struct('have',true, ...
                        'ndr_prev2cur',reward_ndr,'c_ba',C_BA,'c_ab',C_AB));

                    decDiv_now = decisionDiversity(Population.decs);
                    survF1_now = qualSurvival(Offspring,Population);
                    dDiv = decDiv_now-prev_decDiv;
                    if ~emaInit_d
                        emaVar_d = dDiv^2+1e-12;
                        emaInit_d = true;
                    else
                        emaVar_d = diversityDecay*emaVar_d + ...
                            (1-diversityDecay)*dDiv^2;
                    end
                    dDivNorm = max(min(dDiv/(sqrt(emaVar_d)+1e-9),3),-3);
                    reward = reward_ndr + ...
                        (rewardLambda*progress)*dDivNorm;
                    prev_decDiv = decDiv_now;
                    prev_survF1 = survF1_now;
                    prev_pi = pi_vec(action);

                    if action == 1
                        if ~qInitA
                            qA = reward; qInitA = true;
                        else
                            qA = dirBeta*qA+(1-dirBeta)*reward;
                        end
                        if qInitA && qInitB
                            A_rel = qA-qB;
                        else
                            A_rel = 0;
                        end
                        advantages_buffer_A = [advantages_buffer_A, ...
                            advScale*A_rel]; %#ok<AGROW>
                        advantages_buffer_B = [advantages_buffer_B,NaN]; %#ok<AGROW>
                    else
                        if ~qInitB
                            qB = reward; qInitB = true;
                        else
                            qB = dirBeta*qB+(1-dirBeta)*reward;
                        end
                        if qInitA && qInitB
                            A_rel = qB-qA;
                        else
                            A_rel = 0;
                        end
                        advantages_buffer_A = [advantages_buffer_A,NaN]; %#ok<AGROW>
                        advantages_buffer_B = [advantages_buffer_B, ...
                            advScale*A_rel]; %#ok<AGROW>
                    end
                    actions_buffer = [actions_buffer,action]; %#ok<AGROW>

                    if mod(trainingGapCounter,trainingGap) == 0
                        T = numel(actions_buffer);
                        advantages_buffer = zeros(1,T, ...
                            'like',advantages_buffer_A);
                        idxA = actions_buffer == 1 & ...
                            isfinite(advantages_buffer_A);
                        idxB = actions_buffer == 2 & ...
                            isfinite(advantages_buffer_B);
                        advantages_buffer(idxA) = advantages_buffer_A(idxA);
                        advantages_buffer(idxB) = advantages_buffer_B(idxB);
                        dlnet = updateLSTMActor(dlnet, ...
                            X_buffer,actions_buffer,advantages_buffer, ...
                            trainingGap,learnRate,temperature,entropyBonus);
                        X_buffer = [];
                        actions_buffer = [];
                        advantages_buffer_A = [];
                        advantages_buffer_B = [];
                    end
                end
            catch ME
                if ~strcmp(ME.identifier,'PlatEMO:Termination')
                    rethrow(ME);
                end
                terminatedByPlatEMO = true;
            end

            if terminatedByPlatEMO
                error('PlatEMO:Termination','');
            end
        end
    end
end

function d = decisionDiversity(decs)
    if isempty(decs) || size(decs,1) < 2
        d = 0;
    else
        d = mean(std(decs,0,1));
    end
end

function s = qualSurvival(Offspring,Population)
    s = 0;
    if isempty(Offspring) || isempty(Population), return; end
    offDecs = Offspring.decs;
    popDecs = Population.decs;
    if isempty(offDecs), return; end
    [tf,loc] = ismember(offDecs,popDecs,'rows');
    if ~any(tf), return; end
    [frontNo,~] = NDSort(Population.objs,size(popDecs,1));
    isF1 = frontNo == 1;
    s = sum(isF1(loc(tf)))/size(offDecs,1);
end

function w = feature_weights(~,mask)
    w = ones(sum(mask),1);
end

function BANK = updateBank(BANK,Cand,r_frac,K_max,objThr)
    if isempty(Cand), return; end
    keep = (NDSort(Cand.objs,1) == 1);
    if ~isempty(objThr)
        keep = keep | (all(Cand.objs <= objThr,2))';
    end
    Cand = Cand(keep);
    for i = 1:numel(Cand)
        c = Cand(i);
        isLead = ~isempty(objThr) && all(c.obj <= objThr);
        if isempty(BANK)
            BANK = c;
            continue;
        end
        Bdec = BANK.decs;
        cdec = c.dec;
        allD = [Bdec;cdec];
        lo = min(allD,[],1);
        span = max(max(allD,[],1)-lo,1e-12);
        Bn = (Bdec-lo)./span;
        cn = (cdec-lo)./span;
        d = sqrt(sum((Bn-cn).^2,2));
        r = r_frac*sqrt(size(Bdec,2));
        [dmin,j] = min(d);
        if dmin <= r && dominates(c.obj,BANK(j).obj)
            BANK(j) = c;
        elseif isLead || dmin > r
            BANK(end+1) = c; %#ok<AGROW>
            if numel(BANK) > K_max
                BANK = pruneClosest(BANK,objThr);
            end
        end
    end
end

function tf = dominates(a,b)
    tf = all(a <= b) && any(a < b);
end

function BANK = pruneClosest(BANK,objThr)
    LEAD_CAP = 100;
    n = numel(BANK);
    if n == 0, return; end
    if ~isempty(objThr)
        protected = all(BANK.objs <= objThr,2);
    else
        protected = false(n,1);
    end
    if n > LEAD_CAP
        candidates = (1:n)';
    else
        candidates = find(~protected);
    end
    if isempty(candidates), return; end
    Bdec = BANK.decs;
    lo = min(Bdec,[],1);
    span = max(max(Bdec,[],1)-lo,1e-12);
    Bn = (Bdec-lo)./span;
    distances = pdist2(Bn,Bn);
    distances(1:n+1:end) = inf;
    nearest = min(distances,[],2);
    [~,index] = min(nearest(candidates));
    BANK(candidates(index)) = [];
end

function Fitness = calFitness(PopObj)
    N = size(PopObj,1);
    if N <= 1
        Fitness = zeros(N,1);
        return;
    end
    fmax = max(PopObj,[],1);
    fmin = min(PopObj,[],1);
    span = max(fmax-fmin,eps);
    PopObj = (PopObj-repmat(fmin,N,1))./repmat(span,N,1);
    Dis = inf(N);
    for i = 1:N
        SPopObj = max(PopObj,repmat(PopObj(i,:),N,1));
        for j = [1:i-1,i+1:N]
            Dis(i,j) = norm(PopObj(i,:)-SPopObj(j,:));
        end
    end
    Fitness = min(Dis,[],2);
end
