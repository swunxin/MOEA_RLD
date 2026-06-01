function New_POP = Pop_Pool(Population_A, Population_B, Offspring, Problem)
% Pop_Pool: cross-generational population pool used by MOEA-RLD.
%
%   Population_A : current population after environmental selection.
%                  It is the env-selection output of [Population_{t-1}, Offspring_t],
%                  so it already inherits historical traces from earlier branches
%                  together with the newly produced material from the current branch.
%   Population_B : previous-generation pool output (carrier of accumulated history).
%   Offspring    : raw offspring of the current generation (may contain
%                  individuals discarded by the reference-vector-based env selection).
%   Problem.N    : target population size N.
%
%   The pool operates in four prioritized stages:
%     Stage 1 - current-generation primary source (PF1_A, optionally truncated by crowding distance);
%     Stage 2 - recover loser-derived offspring removed by reference-vector conflicts;
%     Stage 3 - historical fallback from PF1_B to preserve cross-generational diversity;
%     Stage 4 - random fallback from Population_A U Population_B to guarantee size N.

    % Non-dominated sorting on both populations to extract their first Pareto fronts.
    [FrontNo_A, ~] = NDSort(Population_A.objs, numel(Population_A));
    [FrontNo_B, ~] = NDSort(Population_B.objs, numel(Population_B));

    %% ===== Stage 1: current-generation primary source (PF1_A is A-priority) =====
    % Rationale: Population_A descends from env-selection on [B, Offspring], so its
    % PF1 already represents the elite mixture of historical accumulation and new
    % material. If it alone reaches N, no further sources are needed.
    New_POP = [];
    PF1_A = Population_A(FrontNo_A == 1);
    PF1_B = Population_B(FrontNo_B == 1);

    % Objective-space deduplication (scaled tolerance) within and across PF1_A / PF1_B.
    tol_rel = 1e-6;
    PF1_A = unique_pop_by_objs_stable_scaled(PF1_A, tol_rel);
    PF1_B = unique_pop_by_objs_stable_scaled(PF1_B, tol_rel);

    % Remove individuals of PF1_B that duplicate any of PF1_A (A keeps priority).
    PF1_unique = unique_pop_by_objs_stable_scaled([PF1_A, PF1_B], tol_rel);
    PF1_B = remove_selected(PF1_unique, PF1_A);

    if numel(PF1_A) >= Problem.N
        % PF1_A alone is sufficient: pick the N most spread-out individuals
        % by crowding distance to retain topology diversity.
        F_A  = cat(1, PF1_A.objs);
        CD_A = crowding_distance_min(F_A);
        [~, ordA] = sort(CD_A, 'descend');
        New_POP = PF1_A(ordA(1:Problem.N));
        B_pool  = [];   % B is fully represented inside PF1_A via env selection; no extra B needed.
    else
        % PF1_A is short of N; keep all of it and let later stages fill the gap.
        New_POP = PF1_A;
        B_pool  = PF1_B;
    end

    %% ===== Stage 2: recover offspring discarded by reference-vector conflicts =====
    % Under reference-vector-based environmental selection, an offspring sharing a reference direction
    % with an already-retained historical solution is removed regardless of its
    % decision-space novelty. This stage re-injects the loser-derived half of the
    % raw offspring (the genuinely new children) through ND-Sort + crowding distance.
    if numel(New_POP) < Problem.N && ~isempty(Offspring)
        M = floor(numel(Offspring)/2);   % first half = loser-derived children (the new genes)
        if M > 0
            NewKidsAll = Offspring(1:M);

            % Drop any kid that duplicates an already-retained New_POP member in objective space.
            merged  = unique_pop_by_objs_stable_scaled([New_POP, NewKidsAll], tol_rel);
            RemKids = merged(numel(New_POP)+1:end);

            if ~isempty(RemKids)
                % NDSort + crowding distance on (New_POP U remaining kids); admit only
                % the kids (indices above the base offset) up to N.
                Need    = Problem.N - numel(New_POP);
                CandAll = [New_POP, RemKids];
                F       = cat(1, CandAll.objs);
                [FrontNo, ~] = NDSort(F, size(F,1));

                add = zeros(0,1);
                f   = 1;
                Fmax = max(FrontNo);
                base = numel(New_POP);          % indices > base correspond to kids

                while numel(add) < Need && f <= Fmax
                    idxF  = find(FrontNo==f);
                    inRem = idxF(idxF > base);  % only kids on this front

                    if isempty(inRem)
                        f = f + 1;
                        continue;
                    end

                    space = Need - numel(add);
                    if numel(inRem) <= space
                        % Front fits; take all kids on this front.
                        add = [add; inRem(:)];
                    else
                        % Front overflows; use crowding distance to break ties.
                        CD       = crowding_distance_min(F(idxF,:));
                        [tf,loc] = ismember(inRem, idxF);
                        inRem    = inRem(tf);
                        loc      = loc(tf);

                        if isempty(loc)
                            f = f + 1;
                            continue;
                        end

                        [~,ord] = sort(CD(loc), 'descend');
                        pick    = inRem(ord(1:space));
                        add     = [add; pick(:)];
                    end
                    f = f + 1;
                end

                if ~isempty(add)
                    New_POP = [New_POP, CandAll(add)];
                end
            end

            % Safety: if ND-Sort produced no candidates (e.g. all kids duplicates),
            % randomly draw from the loser-derived half to keep the population growing.
            if numel(New_POP) < Problem.N && ~isempty(NewKidsAll)
                fill = Problem.N - numel(New_POP);
                idx  = randperm(numel(NewKidsAll), min(fill, numel(NewKidsAll)));
                New_POP = [New_POP, NewKidsAll(idx)];
            end
        end
    end

    %% ===== Stage 3: historical fallback (PF1_B) to preserve cross-generational diversity =====
    % If env selection + offspring injection still leave New_POP undersized, draw
    % from the historical PF1 (PF1_B \ PF1_A) by descending crowding distance.
    if exist('B_pool','var') && ~isempty(B_pool) && numel(New_POP) < Problem.N
        merged  = unique_pop_by_objs_stable_scaled([New_POP, B_pool], tol_rel);
        B_pool2 = merged(numel(New_POP)+1:end);
        if ~isempty(B_pool2)
            fill = Problem.N - numel(New_POP);
            if numel(B_pool2) > fill
                F_B  = cat(1, B_pool2.objs);
                CD_B = crowding_distance_min(F_B);
                [~,ord] = sort(CD_B, 'descend');
                New_POP = [New_POP, B_pool2(ord(1:fill))];
            else
                New_POP = [New_POP, B_pool2];
            end
        end
    end

    %% ===== Stage 4: random fallback to guarantee population size N =====
    % Numerical safety net: draw uniformly from Population_A U Population_B (excluding
    % already-selected individuals); if even that pool is empty, duplicate randomly
    % from New_POP itself so that downstream code always receives exactly N individuals.
    if numel(New_POP) < Problem.N
        Pool = [Population_A, Population_B];
        Pool = remove_selected(Pool, New_POP);
        need = Problem.N - numel(New_POP);
        if ~isempty(Pool)
            k = min(need, numel(Pool));
            if k > 0
                idx = randperm(numel(Pool), k);
                New_POP = [New_POP, Pool(idx)];
            end
        end
        while numel(New_POP) < Problem.N && ~isempty(New_POP)
            New_POP(end+1) = New_POP(randi(numel(New_POP)));
        end
    end
end

% -------------------------------------------------------------------------
% Helper: stable objective-space deduplication with column-wise scaling.
% Two individuals are considered duplicates if their normalized objective
% vectors differ by at most tol_rel in every dimension.
% -------------------------------------------------------------------------
function Puniq = unique_pop_by_objs_stable_scaled(P, tol_rel)
    if isempty(P), Puniq = P; return; end
    F = cat(1, P.objs);
    fmin = min(F,[],1);
    fmax = max(F,[],1);
    span = fmax - fmin;
    span(span==0) = 1;            % avoid divide-by-zero on degenerate axes
    Fn = (F - fmin) ./ span;

    K = size(Fn,1);
    keep = false(K,1);
    keptF = [];
    for i = 1:K
        fi = Fn(i,:);
        if isempty(keptF)
            keep(i) = true;
            keptF = fi;
        else
            d = max(abs(keptF - fi), [], 2);
            if min(d) > tol_rel
                keep(i) = true;
                keptF = [keptF; fi]; %#ok<AGROW>
            end
        end
    end
    Puniq = P(keep);
end

% -------------------------------------------------------------------------
% Helper: crowding-distance calculation over normalized objectives.
% Boundary individuals on each axis receive infinite distance to ensure
% extreme points are preserved.
% -------------------------------------------------------------------------
function CD = crowding_distance_min(F)
    [N,M] = size(F);
    if N==0, CD=[]; return; end
    fmin = min(F,[],1);
    fmax = max(F,[],1);
    span = fmax - fmin;
    span(span==0)=1;
    Fn = (F - fmin) ./ span;

    CD = zeros(N,1);
    for j = 1:M
        [fj, idx] = sort(Fn(:,j), 'ascend');
        CD(idx(1))   = inf;
        CD(idx(end)) = inf;
        if N > 2
            delta = fj(3:end) - fj(1:end-2);
            CD(idx(2:end-1)) = CD(idx(2:end-1)) + delta;
        end
    end
end

% -------------------------------------------------------------------------
% Helper: filter PoolIn by removing any individual that already appears in Selected.
% Equality is checked through isequal on the SOLUTION objects, which compares both
% decision variables and objective values.
% -------------------------------------------------------------------------
function PoolOut = remove_selected(PoolIn, Selected)
    if isempty(PoolIn) || isempty(Selected)
        PoolOut = PoolIn;
        return;
    end
    mask = true(1, numel(PoolIn));
    for i = 1:numel(PoolIn)
        for j = 1:numel(Selected)
            if isequal(PoolIn(i), Selected(j))
                mask(i) = false;
                break;
            end
        end
    end
    PoolOut = PoolIn(mask);
end
