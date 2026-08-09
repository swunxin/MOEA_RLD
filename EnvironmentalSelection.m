function Population = EnvironmentalSelection(Population,V,theta,NTarget)
% Fixed-size APD environmental selection.
% The original APD winners from the first front are retained first. If the
% occupied reference vectors provide fewer than NTarget solutions, the
% remaining candidates are selected deterministically by feasibility,
% front rank, reference-vector occupancy, and APD quality.

    Candidates = Population;
    candidateCount = numel(Candidates);
    assert(candidateCount >= NTarget, ...
        'EnvironmentalSelection:TooFewCandidates', ...
        'Only %d candidates are available for a target size of %d.', ...
        candidateCount,NTarget);

    PopObj = Candidates.objs;
    CV = sum(max(0,Candidates.cons),2);
    [FrontNo,~] = NDSort(PopObj,inf);
    FrontNo = FrontNo(:);

    %% APD primary selection on the first front
    first = find(FrontNo == 1);
    [associateFirst,apdFirst] = apdData(PopObj(first,:),V,theta);
    primary = zeros(0,1);
    for i = unique(associateFirst)'
        local = find(associateFirst == i);
        feasible = local(CV(first(local)) == 0);
        if ~isempty(feasible)
            score = [apdFirst(feasible),first(feasible)];
            [~,order] = sortrows(score,[1 2]);
            chosen = feasible(order(1));
        else
            score = [CV(first(local)),first(local)];
            [~,order] = sortrows(score,[1 2]);
            chosen = local(order(1));
        end
        primary(end+1,1) = first(chosen); %#ok<AGROW>
    end

    %% Complete the population without Pop_Pool or forced BANK injection
    [associateAll,apdAll] = apdData(PopObj,V,theta);
    selected = false(candidateCount,1);
    if numel(primary) > NTarget
        score = [CV(primary)>0,FrontNo(primary),apdAll(primary),primary];
        [~,order] = sortrows(score,[1 2 3 4]);
        primary = primary(order(1:NTarget));
    end
    selected(primary) = true;

    nicheCount = zeros(size(V,1),1);
    if any(selected)
        nicheCount = accumarray(associateAll(selected),1, ...
            [size(V,1),1],@sum,0);
    end

    while nnz(selected) < NTarget
        remaining = find(~selected);
        infeasible = CV(remaining) > 0;
        quality = apdAll(remaining);
        quality(infeasible) = CV(remaining(infeasible));
        score = [infeasible,FrontNo(remaining), ...
            nicheCount(associateAll(remaining)),quality, ...
            CV(remaining),remaining];
        [~,order] = sortrows(score,[1 2 3 4 5 6]);
        chosen = remaining(order(1));
        selected(chosen) = true;
        nicheCount(associateAll(chosen)) = ...
            nicheCount(associateAll(chosen))+1;
    end

    next = find(selected);
    Population = Candidates(next);
    assert(numel(Population) == NTarget, ...
        'EnvironmentalSelection:BadPopulationSize', ...
        'Fixed-size APD returned %d individuals; expected %d.', ...
        numel(Population),NTarget);
end

function [associate,APD] = apdData(PopObj,V,theta)
    [N,M] = size(PopObj);
    PopObj = PopObj-repmat(min(PopObj,[],1),N,1);

    vNorm = sqrt(sum(V.^2,2));
    vUnit = V./max(vNorm,eps);
    cosineVV = max(min(vUnit*vUnit',1),-1);
    angleVV = acos(cosineVV);
    angleVV(logical(eye(size(angleVV)))) = inf;
    gamma = max(min(angleVV,[],2),eps);

    objNorm = sqrt(sum(PopObj.^2,2));
    objUnit = PopObj./max(objNorm,eps);
    cosine = max(min(objUnit*vUnit',1),-1);
    Angle = acos(cosine);
    [angleToVector,associate] = min(Angle,[],2);
    APD = (1+M*theta.*angleToVector./gamma(associate)).*objNorm;
    APD(~isfinite(APD)) = realmax;
end
