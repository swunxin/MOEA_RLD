function Population = EnvironmentalSelection(Population, V, theta)
% EnvironmentalSelection
%   APD-based environmental selection mechanism. Reference-vector
%   selection with angle-penalized distance (APD). Constraint violations
%   are handled by preferring feasible solutions and falling back to the
%   smallest violation when no feasible solution is associated with a
%   reference vector.

    %% Keep only the first non-dominated front of the merged population
    Population = Population(NDSort(Population.objs, 1) == 1);
    PopObj = Population.objs;
    [N, M] = size(PopObj);
    NV     = size(V, 1);

    %% Translate the population to the ideal point
    PopObj = PopObj - repmat(min(PopObj, [], 1), N, 1);

    %% Constraint violation magnitude per solution
    CV = sum(max(0, Population.cons), 2);

    %% Smallest angular gap between each reference vector and the rest
    % Cosine warnings (for zero-norm rows) are silenced locally so the
    % console stays clean; warning state is restored immediately after.
    orig_warn = warning;
    warning('off', 'all');
    cosine = 1 - pdist2(V, V, 'cosine');
    warning(orig_warn);
    cosine(logical(eye(length(cosine)))) = 0;
    gamma = min(acos(cosine), [], 2);

    %% Associate each solution with its closest reference vector
    orig_warn = warning;
    warning('off', 'all');
    Angle = acos(1 - pdist2(PopObj, V, 'cosine'));
    warning(orig_warn);
    [~, associate] = min(Angle, [], 2);

    %% Per reference vector, retain the best solution by APD or CV
    % For each occupied reference vector i, prefer the feasible candidate
    % with the smallest APD; if no feasible candidate exists, fall back
    % to the candidate with the smallest constraint violation.
    Next = zeros(1, NV);
    for i = unique(associate)'
        current1 = find(associate == i & CV == 0);
        current2 = find(associate == i & CV ~= 0);
        if ~isempty(current1)
            APD = (1 + M*theta*Angle(current1,i)/gamma(i)) .* sqrt(sum(PopObj(current1,:).^2, 2));
            [~, best] = min(APD);
            Next(i) = current1(best);
        elseif ~isempty(current2)
            [~, best] = min(CV(current2));
            Next(i) = current2(best);
        end
    end

    %% Assemble the next-generation population from retained indices
    Population = Population(Next(Next ~= 0));
end
