function [ndr, C_BA, C_AB] = ComparePop(Population_A, Population_B)
% ComparePop
%   Compute the net coverage ratio (NCR) between an older population A
%   (previous generation) and a newer population B (current generation)
%   under a minimization convention.
%
%   Outputs:
%     C_BA : coverage rate C(B,A) - fraction of A weakly dominated by B
%     C_AB : coverage rate C(A,B) - fraction of B weakly dominated by A
%     ndr  : net dominance ratio C_BA - C_AB, in [-1, 1]

    %% Merge and per-axis min-max normalize
    % Normalization is a monotone transform, so the weak-dominance
    % structure between solutions is preserved; eps guards against a
    % zero-range axis.
    CombinedObjs = [Population_A.objs; Population_B.objs];
    min_vals = min(CombinedObjs, [], 1);
    max_vals = max(CombinedObjs, [], 1);
    range    = max(max_vals - min_vals, eps);
    CombinedObjs = (CombinedObjs - min_vals) ./ range;

    %% Index ranges for the two populations in the merged matrix
    num_A = size(Population_A.objs, 1);
    num_B = size(Population_B.objs, 1);
    indices_A = 1 : num_A;
    indices_B = num_A+1 : num_A+num_B;

    %% Coverage rate C(B,A): proportion of A weakly dominated by some B
    covered_A = 0;
    for j = indices_A
        for i = indices_B
            if dominates(CombinedObjs(i,:), CombinedObjs(j,:))
                covered_A = covered_A + 1;
                break;
            end
        end
    end
    C_BA = covered_A / num_A;

    %% Coverage rate C(A,B): proportion of B weakly dominated by some A
    covered_B = 0;
    for j = indices_B
        for i = indices_A
            if dominates(CombinedObjs(i,:), CombinedObjs(j,:))
                covered_B = covered_B + 1;
                break;
            end
        end
    end
    C_AB = covered_B / num_B;

    %% Net coverage ratio
    ndr = C_BA - C_AB;
end

%% ---------------------------------------------------------------------
%  Helper: strict Pareto dominance for minimization. Returns true iff
%  x is no worse than y on every objective and strictly better on
%  at least one.
%% ---------------------------------------------------------------------
function tf = dominates(x, y)
    tf = all(x <= y) && any(x < y);
end
