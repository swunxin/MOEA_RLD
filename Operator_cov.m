function Offspring = Operator_cov(Problem, Loser, Winner)
% Operator_cov
%   Convergence-oriented generator (generator_cov) based on a competitive
%   swarm update. Paired with the objective-space (SDE) selection branch.

    %% Extract decision and velocity matrices
    LoserDec  = Loser.decs;
    WinnerDec = Winner.decs;
    [N, D]    = size(LoserDec);
    LoserVel  = Loser.adds(zeros(N, D));
    WinnerVel = Winner.adds(zeros(N, D));

    %% Competitive swarm optimizer velocity / position update
    % Random coefficients are broadcast across the decision dimensions,
    % so each pair shares one inertia weight and one attraction weight.
    r1     = repmat(rand(N, 1), 1, D);
    r2     = repmat(rand(N, 1), 1, D);
    OffVel = r1 .* LoserVel + r2 .* (WinnerDec - LoserDec);
    OffDec = LoserDec + OffVel + r1 .* (OffVel - LoserVel);

    %% Append the Winners to preserve them as additional offspring
    OffDec = [OffDec; WinnerDec];
    OffVel = [OffVel; WinnerVel];

    %% Polynomial mutation
    % Mutation rate is 1/D per variable; the distribution index controls
    % the spread of the perturbation. Variables are clipped to bounds
    % before mutation so the perturbation acts on feasible points.
    Lower = repmat(Problem.lower, 2*N, 1);
    Upper = repmat(Problem.upper, 2*N, 1);
    disM  = 20;
    Site  = rand(2*N, D) < 1/D;
    mu    = rand(2*N, D);

    OffDec = max(min(OffDec, Upper), Lower);

    temp = Site & mu <= 0.5;
    OffDec(temp) = OffDec(temp) + (Upper(temp) - Lower(temp)) .* ...
        ((2.*mu(temp) + (1-2.*mu(temp)) .* ...
        (1 - (OffDec(temp)-Lower(temp))./(Upper(temp)-Lower(temp))).^(disM+1)).^(1/(disM+1)) - 1);

    temp = Site & mu > 0.5;
    OffDec(temp) = OffDec(temp) + (Upper(temp) - Lower(temp)) .* ...
        (1 - (2.*(1-mu(temp)) + 2.*(mu(temp)-0.5) .* ...
        (1 - (Upper(temp)-OffDec(temp))./(Upper(temp)-Lower(temp))).^(disM+1)).^(1/(disM+1)));

    Offspring = Problem.Evaluation(OffDec, OffVel);
end
