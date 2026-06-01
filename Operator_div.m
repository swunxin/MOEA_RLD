function Offspring = Operator_div(Problem, Loser, Winner, Peer)
% Operator_div
%   Diversity-oriented offspring generator (generator_div) based on a
%   competitive swarm update extended with a damped peer-attraction term:
%   the Loser is pulled toward both the Winner (convergence direction)
%   and a randomly drawn peer (exploration direction), with the peer
%   contribution scaled by 1/2 so it complements rather than overrides
%   the convergence pull. Polynomial mutation is applied afterward.

    %% Extract decision and velocity matrices
    LoserDec  = Loser.decs;
    WinnerDec = Winner.decs;
    PeerDec   = Peer.decs;
    [N, D]    = size(LoserDec);
    LoserVel  = Loser.adds(zeros(N, D));
    WinnerVel = Winner.adds(zeros(N, D));

    %% Stochastic coefficients
    % r1 acts as the inertia weight, r2 weights the Winner pull, and the
    % half-scaled r3 damps the peer perturbation so that the random
    % direction adds exploration without overwhelming convergence.
    r1 = repmat(rand(N, 1), 1, D);
    r2 = repmat(rand(N, 1), 1, D);
    r3 = 0.5 * repmat(rand(N, 1), 1, D);

    %% Velocity and position update
    % Velocity combines own inertia, Winner-Loser direction and damped
    % Peer-Loser direction; the position update reuses r1 to inflate the
    % velocity step, matching the CSO formulation.
    OffVel = r1 .* LoserVel + r2 .* (WinnerDec - LoserDec) + r3 .* (PeerDec - LoserDec);
    OffDec = LoserDec + OffVel + r1 .* (OffVel - LoserVel);

    %% Append the Winners to preserve them as additional offspring
    OffDec = [OffDec; WinnerDec];
    OffVel = [OffVel; WinnerVel];

    %% Polynomial mutation
    % Mutation rate is 1/D per variable with distribution index disM; the
    % decision vector is clipped to bounds before the perturbation so
    % that the polynomial step always operates on feasible values.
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
