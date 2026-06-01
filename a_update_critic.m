function [V_new, A] = a_update_critic(rt, rt_mean, V_old, trainingGapCounter)
% a_update_critic
%   Non-parametric Critic update. Computes a single-step temporal-
%   difference target V_target, the corresponding advantage A, and the
%   exponential moving average (EMA) update of V(s_t).
%
%   Inputs:
%     rt                 : reward at the current step.
%     rt_mean            : mean of the rolling reward window, used as
%                          the V_next proxy during the warm-up phase.
%     V_old              : previous Critic estimate V(s_{t-1}).
%     trainingGapCounter : number of generations elapsed; the warm-up
%                          phase covers the first three updates.
%
%   Outputs:
%     V_new : updated Critic value V(s_t) (EMA between target and V_old).
%     A     : advantage signal V_target - V_next used by the Actor.

    %% Hyperparameters
    % gamma : discount factor for the future-value contribution.
    % alpha : EMA smoothing weight applied to V_target relative to V_old.
    gamma = 0.5;
    alpha = 0.2;

    %% V_next selection (warm-up vs. steady state)
    % During the first three updates the rolling mean substitutes for the
    % previous Critic estimate; afterwards V_old is used directly.
    if trainingGapCounter <= 3
        V_next = rt_mean;
    else
        V_next = V_old;
    end

    %% Temporal-difference target and advantage
    V_target = rt + gamma * V_next;
    A        = V_target - V_next;

    %% EMA update of the Critic value
    V_new = alpha * V_target + (1 - alpha) * V_old;
end
