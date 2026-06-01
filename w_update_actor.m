function W_new = w_update_actor(A, W_init)
% w_update_actor
%   Gradient-style Actor weight update. The non-parametric softmax
%   policy reduces the per-weight gradient to a constant proportional to
%   the advantage A, so the weight is moved by eta * A and clipped at
%   zero to keep the probability denominator non-negative.
%
%   Inputs:
%     A      : advantage signal from the Critic.
%     W_init : current weight of the branch being updated.
%
%   Outputs:
%     W_new  : updated branch weight.

    %% Learning rate
    eta = 0.2;

    %% Gradient-style ascent on the advantage signal
    W_new = W_init + eta * A;

    %% Clip to keep the probability mass non-negative
    if W_new < 0
        W_new = 0;
    end
end
