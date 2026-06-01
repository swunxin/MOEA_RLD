function weight_combine = w_combine(w_A, w_B)
% w_combine
%   Convert the two raw Actor weights into the activation probability of
%   the SDE (objective-space) branch via softmax-like normalization.
%   The complementary probability (1 - weight_combine) drives the SOM
%   (decision-space) branch.

    weight_combine = w_A / (w_A + w_B);
end
