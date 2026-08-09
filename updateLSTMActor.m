function [dlnet, avgLoss] = updateLSTMActor(dlnet, X_buffer, actions_buffer, advantages_buffer, sequenceLength, learnRate, temperature, entropyBonus)
% Update the LSTM policy using the relative action-credit signal.

    avgLoss = 0;
    T_all = numel(actions_buffer);
    numBatches = floor(T_all / sequenceLength);
    if numBatches < 1 || isempty(X_buffer), return; end

    advantages_buffer(~isfinite(advantages_buffer)) = 0;

    for b = 1:numBatches
        idx = (b-1)*sequenceLength + 1 : b*sequenceLength;
        X          = X_buffer(:, idx);
        actions    = actions_buffer(idx);
        advantages = advantages_buffer(idx);

        [loss, grad] = dlfeval(@actorLoss, dlnet, X, actions, advantages, temperature, entropyBonus);

        dlnet = dlupdate(@(p,g) p - learnRate*g, dlnet, grad);

        avgLoss = avgLoss + double(gather(extractdata(loss))) / numBatches;
    end
end

function [loss, grad] = actorLoss(dlnet, X, actions, advantages, temperature, entropyBonus)
    temperature = max(temperature, 1e-6);
    X = reshape(X, size(X,1), 1, size(X,2));
    dlX = dlarray(X, "CBT");

    dlY = forward(dlnet, dlX);
    T = size(dlY, 3);

    loss = dlarray(0.0);
    entropySum = dlarray(0.0);

    for t = 1:T
        logits_t = dlY(:,1,t);

        z = logits_t/temperature;
        z = z - max(z);
        pi_t = exp(z) ./ sum(exp(z));

        a_t = actions(t);
        adv = advantages(t);

        if adv ~= 0
            log_pi_at = log(pi_t(a_t) + eps);
            loss = loss - log_pi_at * adv;
        end

        entropySum = entropySum - sum(pi_t .* log(pi_t + eps));
    end

    loss = loss / T;
    entropyMean = entropySum / T;
    loss = loss - entropyBonus * entropyMean;

    grad = dlgradient(loss, dlnet.Learnables);
end
