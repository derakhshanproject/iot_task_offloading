% iot_task_offloading.m
% Lightweight adaptive decision-tree task offloading for resource-constrained IoT

function iot_task_offloading()
    rng(0); % reproducible demo

    % -------- Quick demo (5 devices) --------
    fprintf('Running small demo (5 devices)...\n');
    rawBatch = generate_demo_batch();
    thresholds = struct( ...
        'battery', 0.35, ...
        'energy', 0.50, ...
        'delay', 0.50, ...
        'complexity', 0.60, ...
        'lr', 0.05, ...
        'momentum', 0.0);
    run_pipeline(rawBatch, thresholds);

    % -------- Full simulation & evaluation (200 devices, 30 runs) --------
    fprintf('\nRunning simulation suite (200 devices, 30 runs)...\n');
    simParams = default_sim_params();
    simResults = run_simulation_suite(simParams);
    print_sim_summary(simResults, simParams);
end

function rawBatch = generate_demo_batch()
    for i = 1:5
        rawBatch(i) = struct( ... %#ok<SAGROW>
            'Pt', 0.8 + 0.1*rand, ...      % transmit power
            'Tt', 0.4 + 0.1*rand, ...      % transmit time
            'Pr', 0.5 + 0.05*rand, ...     % receive power
            'Tr', 0.2 + 0.05*rand, ...     % receive time
            'S', 5e5 + rand*1e5, ...       % data size (bytes)
            'R', 1e6 + rand*2e5, ...       % bandwidth (bytes/s)
            'Ct', 2e8 + rand*5e7, ...      % CPU cycles
            'f', 5e8 + rand*1e8, ...       % CPU frequency
            'B', 0.2 + rand*0.7, ...       % battery level (0..1)
            'D_base', 0.05, ...            % baseline delay (s)
            'task_complexity', 0.3 + rand*0.6, ...
            'E', [], 'D', [], 'N', []);    % optional precomputed slots
    end
end

% -------- Pipeline --------
function run_pipeline(rawBatch, thresholds)
    samples = preprocess_batch(rawBatch, true, false);
    model.thresholds = thresholds;
    model.vel = struct('battery',0,'energy',0,'delay',0,'complexity',0);

    for i = 1:numel(samples)
        sample = samples(i);
        action = decide(sample, model.thresholds);
        [actualDelay, actualEnergy] = execute(action, sample);
        model = feedback(model, sample, action, actualDelay, actualEnergy);
        fprintf('[Device %d] B=%.3f E=%.3f D=%.3f N=%.3f C=%.3f -> %s | actDelay=%.3f actEnergy=%.3f | thresh=[B=%.2f E=%.2f D=%.2f C=%.2f]\n', ...
            i, sample.B, sample.E, sample.D, sample.N, sample.task_complexity, action, ...
            actualDelay, actualEnergy, model.thresholds.battery, model.thresholds.energy, model.thresholds.delay, model.thresholds.complexity);
    end
end

% -------- Simulation defaults (Section 4) --------
function params = default_sim_params()
    params.num_devices = 200;
    params.num_runs = 30;
    params.task_size_range_mb = [1, 10];      % MB
    params.bandwidth_range_mbps = [5, 20];    % Mbps
    params.base_delay_range_ms = [10, 50];    % baseline D_base
    params.battery_range = [0.10, 1.00];      % 10% to 100%
    params.edge_capacity = 50;
    params.cloud_capacity = 50;
    params.edge_bw_gain = 1.6;
    params.cloud_bw_gain = 2.4;
    params.edge_freq = 2.5e9;
    params.cloud_freq = 4.5e9;
    params.proc_energy_coeff = 1.4;           % scales local compute energy
    params.cloud_backhaul = 0.04;             % 40 ms
    params.alpha_load = 0.5;                  % scaling for N_i
    params.norm_delay_ref = 0.5;              % for adaptive feedback normalization (s)
    params.norm_energy_ref = 2.0;             % for adaptive feedback normalization (energy units)
    params.seed = 42;
    params.proposed_thresholds = struct( ...
        'battery', 0.35, ...
        'energy', 0.50, ...
        'delay', 0.50, ...
        'complexity', 0.60, ...
        'lr', 0.05, ...
        'momentum', 0.0);
    params.rule_thresholds = struct( ...
        'battery', 0.30, ...
        'energy', 0.55, ...
        'delay', 0.50, ...
        'complexity', 0.60);
    params.dnn = struct('hidden', 12, 'epochs', 60, 'lr', 0.08, 'train_split', 0.7);
end

function simResults = run_simulation_suite(params)
    methods = {'proposed','rule','dnn'};
    for m = 1:numel(methods)
        name = methods{m};
        simResults.(name).energy = zeros(params.num_runs,1);
        simResults.(name).delay = zeros(params.num_runs,1);
        simResults.(name).accuracy = zeros(params.num_runs,1);
        simResults.(name).success = zeros(params.num_runs,1);
    end

    for r = 1:params.num_runs
        rng(params.seed + r);
        rawBatch = generate_raw_devices(params);
        samples = preprocess_batch(rawBatch, true, false);
        oracleActions = compute_oracle_actions(rawBatch, params);

        % Train DNN baseline on a train split, evaluate on full set
        feats = samples_to_matrix(samples);
        modelDnn = train_dnn(feats, oracleActions, params.dnn);

        runMetrics = evaluate_methods(rawBatch, samples, oracleActions, params, modelDnn);
        for m = 1:numel(methods)
            name = methods{m};
            simResults.(name).energy(r) = runMetrics.(name).energy_total;
            simResults.(name).delay(r) = runMetrics.(name).delay_mean_ms;
            simResults.(name).accuracy(r) = runMetrics.(name).accuracy_pct;
            simResults.(name).success(r) = runMetrics.(name).success_pct;
        end
    end
end

function rawBatch = generate_raw_devices(params)
    n = params.num_devices;
    rawBatch = repmat(struct(), 1, n);
    for i = 1:n
        task_mb = params.task_size_range_mb(1) + rand * diff(params.task_size_range_mb);
        S = task_mb * 1e6; % bytes
        R = (params.bandwidth_range_mbps(1) + rand * diff(params.bandwidth_range_mbps)) * 1e6 / 8; % bytes/s
        Pt = 0.4 + 0.6*rand; % W
        Pr = 0.2 + 0.4*rand; % W
        Tt = S / max(R, 1e-9);
        Tr = 0.25 * Tt;
        base_cycles = 2e8 + rand*5e7;
        Ct = base_cycles * (0.6 + 0.4 * (task_mb / params.task_size_range_mb(2)));
        f = 5e8 + rand*1.5e8;
        B = params.battery_range(1) + rand * diff(params.battery_range);
        D_base = (params.base_delay_range_ms(1) + rand * diff(params.base_delay_range_ms)) / 1e3;
        task_complexity = 0.2 + 0.8*rand;
        rawBatch(i) = struct( ... %#ok<AGROW>
            'Pt', Pt, 'Tt', Tt, 'Pr', Pr, 'Tr', Tr, ...
            'S', S, 'R', R, 'Ct', Ct, 'f', f, 'B', B, ...
            'D_base', D_base, 'task_complexity', task_complexity, ...
            'E', [], 'D', [], 'N', []);
        % Precompute N_i using Eq (5) with tunable alpha
        Di = compute_delay(rawBatch(i));
        rawBatch(i).N = compute_network_load(Di, D_base, params.alpha_load);
    end
end

function metrics = evaluate_methods(rawBatch, samples, oracleActions, params, modelDnn)
    metrics.proposed = evaluate_single_method('proposed', rawBatch, samples, oracleActions, params, modelDnn);
    metrics.rule = evaluate_single_method('rule', rawBatch, samples, oracleActions, params, modelDnn);
    metrics.dnn = evaluate_single_method('dnn', rawBatch, samples, oracleActions, params, modelDnn);
end

function res = evaluate_single_method(name, rawBatch, samples, oracleActions, params, modelDnn)
    n = numel(samples);
    edgeLoad = 0; cloudLoad = 0;
    totalEnergy = 0; delays = zeros(n,1); successCount = 0; correct = 0;

    if strcmp(name,'proposed')
        model.thresholds = params.proposed_thresholds;
        model.vel = struct('battery',0,'energy',0,'delay',0,'complexity',0);
    end

    for i = 1:n
        sample = samples(i);
        raw = rawBatch(i);

        switch name
            case 'proposed'
                action = decide(sample, model.thresholds);
            case 'rule'
                action = rule_based_decision(sample, params.rule_thresholds);
            case 'dnn'
                feat = sample_to_vec(sample);
                action = predict_dnn(modelDnn, feat);
            otherwise
                action = 'ERROR';
        end

        [delay, energy, successFlag, edgeLoad, cloudLoad] = action_cost_with_capacity(raw, action, params, edgeLoad, cloudLoad);
        totalEnergy = totalEnergy + energy;
        delays(i) = delay;
        if successFlag, successCount = successCount + 1; end
        if strcmp(action, oracleActions{i}), correct = correct + 1; end

        if strcmp(name,'proposed')
            delay_norm = min(1.0, delay / params.norm_delay_ref);
            energy_norm = min(1.0, energy / params.norm_energy_ref);
            model = feedback(model, sample, action, delay_norm, energy_norm);
        end
    end

    res.energy_total = totalEnergy;
    res.delay_mean_ms = mean(delays) * 1e3;
    res.accuracy_pct = 100 * correct / n;
    res.success_pct = 100 * successCount / n;
end

function action = rule_based_decision(sample, t)
    if sample.B > t.battery && sample.E < t.energy
        action = 'LOCAL';
    elseif sample.B < t.battery && sample.D < t.delay
        action = 'EDGE';
    elseif sample.D > t.delay || sample.task_complexity > t.complexity || sample.E > t.energy
        action = 'CLOUD';
    else
        action = 'ERROR';
    end
end

function oracleActions = compute_oracle_actions(rawBatch, params)
    n = numel(rawBatch);
    oracleActions = cell(n,1);
    for i = 1:n
        raw = rawBatch(i);
        costs = zeros(1,3);
        actions = {'LOCAL','EDGE','CLOUD'};
        for j = 1:3
            [dTmp, eTmp] = action_cost_base(raw, actions{j}, params, 1.0, 1.0);
            % Weighted sum: emphasize delay and energy equally
            costs(j) = dTmp + 0.8 * eTmp;
        end
        [~, idx] = min(costs);
        oracleActions{i} = actions{idx};
    end
end

function [delay, energy] = action_cost_base(raw, action, params, edgeLoadFactor, cloudLoadFactor)
    % edgeLoadFactor / cloudLoadFactor >= 1 to reflect load impact on bandwidth
    S = raw.S;
    switch action
        case 'LOCAL'
            delay = raw.Ct / max(raw.f, 1e-9);
            energy = params.proc_energy_coeff * delay;
        case 'EDGE'
            R_eff = raw.R * params.edge_bw_gain / max(edgeLoadFactor, 1e-3);
            Tt = S / max(R_eff, 1e-9);
            Tr = 0.25 * Tt;
            delay = Tt + Tr + raw.Ct / params.edge_freq;
            energy = raw.Pt * Tt + raw.Pr * Tr;
        case 'CLOUD'
            R_eff = raw.R * params.cloud_bw_gain / max(cloudLoadFactor, 1e-3);
            Tt = S / max(R_eff, 1e-9);
            Tr = 0.30 * Tt;
            delay = params.cloud_backhaul + Tt + Tr + raw.Ct / params.cloud_freq;
            energy = raw.Pt * Tt + raw.Pr * Tr;
        otherwise
            delay = raw.Ct / max(raw.f, 1e-9);
            energy = params.proc_energy_coeff * delay;
    end
end

function [delay, energy, success, edgeLoad, cloudLoad] = action_cost_with_capacity(raw, action, params, edgeLoad, cloudLoad)
    success = true;
    edgeFactor = 1 + edgeLoad / max(params.edge_capacity,1);
    cloudFactor = 1 + cloudLoad / max(params.cloud_capacity,1);
    switch action
        case 'EDGE'
            if edgeLoad >= params.edge_capacity
                success = false;
                [delay, energy] = action_cost_base(raw, 'LOCAL', params, edgeFactor, cloudFactor);
                return
            end
            edgeLoad = edgeLoad + 1;
            [delay, energy] = action_cost_base(raw, 'EDGE', params, edgeFactor, cloudFactor);
        case 'CLOUD'
            if cloudLoad >= params.cloud_capacity
                success = false;
                [delay, energy] = action_cost_base(raw, 'LOCAL', params, edgeFactor, cloudFactor);
                return
            end
            cloudLoad = cloudLoad + 1;
            [delay, energy] = action_cost_base(raw, 'CLOUD', params, edgeFactor, cloudFactor);
        otherwise
            [delay, energy] = action_cost_base(raw, 'LOCAL', params, edgeFactor, cloudFactor);
    end
end

function M = samples_to_matrix(samples)
    n = numel(samples);
    M = zeros(n,5);
    for i = 1:n
        M(i,:) = sample_to_vec(samples(i));
    end
end

function v = sample_to_vec(sample)
    v = [sample.E, sample.B, sample.D, sample.N, sample.task_complexity];
end

function model = train_dnn(X, labels, cfg)
    classes = {'LOCAL','EDGE','CLOUD'};
    Y = one_hot(labels, classes);
    n = size(X,1);
    d = size(X,2);
    h = cfg.hidden;
    lr = cfg.lr;

    % train split
    idx = randperm(n);
    nTrain = max(1, round(cfg.train_split * n));
    trainIdx = idx(1:nTrain);
    Xtr = X(trainIdx,:); Ytr = Y(trainIdx,:);

    W1 = 0.1 * randn(d, h);
    b1 = zeros(1, h);
    W2 = 0.1 * randn(h, 3);
    b2 = zeros(1, 3);

    for ep = 1:cfg.epochs
        Z1 = Xtr * W1 + repmat(b1, size(Xtr,1), 1);
        H = tanh(Z1);
        logits = H * W2 + repmat(b2, size(H,1), 1);
        P = softmax(logits);

        grad_logits = (P - Ytr) / size(Xtr,1);
        grad_W2 = H' * grad_logits;
        grad_b2 = sum(grad_logits, 1);
        grad_H = grad_logits * W2';
        grad_Z1 = grad_H .* (1 - H.^2);
        grad_W1 = Xtr' * grad_Z1;
        grad_b1 = sum(grad_Z1, 1);

        W1 = W1 - lr * grad_W1;
        b1 = b1 - lr * grad_b1;
        W2 = W2 - lr * grad_W2;
        b2 = b2 - lr * grad_b2;
    end

    model.W1 = W1; model.b1 = b1; model.W2 = W2; model.b2 = b2;
    model.classes = classes;
end

function action = predict_dnn(model, feat)
    Z1 = feat * model.W1 + model.b1;
    H = tanh(Z1);
    logits = H * model.W2 + model.b2;
    P = softmax(logits);
    [~, idx] = max(P, [], 2);
    action = model.classes{idx};
end

function Y = one_hot(labels, classes)
    n = numel(labels);
    Y = zeros(n, numel(classes));
    for i = 1:n
        lab = labels{i};
        idx = find(strcmp(classes, lab));
        if isempty(idx), idx = 1; end
        Y(i, idx) = 1;
    end
end

function P = softmax(logits)
    logits = logits - max(logits, [], 2);
    exp_scores = exp(logits);
    sums = sum(exp_scores, 2);
    P = exp_scores ./ sums;
end

function print_sim_summary(simResults, params)
    methods = {'proposed','rule','dnn'};
    labels = struct('proposed','Proposed (Adaptive DT)','rule','Rule-based','dnn','DNN baseline');
    fprintf('Results over %d runs (mean +/- std):\n', params.num_runs);
    for m = 1:numel(methods)
        name = methods{m};
        eMean = mean(simResults.(name).energy); eStd = std(simResults.(name).energy);
        dMean = mean(simResults.(name).delay); dStd = std(simResults.(name).delay);
        aMean = mean(simResults.(name).accuracy); aStd = std(simResults.(name).accuracy);
        sMean = mean(simResults.(name).success); sStd = std(simResults.(name).success);
        fprintf('  %-20s | Energy=%.2f +/- %.2f (units) | Delay=%.1f +/- %.1f ms | Accuracy=%.1f +/- %.1f%% | Success=%.1f +/- %.1f%%\n', ...
            labels.(name), eMean, eStd, dMean, dStd, aMean, aStd, sMean, sStd);
    end
end

% -------- Decision logic --------
function action = decide(sample, t)
    if sample.B > t.battery && sample.E < t.energy
        action = 'LOCAL';
    elseif sample.B < t.battery && sample.D < t.delay
        action = 'EDGE';
    elseif sample.D > t.delay || sample.task_complexity > t.complexity || sample.E > t.energy
        action = 'CLOUD';
    else
        action = 'ERROR';
    end
end

% -------- Adaptive update (Eq. 13) --------
function model = feedback(model, sample, action, actualDelay, actualEnergy)
    errs = struct();
    t = model.thresholds;

    if actualDelay > t.delay && strcmp(action,'LOCAL')
        errs.delay = -0.1;
    elseif actualDelay < t.delay && ~strcmp(action,'LOCAL')
        errs.delay = 0.05;
    end

    if actualEnergy > t.energy && strcmp(action,'LOCAL')
        errs.energy = -0.1;
    elseif actualEnergy < t.energy && ~strcmp(action,'LOCAL')
        errs.energy = 0.05;
    end

    if sample.B < t.battery && strcmp(action,'LOCAL')
        errs.battery = -0.05;
    elseif sample.B > t.battery && ~strcmp(action,'LOCAL')
        errs.battery = 0.02;
    end

    if sample.task_complexity > t.complexity && ~strcmp(action,'CLOUD')
        errs.complexity = -0.1;
    elseif sample.task_complexity < t.complexity && strcmp(action,'CLOUD')
        errs.complexity = 0.05;
    end

    fields = fieldnames(errs);
    for k = 1:numel(fields)
        key = fields{k};
        err = errs.(key);
        model.vel.(key) = t.momentum * model.vel.(key) + t.lr * err;
        newVal = t.(key) + model.vel.(key);
        model.thresholds.(key) = min(1.0, max(0.0, newVal));
    end
end

% -------- Execution stubs (Step 4) --------
function [actualDelay, actualEnergy] = execute(action, sample)
    switch action
        case 'LOCAL'
            actualDelay = sample.D * 0.8;
            actualEnergy = sample.E * 1.2;
        case 'EDGE'
            actualDelay = sample.D * 0.6;
            actualEnergy = sample.E * 0.8;
        case 'CLOUD'
            actualDelay = sample.D * 1.3;
            actualEnergy = sample.E * 0.6;
        otherwise
            actualDelay = sample.D;
            actualEnergy = sample.E;
    end
end

% -------- Preprocessing (Step 2) --------
function samples = preprocess_batch(rawBatch, doNormalize, doStandardize)
    n = numel(rawBatch);
    E = zeros(1,n); D = zeros(1,n); N = zeros(1,n);
    B = zeros(1,n); C = zeros(1,n);
    for i = 1:n
        r = rawBatch(i);
        Ei = r.E; Di = r.D; Ni = r.N;
        if isempty(Ei), Ei = compute_energy(r); end
        if isempty(Di), Di = compute_delay(r); end
        if isempty(Ni), Ni = compute_network_load(Di, r.D_base, 1.0); end
        E(i) = Ei; D(i) = Di; N(i) = Ni;
        B(i) = r.B; C(i) = r.task_complexity;
    end

    E = kalman_filter_1d(impute_mean(E));
    D = kalman_filter_1d(impute_mean(D));
    N = kalman_filter_1d(impute_mean(N));
    B = kalman_filter_1d(impute_mean(B));
    C = kalman_filter_1d(impute_mean(C));

    if doNormalize
        E = min_max_norm(E);
        D = min_max_norm(D);
        N = min_max_norm(N);
        B = min_max_norm(B);
        C = min_max_norm(C);
    end
    if doStandardize
        E = standardize(E);
        D = standardize(D);
        N = standardize(N);
        B = standardize(B);
        C = standardize(C);
    end

    for i = 1:n
        samples(i) = struct( ... %#ok<AGROW>
            'E', E(i), 'B', B(i), 'D', D(i), 'N', N(i), 'task_complexity', C(i));
    end
end

% -------- Primitive computations (Step 1) --------
function E = compute_energy(r)
    E = r.Pt * r.Tt + r.Pr * r.Tr; % Eq (1)
end

function D = compute_delay(r)
    Dt = r.S / max(r.R, 1e-9);     % Eq (3)
    Dp = r.Ct / max(r.f, 1e-9);    % Eq (4)
    D = Dt + Dp;                   % Eq (2)
end

function N = compute_network_load(D, D_base, alpha)
    N = (D - D_base) / alpha;      % Eq (5)
end

% -------- Helpers --------
function out = impute_mean(vec)
    m = mean(vec(~isnan(vec)));
    if isnan(m), m = 0; end
    out = vec;
    out(isnan(out)) = m;
end

function out = kalman_filter_1d(vec, q, r)
    if nargin < 2, q = 1e-4; end
    if nargin < 3, r = 1e-3; end
    x = 0.0; p = 1.0;
    out = zeros(size(vec));
    for i = 1:numel(vec)
        z = vec(i);
        p = p + q;  % predict
        if ~isnan(z)
            k = p / (p + r);
            x = x + k * (z - x);
            p = (1 - k) * p;
        end
        out(i) = x;
    end
end

function out = min_max_norm(vec)
    vmin = min(vec); vmax = max(vec);
    if abs(vmax - vmin) < eps
        out = 0.5 * ones(size(vec));
    else
        out = (vec - vmin) ./ (vmax - vmin);
    end
end

function out = standardize(vec)
    mu = mean(vec); sigma = std(vec);
    if sigma < eps, sigma = 1.0; end
    out = (vec - mu) ./ sigma;
end
