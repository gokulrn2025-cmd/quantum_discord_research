
clc;
clear;
close all;

% ==========================================
% TESTING DIFFERENT TWO-QUBIT QUANTUM STATES
% ==========================================

% TEST 1: Product state |00>
psi1 = [1; 0; 0; 0];
rho1 = psi1 * psi1';

% TEST 2: Bell state |Phi+>
psi2 = [1; 0; 0; 1] / sqrt(2);
rho2 = psi2 * psi2';

% TEST 3: Partially entangled pure state
theta = pi/6;
psi3 = [cos(theta); 0; 0; sin(theta)];
rho3 = psi3 * psi3';

% TEST 4: Werner mixed state
p = 0.6;
psi4 = [0; 1; -1; 0] / sqrt(2);
rho4 = p * (psi4 * psi4') + (1-p)*eye(4)/4;

% Store all matrices
states = {rho1, rho2, rho3, rho4};

names = {
    'Product State |00>';
    'Bell State |Phi+>';
    'Partially Entangled State';
    'Werner Mixed State'
};

% ==========================================
% RUN THE PIPELINE
% ==========================================

for k = 1:length(states)

    fprintf('\n====================================\n');
    fprintf('TEST %d: %s\n', k, names{k});
    fprintf('====================================\n');

    M = states{k};

    out = two_qubit_pipeline(M);

    fprintf('Trace: %.6f\n', trace(out.rho));

    fprintf('Hermiticity Error: %.3e\n', ...
        out.hermiticity_delta);

    fprintf('Concurrence: %.6f\n', ...
        out.concurrence);

    fprintf('Mutual Information: %.6f\n', ...
        out.mutual_information);

    fprintf('Classical Correlation: %.6f\n', ...
        out.classical_correlation_B);

    fprintf('Quantum Discord: %.6f\n', ...
        out.discord_B);

end

