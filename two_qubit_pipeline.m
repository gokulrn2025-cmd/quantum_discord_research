function out = two_qubit_pipeline(M, route, beta, tau, tol)
% TWO_QUBIT_PIPELINE  Two-qubit correlation pipeline in GNU Octave.
%
% Usage:
%   out = two_qubit_pipeline(M)                  % auto route: state or Gibbs
%   out = two_qubit_pipeline(M, 'gibbs', 1.0)    % thermal state
%   out = two_qubit_pipeline(M, 'proxy', 1.0)    % Hermitianized Gibbs proxy
%   out = two_qubit_pipeline(M, 'state')         % force density-matrix route
%
% M must be a 4x4 complex matrix. beta > 0 for Gibbs/proxy routes.
% Quantum discord is estimated by numerical minimization over projective
% measurements on subsystem B (theta, phi); it is not a closed-form result.

  if nargin < 2 || isempty(route), route = 'auto'; end
  if nargin < 3 || isempty(beta), beta = 1.0; end
  if nargin < 4 || isempty(tau), tau = 1e-10; end
  if nargin < 5 || isempty(tol), tol = 1e-10; end

  if ~isequal(size(M), [4 4])
    error('M must be a 4x4 matrix.');
  end
  if ~isnumeric(M) || any(~isfinite(M(:)))
    error('M must contain finite numeric entries.');
  end

  I2 = eye(2);
  sx = [0 1; 1 0];
  sy = [0 -1i; 1i 0];
  sz = [1 0; 0 -1];
  pauli = {I2, sx, sy, sz};
  Y = kron(sy, sy);

  % STEP 1: Hermiticity diagnostic
  Mdag = M';
  deltaH = norm(M - Mdag, 'fro') / max(norm(M, 'fro'), tol);
  isHermitian = (deltaH <= tau);

  % STEP 2: Pauli-tensor coefficients c(mu,nu)
  coeff = zeros(4,4);
  for mu = 1:4
    for nu = 1:4
      P = kron(pauli{mu}, pauli{nu});
      coeff(mu,nu) = trace(P * M) / 4;
    end
  end
  reconstructedM = zeros(4,4);
  for mu = 1:4
    for nu = 1:4
      reconstructedM = reconstructedM + coeff(mu,nu) * ...
                       kron(pauli{mu}, pauli{nu});
    end
  end
  blochA = coeff(2:4,1);
  blochB = coeff(1,2:4).';
  T = coeff(2:4,2:4);

  % STEP 3: Route input operator to a valid density matrix
  route = lower(route);
  traceM = trace(M);
  eigM = eig((M + Mdag)/2);
  minEigM = min(real(eigM));

  switch route
    case 'auto'
      if isHermitian && abs(traceM - 1) <= 100*tau && minEigM >= -tol
        routeUsed = 'state';
      elseif isHermitian
        routeUsed = 'gibbs';
      else
        routeUsed = 'proxy';
      end
    case {'state','gibbs','proxy'}
      routeUsed = route;
    otherwise
      error('route must be auto, state, gibbs, or proxy.');
  end

  if strcmp(routeUsed, 'state')
    if ~isHermitian
      error('State route requires a Hermitian input matrix.');
    end
    rho0 = (M + Mdag)/2;
    if abs(trace(rho0)) < tol
      error('Cannot normalize: input has approximately zero trace.');
    end
    rho0 = rho0 / trace(rho0);
    [rho, projectionSize] = project_psd(rho0, tol);
  elseif strcmp(routeUsed, 'gibbs')
    if ~isHermitian
      error('Gibbs route requires a Hermitian input; use proxy for non-Hermitian M.');
    end
    if beta <= 0, error('beta must be positive.'); end
    H = (M + Mdag)/2;
    rho = thermal_state(H, beta);
    projectionSize = 0;
  else
    if beta <= 0, error('beta must be positive.'); end
    Heff = (M + Mdag)/2;
    rho = thermal_state(Heff, beta);
    projectionSize = 0;
  end

  % Validate resulting state
  rho = (rho + rho')/2;
  rho = rho / trace(rho);
  rhoEig = eig(rho);
  if min(real(rhoEig)) < -100*tol
    error('Constructed rho is not positive semidefinite.');
  end

  % STEP 4: Spin flips
  Mtilde = Y * conj(M) * Y;
  rhotilde = Y * conj(rho) * Y;

  % STEP 5: R products and Hermitian square-root form
  Rprod = rho * rhotilde;
  sqrtRho = psd_sqrt(rho, tol);
  middle = sqrtRho * rhotilde * sqrtRho;
  Rherm = psd_sqrt(middle, tol);
  Rherm = (Rherm + Rherm')/2;
  hermiticityRprod = norm(Rprod - Rprod', 'fro') / ...
                     max(norm(Rprod,'fro'), tol);

  % STEP 6: Wootters concurrence
  % Eigenvalues of sqrt(sqrt(rho)*rhotilde*sqrt(rho)) are the
  % non-negative square roots used in Wootters' formula.
  lambda = sort(real(eig(Rherm)), 'descend');
  lambda(lambda < 0 & lambda > -100*tol) = 0;
  lambda = max(lambda, 0);
  concurrence = max(0, lambda(1) - sum(lambda(2:4)));

  % STEP 7: Quantum discord, projective measurement on B
  rhoA = partial_trace_B(rho);
  rhoB = partial_trace_A(rho);
  SA = von_neumann_entropy(rhoA, tol);
  SB = von_neumann_entropy(rhoB, tol);
  SAB = von_neumann_entropy(rho, tol);
  mutualInfo = SA + SB - SAB;

  [classicalCorr, bestTheta, bestPhi, conditionalEntropy] = ...
      optimize_measurement_B(rho, SA, tol);
  discord = mutualInfo - classicalCorr;
  if discord < 0 && discord > -1e-8, discord = 0; end

  % Output structure
  out = struct();
  out.input = M;
  out.hermiticity_delta = deltaH;
  out.is_hermitian = isHermitian;
  out.pauli_coefficients = coeff;
  out.reconstructed_matrix = reconstructedM;
  out.pauli_reconstruction_error = norm(M-reconstructedM,'fro');
  out.bloch_A = blochA;
  out.bloch_B = blochB;
  out.correlation_T = T;
  out.route = routeUsed;
  out.rho = rho;
  out.rho_eigenvalues = sort(real(eig(rho)), 'ascend');
  out.psd_projection_size = projectionSize;
  out.operator_spin_flip = Mtilde;
  out.state_spin_flip = rhotilde;
  out.R_product = Rprod;
  out.R_hermitian_sqrt = Rherm;
  out.R_product_hermiticity_error = hermiticityRprod;
  out.concurrence_lambdas = lambda;
  out.concurrence = concurrence;
  out.rho_A = rhoA;
  out.rho_B = rhoB;
  out.entropy_A = SA;
  out.entropy_B = SB;
  out.entropy_AB = SAB;
  out.mutual_information = mutualInfo;
  out.classical_correlation_B = classicalCorr;
  out.discord_B = discord;
  out.optimal_theta = bestTheta;
  out.optimal_phi = bestPhi;
  out.conditional_entropy = conditionalEntropy;
end


function rho = thermal_state(H, beta)
  H = (H + H')/2;
  % Shift by the smallest eigenvalue to avoid unnecessary overflow.
  emin = min(real(eig(H)));
  E = expm(-beta * (H - emin*eye(4)));
  rho = E / trace(E);
  rho = (rho + rho')/2;
end


function [Xproj, correction] = project_psd(X, tol)
  X = (X + X')/2;
  [V,D] = eig(X);
  d = real(diag(D));
  d2 = max(d, 0);
  Xproj = V * diag(d2) * V';
  Xproj = (Xproj + Xproj')/2;
  if trace(Xproj) <= tol
    error('PSD projection has zero trace.');
  end
  Xproj = Xproj / trace(Xproj);
  correction = norm(Xproj-X, 'fro');
end


function S = psd_sqrt(X, tol)
  X = (X + X')/2;
  [V,D] = eig(X);
  d = real(diag(D));
  d(d < 0 & d > -100*tol) = 0;
  d = max(d,0);
  S = V * diag(sqrt(d)) * V';
  S = (S + S')/2;
end


function S = von_neumann_entropy(X, tol)
  X = (X + X')/2;
  d = real(eig(X));
  d = max(d,0);
  d = d(d > tol);
  if isempty(d)
    S = 0;
  else
    S = -sum(d .* log2(d));
  end
end


function rhoA = partial_trace_B(rho)
  rhoA = zeros(2,2);
  for a = 1:2
    for ap = 1:2
      for b = 1:2
        ia = 2*(a-1)+b;
        ib = 2*(ap-1)+b;
        rhoA(a,ap) = rhoA(a,ap) + rho(ia,ib);
      end
    end
  end
end


function rhoB = partial_trace_A(rho)
  rhoB = zeros(2,2);
  for b = 1:2
    for bp = 1:2
      for a = 1:2
        ia = 2*(a-1)+b;
        ib = 2*(a-1)+bp;
        rhoB(b,bp) = rhoB(b,bp) + rho(ia,ib);
      end
    end
  end
end


function [J, thetaBest, phiBest, minConditionalEntropy] = ...
             optimize_measurement_B(rho, SA, tol)
  % Coarse global angular scan followed by local refinement.
  nTheta = 25;
  nPhi = 48;
  best = Inf;
  thetaBest = 0;
  phiBest = 0;

  for it = 0:nTheta
    theta = pi * it / nTheta;
    for ip = 0:nPhi-1
      phi = 2*pi * ip / nPhi;
      value = conditional_entropy_B(rho, theta, phi, tol);
      if value < best
        best = value;
        thetaBest = theta;
        phiBest = phi;
      end
    end
  end

  objective = @(x) conditional_entropy_B(rho, ...
       min(pi,max(0,x(1))), mod(x(2),2*pi), tol);
  options = optimset('Display','off','TolX',1e-8,'TolFun',1e-10, ...
                     'MaxIter',500);
  x = fminsearch(objective, [thetaBest,phiBest], options);
  thetaBest = min(pi,max(0,x(1)));
  phiBest = mod(x(2),2*pi);
  minConditionalEntropy = conditional_entropy_B(rho,thetaBest,phiBest,tol);
  J = SA - minConditionalEntropy;
end


function value = conditional_entropy_B(rho, theta, phi, tol)
  % Orthonormal measurement basis on B:
  % |psi0> = [cos(theta/2); exp(i phi) sin(theta/2)]
  % |psi1> = [sin(theta/2); -exp(i phi) cos(theta/2)]
  c = cos(theta/2);
  s = sin(theta/2);
  e = exp(1i*phi);
  ket0 = [c; e*s];
  ket1 = [s; -e*c];
  projectors = {ket0*ket0', ket1*ket1'};
  I2 = eye(2);
  value = 0;

  for k = 1:2
    P = projectors{k};
    K = kron(I2,P);
    post = K * rho * K;
    p = real(trace(post));
    if p > tol
      conditionalA = partial_trace_B(post) / p;
      value = value + p * von_neumann_entropy(conditionalA,tol);
    end
  end
end
