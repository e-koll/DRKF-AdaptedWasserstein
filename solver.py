import numpy as np
from scipy.linalg import cholesky, cho_solve, solve, solve_triangular

_ASDP_TAU = 1.0/4.0
_ASDP_BETA = 1.0/9.0
_ASDP_GAMMA = 5.0/36.0

class InfeasiblePointError(ValueError):
    pass

def _sym(A):
    # symmetric part of A
    return (A + A.T) / 2.0

def _cholesky(A):
    # Factor the symmetric part of A as L L^T, with L lower-triangular
    # and positive diagonal entries.
    return cholesky(_sym(A), lower=True)

def _logdet_cholesky(L):
    # Compute log det A from its Cholesky factor A = L L^T:
    # log det A = 2 sum_i log L_ii, using the positive diagonal entries of L.
    return 2.0 * np.log(np.diag(L)).sum()

def _logdet_derivatives(L, directions):
    # Compute the gradient and Hessian of -log det F, with F = L L^T and D_i = partial_i F:
    # -Tr(F^-1 D_i) and Tr(F^-1 D_i F^-1 D_j), using Cholesky solves.
    p, k, _ = directions.shape
    rhs = directions.transpose(1, 0, 2).reshape(k, p * k)
    result = cho_solve((L, True), rhs, check_finite=False)
    result = result.reshape(k, p, k).transpose(1, 0, 2)
    grad = -np.trace(result, axis1=1, axis2=2)
    hess = np.einsum("iab,jba->ij", result, result, optimize=True)
    return grad, hess

def _low_rank_derivatives(K, left, right, offdiag, sign):
    # Reduce the trace terms to scalar products K_ij = u_i^T F^-1 u_j, as in (A.4).
    # A direction is rank-one or a sum of two rank-one matrices;
    # for the derivative with respect to S_t, the same formula holds with a negative sign.
    offdiag = np.asarray(offdiag, dtype=float)
    sign = np.asarray(sign, dtype=float)
    grad = -sign * (1.0 + offdiag) * K[left, right]

    aa = K[np.ix_(left, left)]
    bb = K[np.ix_(right, right)]
    ab = K[np.ix_(left, right)]
    ba = K[np.ix_(right, left)]
    counts = offdiag[:, None] * offdiag[None, :]
    hess = ((1.0 + counts) * aa * bb
            + (offdiag[:, None] + offdiag[None, :]) * ab * ba)
    hess *= sign[:, None] * sign[None, :]
    return grad, hess

def state_space_maps(A, C):
    # Rewrite the state-measurement equations as X = M_X Z and Y = M_Y Z,
    # with the noise process Z = (V_t; W_t)_{t in T}, as in (4.2).
    C = [np.asarray(c, dtype=float) for c in C]
    A = [np.asarray(a, dtype=float) for a in A]
    tau = len(C)
    m, n = C[0].shape

    d = m + n
    M_X = np.zeros((n * tau, d * tau))
    M_Y = np.zeros((m * tau, d * tau))
    for t in range(tau):
        x = slice(t*n, (t+1)*n)
        y = slice(t*m, (t+1)*m)
        if t:
            M_X[x] = A[t-1] @ M_X[(t-1)*n:t*n]
        M_X[x, t*d+m:(t+1)*d] = np.eye(n)
        M_Y[y] = C[t] @ M_X[x]
        M_Y[y, t*d:t*d+m] = np.eye(m)
    return M_X, M_Y

def innovation_transform(mean_maps, d):
    # Construct U = U(A^M), lower-triangular with identity diagonal blocks,
    # such that Sigma = U diag(A^Cov_{0:T}) U^T, as in Lemma 3.5.
    tau = len(mean_maps)
    U = np.eye(tau * d)
    for t in range(1, tau):
        M = np.asarray(mean_maps[t], dtype=float)
        U[t*d:(t+1)*d, :t*d] = M @ U[:t*d, :t*d]
    return U

class ASDPSolver:

    def __init__(self, M_X, M_Y, U_T, A_cov,
                 P=None, Q=None, R=None, rho=None):
        # Store the model and structural families and determine dimensions.
        # Compute P_t = Q_t = R_t and the barrier parameter; prepare the independent
        # coordinates, objective and ambiguity-budget coefficients, and partial derivatives.
        self.M_X = np.asarray(M_X, dtype=float)
        self.M_Y = np.asarray(M_Y, dtype=float)
        self.U_T = np.asarray(U_T, dtype=float)
        self.A_cov = [np.asarray(B, dtype=float) for B in A_cov]
        self.tau = len(self.A_cov)
        self.T = self.tau - 1
        self.d = self.A_cov[0].shape[0]
        self.rho = float(rho) if rho is not None else np.nan
        if not np.isfinite(self.rho) or self.rho <= 0:
            raise ValueError("rho must be positive and finite")

        self.n = self.M_X.shape[0] // self.tau
        self.m = self.M_Y.shape[0] // self.tau

        self.G = self.M_Y @ self.U_T
        self.H = self.M_X @ self.U_T

        self.R = []
        for t in range(self.tau):
            col = self.U_T[t*self.d:, t*self.d:(t+1)*self.d]
            self.R.append(_sym(col.T @ col))
        for weights in (P, Q, R):
            if weights is not None and (len(weights) != self.tau or not all(
                    np.allclose(w, r, rtol=1e-8, atol=1e-10)
                    for w, r in zip(weights, self.R))):
                raise ValueError("P, Q, R must match the weights inferred from U_T")

        self.Gamma = [_sym(Rt @ At @ Rt)
                      for Rt, At in zip(self.R, self.A_cov)]
        self.nu = self.tau * (3*self.d + self.n) + 1
        self.b0 = self.rho**2 - sum(np.trace(Rt @ At)
                                    for Rt, At in zip(self.R, self.A_cov))

        # the independent entries determining B^Cov_{0:T}, S_{0:T}, Z_{0:T} in one vector x
        self.b_rows, self.b_cols = np.triu_indices(self.d)
        self.s_rows, self.s_cols = np.triu_indices(self.n)
        nb, ns = len(self.b_rows), len(self.s_rows)
        stage_size = nb + ns + self.d**2
        self.n_vars = self.tau * stage_size
        indices = np.arange(self.n_vars).reshape(self.tau, stage_size)
        self.b_idx, self.s_idx, self.z_idx = np.split(indices, [nb, nb+ns], axis=1)

        self.c = np.zeros(self.n_vars)
        self.c[self.s_idx[:, self.s_rows == self.s_cols]] = -1.0
        self.db = np.zeros(self.n_vars)
        multiplicity = 1 + (self.b_rows != self.b_cols)
        self.db[self.b_idx] = -multiplicity * np.asarray(self.R)[:, self.b_rows, self.b_cols]
        self.db[self.z_idx[:, ::self.d+1]] = 2.0

        self.DS = np.zeros((ns, self.n, self.n))
        self.DS[np.arange(ns), self.s_rows, self.s_cols] = 1.0
        self.DS[np.arange(ns), self.s_cols, self.s_rows] = 1.0
        self.DW = np.zeros((nb + self.d**2, 2*self.d, 2*self.d))
        self.DW[np.arange(nb), self.d+self.b_rows, self.d+self.b_cols] = 1.0
        self.DW[np.arange(nb), self.d+self.b_cols, self.d+self.b_rows] = 1.0
        rows, cols = np.indices((self.d, self.d)).reshape(2, -1)
        z = nb + np.arange(self.d**2)
        self.DW[z, rows, self.d+cols] = 1.0
        self.DW[z, self.d+cols, rows] = 1.0

        self.filter_coords = []
        for t in range(self.tau):
            offsets = self.d * np.arange(t+1)[:, None]
            left = np.r_[(offsets+self.b_rows).ravel(), (t+1)*self.d+self.s_rows]
            right = np.r_[(offsets+self.b_cols).ravel(), (t+1)*self.d+self.s_cols]
            nb_active = (t+1)*nb
            indices = np.r_[self.b_idx[:t+1].ravel(), self.s_idx[t]]
            sign = np.r_[np.ones(nb_active), -np.ones(ns)]
            self.filter_coords.append((indices, left, right, left != right, sign, nb_active))

    def pack(self, B, S, Z):
        # Store the independent entries determining B^Cov_{0:T}, S_{0:T}, Z_{0:T}
        # in one vector x, with symmetric B_t and S_t.
        return np.concatenate((np.asarray(B)[:, self.b_rows, self.b_cols],
                               np.asarray(S)[:, self.s_rows, self.s_cols],
                               np.asarray(Z).reshape(self.tau, -1)), axis=1).ravel().astype(float)

    def unpack(self, x):
        # Recover (B_t, S_t, Z_t)_{t=0}^T represented by x, restoring the symmetric
        # matrices B_t and S_t from their independent entries.
        x = np.asarray(x, dtype=float)
        B = np.zeros((self.tau, self.d, self.d))
        S = np.zeros((self.tau, self.n, self.n))
        B[:, self.b_rows, self.b_cols] = B[:, self.b_cols, self.b_rows] = x[self.b_idx]
        S[:, self.s_rows, self.s_cols] = S[:, self.s_cols, self.s_rows] = x[self.s_idx]
        Z = x[self.z_idx].reshape(self.tau, self.d, self.d)
        return list(B), list(S), list(Z)

    def _covariances(self, B):
        # Compute the covariance matrix in (4.10) from Sigma = U diag(B_{0:T}) U^T;
        # return Sigma_{Y,Y}, Sigma_{X,Y}, and Sigma_{X,X}.
        GB = np.concatenate([self.G[:, t*self.d:(t+1)*self.d] @ Bt
                             for t, Bt in enumerate(B)], axis=1)
        HB = np.concatenate([self.H[:, t*self.d:(t+1)*self.d] @ Bt
                             for t, Bt in enumerate(B)], axis=1)
        return _sym(GB @ self.G.T), HB @ self.G.T, _sym(HB @ self.H.T)

    def barrier(self, x, derivatives=True):
        # Algorithm A-SDP, p. 20, lines 1-16 (Compute-Derivatives): compute the
        # gradient and Hessian using E_t and (A.5)-(A.7); also evaluate Phi(x).
        x = np.asarray(x, dtype=float)
        B, S, Z = self.unpack(x)
        Omega, XY, XX = self._covariances(B)
        L = _cholesky(Omega)
        value = -_logdet_cholesky(L)

        Cbar = solve_triangular(L, XY.T, lower=True, check_finite=False).T
        if derivatives:
            grad = np.zeros(self.n_vars)
            hess = np.zeros((self.n_vars, self.n_vars))

            Gbar = solve_triangular(L, self.G, lower=True, check_finite=False)
            J = np.zeros((self.d*self.tau, self.d*self.tau))

        for t in range(self.tau):
            q = (t+1)*self.m
            r = (t+1)*self.d
            row_x = slice(t*self.n, (t+1)*self.n)
            Ct = Cbar[row_x, :q]
            E = _sym(XX[row_x, row_x] - S[t] - Ct @ Ct.T)
            LE = _cholesky(E)
            value -= _logdet_cholesky(LE)
            if not derivatives:
                continue

            # Compute and add the time-t term to the sum (A.7).
            row_y = slice(t*self.m, (t+1)*self.m)
            Gnew = Gbar[row_y, :r]
            J[:r, :r] += Gnew.T @ Gnew

            # Use (A.5) and (A.6) to compute and store the scalar products
            # needed for computing the partial derivatives in (A.2) and (A.3).
            e = self.H[row_x, :r] - Ct @ Gbar[:q, :r]
            residual = np.column_stack((e, np.eye(self.n)))

            E_inv_residual = cho_solve((LE, True), residual,
                                       check_finite=False)
            K = _sym(residual.T @ E_inv_residual)
            K[:r, :r] += J[:r, :r]

            indices, a, b, off, sign, nb = self.filter_coords[t]
            gt, ht = _low_rank_derivatives(K, a, b, off, sign)
            grad[indices] += gt
            hess[np.ix_(indices, indices)] += ht

            if t < self.T:
                obs_gt, obs_ht = _low_rank_derivatives(
                    J[:r, :r], a[:nb], b[:nb], off[:nb],
                    np.ones(nb)
                )
                b_indices = indices[:nb]
                grad[b_indices] -= obs_gt
                hess[np.ix_(b_indices, b_indices)] -= obs_ht

        for t in range(self.tau):
            LS = _cholesky(S[t])
            W = np.block([[self.Gamma[t], Z[t]], [Z[t].T, B[t]]])
            LW = _cholesky(W)
            value -= _logdet_cholesky(LS) + _logdet_cholesky(LW)
            if derivatives:
                gS, hS = _logdet_derivatives(LS, self.DS)
                idx = self.s_idx[t]
                grad[idx] += gS
                hess[np.ix_(idx, idx)] += hS
                gW, hW = _logdet_derivatives(LW, self.DW)
                idx = np.r_[self.b_idx[t], self.z_idx[t]]
                grad[idx] += gW
                hess[np.ix_(idx, idx)] += hW

        g = self.b0 + self.db @ x
        if not np.isfinite(g) or g <= 0:
            raise InfeasiblePointError("Ambiguity budget g must be positive")
        value -= np.log(g)
        if not derivatives:
            return float(value)
        grad -= self.db / g
        hess += np.outer(self.db, self.db) / (g*g)
        return float(value), grad, _sym(hess)

    def compute_derivatives(self, x):
        _, grad, hess = self.barrier(x)
        return grad, hess

    def initial_point(self):
        # Algorithm A-SDP, p. 20, Phase 1 (before line 17), and Remark 4.18:
        # pick a strictly feasible x^(0), with B_t = A^Cov_t + delta I_d,
        # Z_t = R_t A^Cov_t, and S_t equal to half the conditional covariance.
        delta = self.rho**2 / (2.0 * sum(np.trace(R) for R in self.R))
        B = [At + delta*np.eye(self.d) for At in self.A_cov]
        Z = [Rt @ At for Rt, At in zip(self.R, self.A_cov)]
        Omega, XY, XX = self._covariances(B)
        L = _cholesky(Omega)
        Cbar = solve_triangular(L, XY.T, lower=True,
                                check_finite=False).T
        S = []
        for t in range(self.tau):
            q = (t+1)*self.m
            row_x = slice(t*self.n, (t+1)*self.n)
            Ct = Cbar[row_x, :q]
            covariance = _sym(XX[row_x, row_x] - Ct @ Ct.T)
            S.append(0.5 * covariance)
        x = self.pack(B, S, Z)
        self.barrier(x, derivatives=False)
        return x

    def _newton_step(self, x, direction, hess):
        # Algorithm A-SDP, p. 20, lines 25-26: with lambda = ||Delta x||_x, set
        # alpha = (1 + lambda)/(1 + lambda + lambda^2) and update x <- x - alpha Delta x.
        decrement_sq = direction @ (hess @ direction)
        if not np.isfinite(decrement_sq) or decrement_sq < 0:
            raise RuntimeError("Invalid squared Newton decrement")
        decrement = np.sqrt(decrement_sq)
        damping = (1.0 + decrement) / (1.0 + decrement + decrement_sq)
        return x - damping*direction

    def _center(self, x, grad0, hess, max_iter):
        # Phase 2: Centering (Algorithm A-SDP, p. 20, between lines 17-18;
        # Remark 4.20, pp. 20-21).
        # Implement Nesterov's auxiliary centering Algorithm 5.3.33 in [Nes18]
        # to obtain a point sufficiently close to the analytic center:
        # ||grad Phi(x)||_x^* <= 1/9, as required by (4.16).
        auxiliary_t = 1.0
        grad = grad0
        for centering_steps in range(max_iter + 1):
            direction = solve(hess, grad, assume_a="pos", check_finite=False)
            decrement_sq = grad @ direction
            if decrement_sq <= _ASDP_TAU**2:

                return self._newton_step(x, direction, hess), centering_steps
            if centering_steps == max_iter:
                raise RuntimeError("Centering exceeded max_iter")
            v = solve(hess, grad0, assume_a="pos", check_finite=False)
            denom = grad0 @ v
            auxiliary_t -= _ASDP_GAMMA / np.sqrt(denom)
            residual = grad - auxiliary_t*grad0
            direction = solve(hess, residual, assume_a="pos", check_finite=False)
            x = self._newton_step(x, direction, hess)
            _, grad, hess = self.barrier(x)

    def solve(self, eps=1e-2, max_iter=10000, verbose=False):
        # Algorithm A-SDP (p. 20, lines 17-28): initialization, centering, and path-following.
        # Stop when s*epsilon >= theta + sqrt(theta)/8 + 1/72;
        # return (B_t, S_t, Z_t)_{t=0}^T and the objective value sum_t Tr(S_t).
        if not np.isfinite(eps) or eps <= 0:
            raise ValueError("eps must be positive")
        if not isinstance(max_iter, int) or max_iter < 1:
            raise ValueError("max_iter must be a positive integer")

        # Phase 1: Initialization (line 17).
        s = 0.0
        x = self.initial_point()
        _, grad0, hess0 = self.barrier(x)
        direction0 = solve(hess0, grad0, assume_a="pos", check_finite=False)
        decrement0_sq = grad0 @ direction0

        # Phase 2: Centering (between lines 17-18).
        centering_steps = 0
        if decrement0_sq > _ASDP_BETA**2:
            x, centering_steps = self._center(x, grad0, hess0, max_iter)

        # Phase 3: Path-following (lines 19-27); stopping rule in line 20.
        target = self.nu + np.sqrt(self.nu)/8.0 + 1.0/72.0
        for path_steps in range(max_iter + 1):
            if s*eps >= target:
                break
            if path_steps == max_iter:
                raise RuntimeError("Path-following exceeded max_iter")
            _, grad, hess = self.barrier(x)
            # Lines 22-24: solve for v, update s, and compute Delta x.
            v = solve(hess, self.c, assume_a="pos", check_finite=False)
            denom = self.c @ v
            s += _ASDP_GAMMA / np.sqrt(denom)
            direction = solve(hess, grad + s*self.c, assume_a="pos",
                              check_finite=False)
            x = self._newton_step(x, direction, hess)
            if verbose and (path_steps+1) % 25 == 0:
                print(f"Iteration {path_steps+1}: s={s:.5g}, objective={-self.c@x:.8g}")

        B, S, Z = self.unpack(x)
        objective = float(sum(np.trace(St) for St in S))
        if verbose:
            print(f"Objective: {objective:.8g}")
            print(f"Centering steps: {centering_steps}; path steps: {path_steps}")
        return B, S, Z, objective

def a_sdp_solver(M_X, M_Y, U_T, A_cov, P=None, Q=None, R=None,
                 rho=None, eps=1e-2, max_iter=10000, verbose=False):
    # Run Algorithm A-SDP (p. 20) to compute an epsilon-optimal solution of (SDP);
    # return (B_t, S_t, Z_t)_{t=0}^T and the objective value sum_t Tr(S_t).
    return ASDPSolver(M_X, M_Y, U_T, A_cov, P, Q, R, rho).solve(
        eps=eps, max_iter=max_iter, verbose=verbose
    )
