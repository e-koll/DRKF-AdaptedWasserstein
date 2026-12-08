import argparse
import time
import numpy as np
from scipy.linalg import block_diag, cho_solve, cholesky, solve
from solver import ASDPSolver

# both restricted to laws satisfying (ACMS) with the nominal conditional mean structure.
U = np.eye(4)
U[2, 0] = 8.0
A = [np.diag([0.25**2, 1.0]) for _ in range(2)]
R = [U[:, 2*t:2*t+2].T @ U[:, 2*t:2*t+2] for t in range(2)]
MX = np.array([[0., 1., 0., 0.], [0., 0., 0., 1.]])
MY = np.array([[1., 0., 0., 0.], [0., 0., 1., 1.]])
NOMINAL = U @ block_diag(*A) @ U.T


def psd_sqrt(a):
    # matrix square-root
    values, vectors = np.linalg.eigh((a+a.T)/2)
    if values.min() < -1e-9 * max(1.0, np.max(np.abs(values))):
        raise ValueError("Matrix is not positive semidefinite")
    return (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T


def distances(B):
    # Bures-Wasserstein distance and adapted Bures-Wasserstein distance
    sigma = U @ block_diag(*B) @ U.T
    root = psd_sqrt(NOMINAL)
    w2 = np.trace(NOMINAL+sigma)-2*np.trace(psd_sqrt(root @ sigma @ root))
    aw2 = 0.0
    for a, b, r in zip(A, B, R):
        root = psd_sqrt(r @ a @ r)
        aw2 += np.trace(r @ (a+b))-2*np.trace(psd_sqrt(root @ b @ root))
    if min(w2, aw2) < -1e-8:
        raise ArithmeticError("Negative squared distance")
    return np.sqrt(np.maximum([w2, aw2], 0))


class ClassicalSolver(ASDPSolver):
    def __init__(self, rho):
        if not np.isfinite(rho) or rho <= 0:
            raise ValueError("rho must be finite and positive")
        self.rho = rho
        self.c = np.r_[np.zeros(6), -np.ones(2), np.zeros(16)]
        self.nu = 15
        constants = self.constraint_matrices(np.zeros(24))
        basis = [self.constraint_matrices(e) for e in np.eye(24)]
        self.blocks = [(a, np.array([b[j]-a for b in basis]), -1 if j == 2 else 1)
                       for j, a in enumerate(constants)]

    def unpack(self, x):
        # (B_t, S_t, Z_t) represented by x
        B = [np.array([[a, b], [b, c]]) for a, b, c in x[:6].reshape(2, 3)]
        return B, x[6:8].reshape(2, 1, 1), x[8:].reshape(4, 4)

    def constraint_matrices(self, x):
        # Assemble Sigma_t, the observation covariance, S_t, and the classical
        # Wasserstein constraint, together with the remaining ambiguity budget.
        B, S, Z = self.unpack(x)
        sigma = U @ block_diag(*B) @ U.T
        yy, xy, xx = MY @ sigma @ MY.T, MX @ sigma @ MY.T, MX @ sigma @ MX.T
        matrices = []
        for t in range(2):
            cross = xy[t:t+1, :t+1]
            matrices.append(np.block([[yy[:t+1, :t+1], cross.T],
                                      [cross, xx[t:t+1, t:t+1]-S[t]]]))
        matrices.extend([yy[:1, :1], *S])
        matrices.append(np.block([[NOMINAL, Z], [Z.T, sigma]]))
        budget = self.rho**2-np.trace(NOMINAL+sigma)+2*np.trace(Z)
        return matrices + [np.array([[budget]])]

    def initial_point(self):
        # Pick a strictly feasible initial point, as in Remark 4.18.
        adapted = ASDPSolver(MX, MY, U, A, rho=self.rho)
        B, S, _ = adapted.unpack(adapted.initial_point())
        return np.r_[[b[i, j] for b in B for i, j in [(0, 0), (0, 1), (1, 1)]],
                     np.asarray(S).ravel(), NOMINAL.ravel()]

    def barrier(self, x, derivatives=True):
        # Compute the barrier function Phi(x), its gradient and Hessian.
        value, gradient, hessian = 0.0, np.zeros(24), np.zeros((24, 24))
        for constant, directions, weight in self.blocks:
            a = constant + np.einsum("i,ijk->jk", x, directions)
            L = cholesky(a, lower=True)
            value -= weight*2*np.log(np.diag(L)).sum()
            if derivatives:
                k = a.shape[0]
                rhs = directions.transpose(1, 0, 2).reshape(k, -1)
                X = cho_solve((L, True), rhs).reshape(k, 24, k).transpose(1, 0, 2)
                gradient -= weight*np.trace(X, axis1=1, axis2=2)
                hessian += weight*np.einsum("iab,jba->ij", X, X)
        if not derivatives:
            return float(value)
        return float(value), gradient, (hessian+hessian.T)/2

    def _newton_step(self, x, direction, hessian):
        # Apply the damping parameter and check that x remains strictly feasible.
        trial = super()._newton_step(x, direction, hessian)
        self.barrier(trial, derivatives=False)
        return trial


def report(metric, solver, B, S, Z, objective):
    # Compute the robust estimator from the least-favorable covariance, check feasibility,
    # and report the estimator, cumulative MSE, and Wasserstein distance.
    scalars = np.asarray(S).ravel()
    sigma = U @ block_diag(*B) @ U.T
    yy, xy = MY @ sigma @ MY.T, MX @ sigma @ MY.T
    gains = [solve(yy[:t+1, :t+1], xy[t, :t+1], assume_a="pos") for t in range(2)]
    distance = distances(B)[0 if metric == "W2" else 1]
    if metric == "AW2":
        solver.barrier(solver.pack(B, S, Z), derivatives=False)
    else:
        x = np.r_[[b[i, j] for b in B for i, j in [(0, 0), (0, 1), (1, 1)]],
                  scalars, Z.ravel()]
        for matrix in solver.constraint_matrices(x):
            cholesky(matrix, lower=True)
    if distance > solver.rho+1e-7:
        raise ArithmeticError("Returned point exceeds the distance budget")
    gain = gains[1]
    print(f"  psi_0(Y_0) = {gains[0][0]:.8f} Y_0")
    print(f"  psi_1(Y_0,Y_1) = {gain[0]:.8f} Y_0 + {gain[1]:.8f} Y_1")
    print(f"  innovation form = {gain[1]:.8f} (Y_1 - 8 Y_0)")
    print(f"  innovation-form residual = {abs(gain[0]+8*gain[1]):.3e}")
    print(f"  SDP objective = {objective:.8f}; achieved distance = {distance:.8f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rho", type=float, default=1.0)
    parser.add_argument("--eps", type=float, default=1e-4)
    args = parser.parse_args()
    alternative = [np.diag([0.03125**2, 1.0]), np.diag([2.0**2, 1.0])]
    w2, aw2 = distances(alternative)
    print(f"Nominal/alternative distances: W2 = {w2:.8f}, AW2 = {aw2:.8f}")
    print(f"Robust optimization: rho = {args.rho:g}, eps = {args.eps:g}")
    adapted = ASDPSolver(MX, MY, U, A, rho=args.rho)
    for metric, solver in [("AW2", adapted), ("W2", ClassicalSolver(args.rho))]:
        start = time.perf_counter()
        B, S, Z, objective = solver.solve(eps=args.eps)
        print(f"\n{metric} ({time.perf_counter()-start:.3f} seconds)")
        report(metric, solver, B, S, Z, objective)
    print("\nPaper reference (rho=1): distances W2 ~0.24, AW2 ~2.48;")
    print("filter coefficients AW2 ~0.9, W2 ~0.25.")


if __name__ == "__main__":
    main()
