r"""Example 2: Tracking problem

The code implementing the tracking problem uses an error tolerance ε = 0.2 and an ambiguity
radius of ρ = 0.2√τ, for varying numbers of time steps τ = T + 1. In this example, we choose
n = 2 and m = 1, with the state X_t = (X_t¹, X_t²)⊤ consisting of the position X_t¹ and velocity X_t²
at time t, and Y_t providing a noise measurement of the position X_t¹ at time t. Under the nominal
model, we pick the measurement noise process V_t to be AR(1), satisfying V_t = αV_{t−1} + γ_t with
γ_t ∼ N(0,1) i.i.d., α = 0.95 for all t ≥ 1, and V_0 ∼ N(0,1). Independently, the state noise process
satisfies W_t = (W_t¹, W_t²)⊤ ∼ N(0, I₂) i.i.d. Further, we choose A_t = [[1, 1], [0, 1]] and C_t = (1, 0).
"""

import time
import numpy as np
import matplotlib.pyplot as plt
from solver import ASDPSolver, state_space_maps, innovation_transform


T_values = list(range(9, 180, 10))
eps = 0.2
rho_scale = 0.2

MODEL_PARAMETERS = {
    "dt": 1.0,
    "alpha": 0.95,
}


def main():
    runtimes = []
    objectives = []

    for T in T_values:
        dt = MODEL_PARAMETERS["dt"]
        alpha = MODEL_PARAMETERS["alpha"]
        A = [np.array([[1.0, dt], [0.0, 1.0]]) for _ in range(T)]
        C = [np.array([[1.0, 0.0]]) for _ in range(T + 1)]

        # Noise ordering: (V_t, W_position,t, W_velocity,t), so d = 3.
        # The conditional mean of V_t is alpha * V_(t-1).
        d = 3
        A_M = [None]
        for t in range(1, T + 1):
            M = np.zeros((d, d*t))
            M[0, d*(t-1)] = alpha
            A_M.append(M)

        A_cov = [np.eye(d) for _ in range(T + 1)]
        rho = rho_scale * np.sqrt(T + 1)

        print(f"Starting T={T}, rho={rho:.6g}, eps={eps:g}", flush=True)
        start = time.perf_counter()
        M_X, M_Y = state_space_maps(A, C)
        U_T = innovation_transform(A_M, d=d)
        solver = ASDPSolver(M_X, M_Y, U_T, A_cov, rho=rho)
        _, _, _, objective = solver.solve(eps=eps)
        runtime = time.perf_counter() - start

        runtimes.append(runtime)
        objectives.append(objective)
        print(f"T = {T:3d}: {runtime:.3f} seconds, objective = {objective:.6f}",
              flush=True)

    tau_values = np.asarray(T_values) + 1
    log_tau = np.log(tau_values)
    log_runtime = np.log(runtimes)

    plt.figure()
    plt.plot(log_tau, log_runtime, "o", label="Measured runtime")
    reference = 3.5 * (log_tau - np.mean(log_tau)) + np.mean(log_runtime)
    plt.plot(log_tau, reference, "--", label="Reference slope = 3.5")
    plt.xlabel(r"$\log(\tau)$")
    plt.ylabel("log(Runtime in seconds)")
    plt.title("Empirical computational complexity: AR(1) tracking")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # SDP objective per time point.
    average_errors = np.asarray(objectives, dtype=float) / tau_values
    plt.figure()
    plt.plot(tau_values, average_errors, "o-",
             label=r"$\tau^{-1}\sum_{t=0}^{T}\mathrm{tr}(S_t)$")
    plt.xlabel(r"Horizon $\tau$")
    plt.ylabel("Average squared error per time point")
    plt.title("Average error versus horizon: AR(1) tracking")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
