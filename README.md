# Distributionally Robust Kalman Filtering

Implementation of Algorithm A-SDP and the paper’s two computational examples.

## Installation

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy scipy matplotlib
```

## Files and usage

- `solver.py`: Structured interior-point implementation of Algorithm A-SDP.
- `paper_example_1.py`: Classical versus adapted Wasserstein robustness, both restricted to the nominal mean and conditional-mean structure. Defaults: $\rho=1$, $\varepsilon=10^{-4}$.
- `paper_example_2.py`: Sequential position/velocity tracking experiment with AR(1) measurement noise ($\alpha=0.95$). Uses $\tau=10,20,\ldots,180$, $\rho=0.2\sqrt{\tau}$, and $\varepsilon=0.2$; plots runtime and average MSE.

```bash
python paper_example_1.py
python paper_example_2.py
```

Example 1 accepts `--rho` and `--eps`. Example 2’s settings are defined near the top of its file.

For the classical $W_2$ case, candidate laws also keep the nominal mean and conditional-mean structure. The code optimizes over conditional covariance blocks using a full-horizon Bures-Wasserstein constraint. The robust estimator is then obtained as the Gaussian conditional expectation under the least-favorable covariance. The adapted case follows the same procedure with the adapted Wasserstein constraint (one can show that the ideas behind the arguments in the paper carry over).

Example 2 displays:

- $\log(\mathrm{runtime})$ against $\log(\tau)$, where $\tau=T+1$, with a reference line of slope $3.5$.
- Average MSE per time point, $\frac{1}{\tau}\sum_{t=0}^{T}\operatorname{Tr}(S_t)$, against $\tau$.

## Solver output

```python
B, S, Z, objective = solver.solve(eps=0.2)
```

Returns conditional covariance blocks `B`, error matrices `S`, auxiliary matrices `Z`, and the objective $\sum_t\operatorname{Tr}(S_t)$.

## References

- *Distributionally robust Kalman filtering under adapted Wasserstein ambiguity*: Algorithm A-SDP and Section 4.6.
- Yurii Nesterov. *Lectures on Convex Optimization*. Springer, 2018.
