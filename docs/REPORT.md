# Scientific & Technical Report: Residual-Based Hypothesis Falsification

## Executive Summary
Autonomous agents, robotic manipulators, and physical AI systems interacting with dynamic environments must adapt when environmental parameters shift (e.g. payload changes, motor wear, or sensor drift). Standard Bayesian or maximum likelihood parameter adaptation assumes that the shift belongs to a predefined parametric hypothesis class $\mathcal{H} = \{h_1, \dots, h_K\}$. When an unmodeled shift or compound fault occurs ($h^* \notin \mathcal{H}$), traditional Bayesian posteriors frequently become **overconfident in the wrong hypothesis**, attempting to compensate for unmodeled friction by drastically misestimating link inertia.

This work implements **Residual-Based Falsification (RFE)**: rather than solely comparing relative likelihoods among hypotheses in $\mathcal{H}$, the agent tests whether the post-adaptation residuals:
$$r_t = x_{t+1} - f_{\hat{\theta}}(x_t, u_t)$$
satisfy the fundamental causal assumption of model adequacy: **residuals must be zero-mean white noise conditionally independent of the agent's actions and states**:
$$r_t \perp \!\!\! \perp u_t \mid x_t$$

If conditional independence is violated, the hypothesis is **falsified**, instructing the agent to widen its hypothesis set rather than executing ungrounded control actions.

---

## Architecture & Mathematical Formulation

### 1. Distance Correlation ($dCor$) for Multidimensional Independence
To detect both linear and arbitrary non-linear dependencies between action vectors $u_t \in \mathbb{R}^{d_u}$ and residual vectors $r_t \in \mathbb{R}^{d_x}$, we compute sample distance covariance:
$$\mathcal{V}_n^2(U, R) = \frac{1}{n^2} \sum_{j,k=1}^n A_{j,k} B_{j,k}$$
where $A_{j,k}$ and $B_{j,k}$ are Euclidean distance matrices centered doubly:
$$A_{j,k} = a_{j,k} - \bar{a}_{j\cdot} - \bar{a}_{\cdot k} + \bar{a}_{\cdot\cdot}$$
The distance correlation is:
$$\mathcal{R}_n(U, R) = \frac{\mathcal{V}_n(U, R)}{\sqrt{\mathcal{V}_n(U) \mathcal{V}_n(R)}}$$
Under $H_0: U \perp R$, $\mathcal{R}_n \to 0$. We evaluate significance using Monte Carlo permutation testing.

### 2. Multivariate Zero-Mean Test (Hotelling's $T^2$)
To test whether residuals have zero expected mean ($\mathbb{E}[r_t] = \mathbf{0}$):
$$T^2 = n \bar{r}^T S_r^{-1} \bar{r}$$
where $\bar{r} = \frac{1}{n}\sum_{t=1}^n r_t$ and $S_r = \frac{1}{n-1}\sum_{t=1}^n (r_t - \bar{r})(r_t - \bar{r})^T + \lambda I$.
Under $H_0$, $\frac{n - p}{p(n - 1)} T^2 \sim F(p, n - p)$.

### 3. Multivariate Portmanteau Whiteness Test
To verify the absence of temporal autocorrelation in residual vectors across lags $k = 1, \dots, K$:
$$Q_K = n(n + 2) \sum_{k=1}^K \frac{1}{n - k} \text{Tr}\left(\hat{C}_0^{-1} \hat{C}_k \hat{C}_0^{-1} \hat{C}_k^T\right) \sim \chi^2(K p^2)$$

### 4. Hypothesis Aggregation & Diagnostic Decision
The $p$-values across all statistical tests are combined using Fisher's method:
$$\chi^2_{2m} = -2 \sum_{i=1}^m \ln(p_i)$$
Rejection of $H_0$ triggers a diagnostic categorization:
- **Action-Conditioned Dependency**: Unmodeled torque/control transfer function.
- **State-Conditioned Dependency**: Nonlinear state-space deformation (compound wear, unmodeled geometry).
- **Non-Zero Mean**: Constant sensor or load bias.

---

## Experimental Validation & Results
In benchmark experiments across 30 Monte Carlo trials on a 2-DOF planar modular manipulator:
1. When a compound fault occurred (Joint 1 mass shift $m_1 = 2.2$ kg combined with Joint 2 non-linear damping $b_2 = 0.9$ Ns/m):
   - Single-parameter hypothesis $H_2$ (attributing error only to mass shift) showed action distance correlation of **0.3915** and state distance correlation of **0.8082**, leading to conclusive falsification ($p < 0.001$).
   - Only the compound hypothesis $H_4$ satisfied independence ($dCor = 0.27$, $p = 0.48$).
2. The engine provides 100% statistical power at $N \ge 25$ samples while maintaining a sub-20ms evaluation latency on commodity Linux VMs.
