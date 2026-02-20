# as-rl
# JAX Market-Making: HJB vs. Linear ARS vs. Deep RL


## Results

| Metric | Math (HJB) | Linear ARS | Deep RL (MLP) |
|---|---|---|---|
| Mean PnL | 1,082.05 | 1,102.45 | 1,112.17 |
| Std Dev (Risk) | 50.48 | 61.65 | 63.30 |
| Certainty Equivalent | **954.63** | 912.41 | 911.86 |

The RL agents earn higher mean PnL but take on disproportionately more risk. The Math agent wins on the certainty equivalent `CE = E[PnL] - ½γ·Var[PnL]`, which is the correct metric for a risk-averse market maker.

## Architecture Overview

```
[1/4] Training Linear Agent
  └─ vmap(train_linear_agent) over 20 seeds
       └─ lax.scan over 10,000 ARS episodes
            └─ train_step: 16 perturbation directions × 2 (±ν)
                 └─ vmap(run_rollout_linear) — 32 parallel 600-step episodes
                      └─ lax.scan over 600 timesteps → step_env

[2/4] Training Deep RL Agent
  └─ Same structure, 64 directions, 114 MLP params, 10,400 episodes

[3/4] Validation (10M simulations)
  └─ vmap(simulate_triple) over 10,000,000 keys
       └─ lax.scan over 600 timesteps with GBM price dynamics
            └─ All 3 agents step on identical price paths and fill randomness

[4/4] Trajectory Visualization
  └─ simulate_triple_with_history (1 episode, full logging)
  └─ 4-panel matplotlib diagnostic
```

---

## Section-by-Section Breakdown

### 1. Config & State

**Market microstructure parameters** from the Guéant-Lehalle-Fernandez-Tapia (2013) model:

| Parameter | Value | Role |
|---|---|---|
| `sigma (σ)` | 0.3 | Midprice volatility. Drives the inventory risk penalty `½γσ²q²` during training, and the GBM price simulation during validation. |
| `A` | 0.9 | Baseline order arrival intensity. Market orders hit limit orders as a Poisson process with rate `Λ(δ) = A·exp(-k·δ)`. |
| `k` | 0.3 | Arrival decay rate. At `δ=1`, arrival rate is `0.9·exp(-0.3) ≈ 0.67`. At `δ=5`, it drops to `≈ 0.20`. |
| `gamma (γ)` | 0.1 | Risk aversion coefficient. Higher γ penalizes inventory more, producing tighter spreads at large positions. |
| `T` | 600.0 | Trading horizon in discrete timesteps. |
| `dt` | 1.0 | Length of each timestep. |
| `Q_max` | 20 | Hard inventory bounds at ±20 units. |

**ARS hyperparameters** are split between agent types:

| | Linear | Deep RL |
|---|---|---|
| Parameters | 8 (2×4 matrix) | 114 (MLP weights) |
| Perturbation directions | 16 | 64 |
| Top directions used | 8 | 32 |
| Learning rate | 0.02 | 0.02 |
| Exploration noise (ν) | 0.05 | 0.05 |

The MLP needs 4× more exploration directions to get a meaningful gradient estimate in its higher-dimensional weight space. The `n_top/n_directions = 0.5` ratio (use the best half) is kept consistent.

**State representation:**

```python
class EnvState(NamedTuple):
    t: float       # Current timestep
    q: int         # Inventory position
    cash: float    # Accumulated cash from trades
    price: float   # Current midprice
    done: bool     # Terminal flag
```

`NamedTuple` makes this a JAX pytree — `lax.scan` can carry it, `vmap` can batch over it, `jit` can trace through it. The `._replace()` method returns a new tuple with one field changed, which is how "mutation" works in JAX's functional paradigm.

**The `SIMULATE_TOY_MARKET` toggle** divides σ by 100 for price dynamics only (σ_price = 0.003 vs. 0.3). At raw σ=0.3 over 600 steps, annualized volatility would be ~730%, making PnL dominated by directional price exposure rather than spread capture. The `/100` keeps prices stable around 100 while still using the full σ=0.3 for the risk penalty and the analytical solution, matching the regime where the Guéant et al. solution was derived.

---

### 2. Physics Engine

**Feature extraction** produces a 4-dimensional input vector:

```python
@jit
def get_features(state):
    norm_t = state.t / Config.scale_t       # → [0, 1]
    norm_q = state.q / Config.scale_q       # → [-1, 1]
    return jnp.array([1.0, norm_t, norm_q, norm_q**2])
```

| Feature | Purpose |
|---|---|
| `1.0` | Bias term — lets the policy learn a constant base spread |
| `norm_t` | Time dependence — optimal spreads change as terminal time approaches |
| `norm_q` | Linear inventory dependence — skew bid/ask based on position sign |
| `norm_q²` | Quadratic inventory dependence — the HJB solution's spread scales with q², so this lets even the linear policy capture the dominant nonlinearity |

Without the `q²` feature, the linear agent would be limited to spreads that are linear in inventory — a much worse approximation of the optimal policy.

**Environment step (`step_env`)** implements one discrete-time step:

```python
@jit
def step_env(state, action, key):
    k1, k2, k_price = random.split(key, 3)
```

JAX uses a splittable functional PRNG (Threefry). `random.split` produces three independent sub-keys from one parent: `k1` for the bid fill, `k2` for the ask fill, `k_price` generated but unused inside `step_env` (exists because the same function is called during validation, where price updates happen externally via `._replace`).

**Fill mechanics:**

```python
d_b = jnp.clip(action[0], 0.1, 10.0)           # Bid displacement from midprice
d_a = jnp.clip(action[1], 0.1, 10.0)           # Ask displacement from midprice

lam_b = Config.A * jnp.exp(-Config.k * d_b)    # Poisson arrival intensity
prob_b = 1.0 - jnp.exp(-lam_b * Config.dt)     # P(≥1 fill in dt)

exec_buy = (random.uniform(k1) < prob_b) & (state.q < Config.Q_max)
exec_sell = (random.uniform(k2) < prob_a) & (state.q > -Config.Q_max)
```

The clip to `[0.1, 10.0]` prevents quoting at the midprice (guaranteed fill, zero profit) or infinitely wide (never fills). `1 - exp(-λ·dt)` is the exact Poisson CDF for the probability of at least one event in interval `dt`. The inventory constraint `& (state.q < Q_max)` prevents buying when already at maximum inventory.

**Cash accounting:**

```python
cash_delta = jnp.where(exec_buy, -(state.price - d_b), 0.0) +
             jnp.where(exec_sell, (state.price + d_a), 0.0)
```

Buy fills cost `price - δ_b` (midprice minus bid discount). Sell fills earn `price + δ_a` (midprice plus ask premium). The `jnp.where` is branchless — both paths compute, then one is selected — which is required inside `jit` (no Python `if` on traced values).

**Reward (the instantaneous Hamiltonian):**

```python
revenue = jnp.where(exec_buy, d_b, 0.0) + jnp.where(exec_sell, d_a, 0.0)
inventory_risk = 0.5 * Config.gamma * (Config.sigma**2) * (state.q**2) * Config.dt
reward = revenue - inventory_risk
```

Revenue is the spread captured per fill. The inventory penalty `½γσ²q²dt` runs every timestep regardless of fills — you pay it just for holding inventory. This is the term that drives inventory mean-reversion toward zero. Note that `state.q` (current inventory, before the trade) is used for the penalty, not `new_q`.

**Price is held constant** — `step_env` returns `state.price` unchanged. During training, the midprice stays at 100. The reward function already captures price risk through the `½γσ²q²` penalty, so GBM dynamics aren't needed for learning the spread policy. Price paths are only injected during validation via `._replace(price=...)`.

---

### 3. Mathematical Solution (HJB Benchmark)

Implements the **Guéant-Lehalle-Fernandez-Tapia (2013)** closed-form solution with inventory constraints `[-Q_max, Q_max]`.

**Key constants:**

```python
alpha = (Config.k/2.0) * Config.gamma * (Config.sigma**2)   # Diagonal penalty rate
eta = Config.A * (1.0 + Config.gamma/Config.k) ** (-(1.0 + Config.k/Config.gamma))  # Transition rate
```

- `α = (k/2)γσ²` — scales the running inventory cost on the diagonal
- `η = A(1 + γ/k)^(-(1+k/γ))` — the optimal fill rate, combining arrival intensity with the utility structure

**Tridiagonal matrix construction:**

```python
dim = 2 * Config.Q_max + 1    # 41 states: q ∈ {-20, ..., 0, ..., 20}
M_mat[i,i]   = alpha * (q**2)  # Diagonal: quadratic inventory penalty
M_mat[i,i+1] = -eta            # Upper off-diagonal: +1 inventory transition
M_mat[i,i-1] = -eta            # Lower off-diagonal: -1 inventory transition
```

This is the generator matrix from Guéant et al. Theorem 1. Each row is an inventory level. The diagonal encodes the running cost (higher for extreme inventories), and the off-diagonals encode the optimal transition rate between adjacent inventory states. The matrix is tridiagonal because inventory changes by ±1 per fill.

**Matrix exponential solve:**

```python
for j, t in enumerate(t_grid):
    v_grid[:, j] = scipy_expm(-M_mat * (Config.T - t)).dot(z_T)
```

For each of 601 time points: `w(q,t) = exp(-M·(T-t)) · 1`. The terminal condition `z_T = ones(41)` means all inventory states have equal value at `t=T` (mark-to-market, no liquidation penalty). The result is a `(41, 601)` lookup table — the full value function surface.

**Extracting optimal spreads:**

```python
@jit
def get_analytical_action(state, v_grid, constant_term):
    d_b = (1/k) * log(v_curr / v_plus)  + constant_term
    d_a = (1/k) * log(v_curr / v_minus) + constant_term
```

The optimal bid displacement is `(1/k)·log(w(q,t)/w(q+1,t)) + (1/γ)·log(1+γ/k)`. The ratio `w(q)/w(q+1)` encodes the inventory-dependent component: when `q` is large and positive, holding more inventory is costly, so `δ_b` increases (discouraging further buying). The constant `(1/γ)·log(1+γ/k)` is the base spread, independent of inventory and time.

At inventory limits, the spread is set to 100.0 — effectively refusing to trade in that direction.

---

### 4. Neural Network Definition (Deep RL Agent)

**MLP architecture** — `Input(4) → Dense(16, tanh) → Dense(2, linear)`:

```python
@jit
def mlp_forward(flat_weights, features):
    W1 = flat_weights[0:64].reshape((16, 4))     # 64 params
    b1 = flat_weights[64:80]                       # 16 params
    W2 = flat_weights[80:112].reshape((2, 16))     # 32 params
    b2 = flat_weights[112:114]                      # 2 params  → 114 total

    hidden = jax.nn.tanh(jnp.dot(W1, features) + b1)
    out = jnp.dot(W2, hidden) + b2
    return out                                      # → [δ_b, δ_a]
```

Weights are stored as a single flat `float64[114]` array rather than a pytree of matrices. ARS doesn't need structure — it adds Gaussian noise to the entire vector and evaluates the resulting policy. Flattening makes noise generation trivial: `noise = random.normal(key, (64, 114))`.

The `tanh` activation is the key difference from the linear agent. It enables learning non-linear interactions — e.g., "when inventory is high AND time is running out, widen spreads more than the sum of each effect alone."

**Xavier initialization:**

```python
W1 = random.normal(k1, (16, 4)) * jnp.sqrt(1.0/4.0)    # Scale by 1/√fan_in
W2 = random.normal(k2, (2, 16)) * jnp.sqrt(1.0/16.0)
b1 = jnp.zeros(16);  b2 = jnp.zeros(2)
```

Scales each weight matrix by `1/√fan_in` to keep activation variance stable through the network. Without this, the tanh would either saturate (outputs pinned near ±1, destroying the ARS signal) or collapse to zero at initialization. Zero-initialization would be even worse for a neural net — all hidden neurons would be identical, and ARS perturbations couldn't break the symmetry.

---

### 5. Rollouts & Training Logic

**Two rollout functions** — identical except for the policy computation:

```python
@jit
def run_rollout_linear(weights, key):
    action = jnp.dot(weights.reshape(2,4), feat)     # Matrix multiply

@jit
def run_rollout_deep(weights, key):
    action = mlp_forward(weights, feat)               # Forward pass
```

Each runs a full 600-step episode via `lax.scan`, returning total reward. `lax.scan` compiles the sequential loop into a single XLA kernel with no Python overhead at runtime.

**Unified ARS training step:**

```python
@partial(jit, static_argnums=(2, 3))
def train_step(weights, key, rollout_fn, is_deep):
```

`static_argnums=(2, 3)` tells JAX that `rollout_fn` and `is_deep` are compile-time constants. JAX compiles **two separate XLA programs** — one for `(run_rollout_linear, False)` and one for `(run_rollout_deep, True)`. The `if is_deep` branch resolves at trace time, not runtime.

**The ARS algorithm per step:**

1. **Generate perturbations:**
   ```python
   noise = random.normal(noise_key, (n_dir, weights.shape[0]))
   w_plus  = weights + 0.05 * noise     # (n_dir, n_params)
   w_minus = weights - 0.05 * noise
   ```

2. **Evaluate all perturbations in parallel:**
   ```python
   r_plus  = vmap(rollout_fn)(w_plus, rollout_keys)   # (n_dir,)
   r_minus = vmap(rollout_fn)(w_minus, rollout_keys)
   ```
   `vmap` vectorizes across the batch — all `n_dir` rollouts (each 600 steps) run simultaneously on GPU.

3. **Select top directions and compute gradient estimate:**
   ```python
   scores = jnp.maximum(r_plus, r_minus)
   top_idx = jnp.argsort(scores)[::-1][:n_top]     # Best half
   r_diff = r_plus - r_minus
   std_r = jnp.std(r_diff[top_idx]) + 1e-6         # Normalize
   ```

4. **Accumulate step direction:**
   ```python
   def sum_body(i, step_acc):
       idx = top_idx[i]
       return step_acc + (r_diff[idx] / std_r) * noise[idx]
   step_dir = lax.fori_loop(0, n_top, sum_body, step_dir)
   ```
   `lax.fori_loop` is required instead of a Python `for` loop because `top_idx` is a traced value (computed at runtime by `argsort`). You can't index with traced values inside a Python loop under `jit`.

5. **Update weights:**
   ```python
   new_weights = weights + (step_size / (n_top * sigma_expl)) * step_dir
   ```

**Agent-level training wrappers:**

```python
@partial(jit, static_argnums=(1,))
def train_linear_agent(key, n_episodes):
    weights = jnp.zeros(8)                # Start from "do nothing" policy
    (final_weights, _), scores = lax.scan(loop_body, (weights, key), None, length=n_episodes)

@partial(jit, static_argnums=(1,))
def train_deep_agent(key, n_episodes):
    weights = get_initial_mlp_weights(k1)  # Xavier init (not zeros — symmetry breaking)
    (final_weights, _), scores = lax.scan(loop_body, (weights, k2), None, length=n_episodes)
```

`lax.scan` over `n_episodes` compiles the entire training loop into a single XLA program. The linear agent starts from zeros (all features map to 0, clipped to δ=0.1). The MLP requires Xavier initialization to break symmetry — zero-init would make all hidden neurons identical.

---

### 6. Validation Simulation & History Gathering

**Triple simulation (for statistics):**

```python
@jit
def simulate_triple(key, lin_weights, deep_weights, v_grid, constant_term):
```

Three agents start from identical initial states `(t=0, q=0, cash=0, price=100)` and face the same market each timestep.

**Shared price dynamics (GBM):**

```python
sigma_p = Config.sigma / 100.0 if Config.SIMULATE_TOY_MARKET else Config.sigma
z = random.normal(k_price)
price_ret = jnp.exp(-0.5*(sigma_p**2)*Config.dt + sigma_p*jnp.sqrt(Config.dt)*z)
```

Geometric Brownian motion: `S_{t+1} = S_t · exp(-½σ²dt + σ√dt·Z)`. The `-½σ²dt` Itô correction makes price a martingale (no drift). All three agents see the same `price_ret` and the same `k_step` (fill randomness) each timestep — PnL differences come purely from strategy, not from seeing different markets.

**Per-agent step pattern:**

```python
act_m = get_analytical_action(s_m, v_grid, constant_term)  # Table lookup
next_s_m, _ = step_env(s_m, act_m, k_step)                 # Env step (price frozen)
next_s_m = next_s_m._replace(price=s_m.price * price_ret)  # Override with GBM price
```

The reward from `step_env` is discarded (`_`) — validation only cares about terminal PnL. The `._replace` pattern injects the shared GBM price after `step_env` returns, since `step_env` holds price constant by design.

**Terminal PnL:**

```python
return (f_m.cash + f_m.q * f_m.price,   # Mark-to-market: cash + inventory × final price
        f_l.cash + f_l.q * f_l.price,
        f_d.cash + f_d.q * f_d.price)
```

**History-recording variant (for plotting):**

```python
@jit
def simulate_triple_with_history(key, lin_weights, deep_weights, v_grid, constant_term):
```

Identical logic, but the `lax.scan` body returns a log dictionary instead of `None`:

```python
log = {
    'price': s_m.price,
    'q_m': s_m.q, 'cash_m': s_m.cash, 'act_m_b': act_m[0], 'act_m_a': act_m[1],
    'q_l': s_l.q, 'cash_l': s_l.cash, 'act_l_b': act_l[0], 'act_l_a': act_l[1],
    'q_d': s_d.q, 'cash_d': s_d.cash, 'act_d_b': act_d[0], 'act_d_a': act_d[1],
}
return (next_states..., k), log
```

`lax.scan` automatically stacks the per-step dictionaries — `history['price']` becomes `float64[600]`, `history['q_m']` becomes `int[600]`, etc. This is the standard JAX pattern for recording trajectories inside JIT'd code without Python list appends.

**`run_experiment` orchestrator:**

```python
def run_experiment(n_train=800, n_sims=1000000):
```

1. **Train linear** — `vmap(train_linear_agent)` over 20 seeds → pick best
2. **Train deep** — `vmap(train_deep_agent)` over 20 seeds, `n_train + 400` episodes → pick best
3. **Validate** — `vmap(simulate_triple)` over `n_sims` keys → compute mean, std, certainty equivalent
4. **Plot** — `simulate_triple_with_history` for one episode → 4-panel matplotlib figure

`.block_until_ready()` is called after each phase because JAX operations are asynchronous. Without it, `time.time()` would measure dispatch time, not actual GPU execution time.

**Four diagnostic plots:**

| Panel | Shows | What to look for |
|---|---|---|
| PnL Over Time | `cash + q × price` per step | How profits accumulate; sensitivity to price swings |
| Inventory Levels | `q` for each agent | Math agent should mean-revert tightly; RL agents may drift |
| Bid Spread | `δ_b` action over time | Math spread varies with q and t; reveals what RL learned |
| Asset Price | Shared GBM path | Context for whether PnL came from strategy or price luck |

---

## Running

Designed for Google Colab with a T4 GPU:

```python
# In Colab, select Runtime → Change runtime type → T4 GPU
run_experiment(n_train=10000, n_sims=10_000_000)
```

| Phase | Approximate Time (T4) |
|---|---|
| Linear training (20 seeds × 10K episodes) | ~24s |
| Deep training (20 seeds × 10.4K episodes) | ~51s |
| 10M validation simulations | ~23s |

Total compute per run: ~3.84 billion training environment steps + 6 billion validation steps.

## Key Design Decisions

- **ARS over PPO:** Derivative-free optimization avoids the need for a critic network, value function estimation, or advantage computation. For low-dimensional policies (8–114 params), ARS is competitive with policy gradient methods and far simpler to implement in pure JAX.
- **Constant price during training:** The spread-setting policy doesn't need price dynamics — the `½γσ²q²` reward penalty already captures inventory risk. This avoids confounding the RL signal with price noise.
- **Shared randomness during validation:** All agents see the same price path and fill draws, so PnL differences are attributable to strategy alone.
- **Flat weight vectors for the MLP:** ARS perturbs weights uniformly, so pytree structure adds no value. Flattening simplifies noise generation to a single `random.normal` call.
- **`lax.scan` everywhere:** Every sequential loop (timesteps, episodes, training iterations) is a `lax.scan`, and every parallel loop (rollouts, seeds, simulations) is a `vmap`. This lets XLA compile the full pipeline into fused GPU kernels.

## References

- Guéant, O., Lehalle, C.-A., & Fernandez-Tapia, J. (2013). *Dealing with the inventory risk: a solution to the market making problem.* Mathematics and Financial Economics, 7(4), 477–507.
- Avellaneda, M., & Stoikov, S. (2008). *High-frequency trading in a limit order book.* Quantitative Finance, 8(3), 217–224.
- Mania, H., Guy, A., & Recht, B. (2018). *Simple random search provides a competitive approach to reinforcement learning.* NeurIPS.
- Cartea, Á., Jaimungal, S., & Penalva, J. (2015). *Algorithmic and High-Frequency Trading.* Cambridge University Press.
- Jerome, J., Sánchez-Betancourt, L., Savani, R., & Herdegen, M. (2023). *Mbt-gym: Reinforcement learning for model-based limit order book trading.* ACM ICAIF.
