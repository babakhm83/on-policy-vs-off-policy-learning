# On-Policy vs. Off-Policy Learning and Risk-Sensitive Decision-Making on CliffWalking

A controlled empirical study of tabular SARSA and Q-Learning on the Gymnasium `CliffWalking-v1` task, developed as the second assignment of a Reinforcement Learning course. Both algorithms are implemented from scratch and compared in a deterministic and a stochastic ("slippery") version of the environment, and an exponential utility function is introduced to study how risk-averse and risk-seeking objectives change learning dynamics and final behavior.

---

## Overview

CliffWalking is a 4 × 12 grid world (48 states, 4 actions). The agent starts at the bottom-left cell and must reach the bottom-right goal; each step costs −1, and stepping onto one of the ten cliff cells costs −100 and sends the agent back to the start without ending the episode. The cliff makes the difference between on-policy and off-policy learning visible: SARSA learns the value of the ε-greedy policy it actually follows (including exploratory mistakes), while Q-Learning learns the value of the greedy policy.

**Objectives:**

1. Analyze the environment's structure, reward function, transition function, and termination conditions (including the `terminated` vs. `truncated` distinction).
2. Build a slippery variant by wrapping the deterministic environment (an `ActionWrapper`) so that the executed action differs from the chosen one with controllable probability, without reimplementing the environment.
3. Implement tabular SARSA and Q-Learning from scratch with identical hyperparameters.
4. Replace the per-step reward with an exponential utility `U_β(r) = (1 − e^(−βr)) / β` (risk-averse, risk-neutral, and risk-seeking settings) during learning, while evaluating every agent on the **true** environment reward.
5. Compare the algorithms statistically across eight experimental conditions, with periodic and final evaluation, and analyze safety, speed, tail risk, and learned-policy structure.

## Methodology

| Component | Description |
|---|---|
| **Environment** | `CliffWalking-v1`, 48 states, 4 actions, start state 36, goal state 47, cliff states 37–46, maximum 1,000 steps per episode (episodes can be truncated) |
| **Slippery wrapper** | `ActionWrapper` over the deterministic environment: the chosen action is executed with probability *p* = 0.8, and each perpendicular action with probability 0.1. A sampling check over 1,000 steps gave 80.10% executed-as-chosen. *p* = 1 reproduces the deterministic environment |
| **Agents** | Tabular SARSA and Q-Learning (NumPy), Q-table initialized to zero, ε-greedy with constant ε = 0.1, γ = 0.99, random tie-breaking among greedy actions, learning rate α_t = 0.1 / (1 + (t − 1)/25,000). Truncated episodes are bootstrapped rather than treated as terminal |
| **Utility function** | `U_β(r) = (1 − e^(−βr)) / β` with β ∈ {+0.02 (risk-averse), 0 (risk-neutral), −0.05 (risk-seeking)}, applied to each step reward inside the update. Under β = +0.02 a fall costs −319.5 utility vs. −1.01 per step, under β = 0 it is −100 vs. −1, and under β = −0.05 it is −19.9 vs. −0.975 |
| **Experimental conditions** | 8 total: {SARSA, Q-Learning} × {deterministic (β = 0); slippery with β = 0, +0.02, −0.05} |
| **Protocol** | 30 independent runs per condition, 100,000 training steps each. Seeds are derived with `numpy.random.SeedSequence` and split into separate streams for the training environment, the agent, the evaluation environment, and the evaluation agent, so the same seeds are reused across conditions |
| **Evaluation** | Every 10,000 steps (20 episodes) and at the end (100 episodes), with both a greedy policy (ε = 0) and an ε-greedy policy (ε = 0.1). Evaluation uses a copied environment and a separate RNG and never updates the Q-table, so it cannot affect training |
| **Metrics** | Average reward, falls, episode length, success rate, fall-free success rate, and fall rate per 1,000 steps (evaluation); cumulative reward, successes, falls, and truncations (training); state-visit heatmaps; greedy policy maps (most frequent greedy action across runs); reward distributions over all final-evaluation episodes (mean, median, standard deviation, 5th percentile); and a length-vs-falls trade-off scatter plot |
| **Uncertainty** | 95% confidence intervals across the 30 runs: Student's *t* for means, and a 5,000-resample bootstrap over runs for the 5th-percentile reward |

## Repository Structure

| Path | Description |
|---|---|
| [`main.ipynb`](./main.ipynb) | Full implementation: environment analysis, slippery wrapper, SARSA and Q-Learning, utility function, experiments, all plots and tables, and written answers to the assignment's analytical questions |
| [`Assignment.pdf`](./Assignment.pdf) | Original assignment specification (Persian) |

## Key Results

All reward values are on the true environment reward (not utility). Evaluation numbers are means over 30 runs of 100 final evaluation episodes each; the notebook reports 95% confidence intervals for every entry.

### Final evaluation (100,000 training steps)

| Algorithm | Environment | Greedy: mean reward · 5th pct · falls/episode | ε-greedy: mean reward · 5th pct · falls/episode | ε-greedy fall-free success |
|---|---|---|---|---|
| SARSA | Deterministic | −15.00 · −15 · 0.00 | −20.94 · −24 · 0.04 | 0.96 |
| SARSA | Slippery, β = 0 | −36.26 · −124 · 0.12 | −46.40 · −136 · 0.20 | 0.84 |
| SARSA | Slippery, β = +0.02 | −37.08 · −124 · 0.12 | −46.12 · −134 · 0.18 | 0.85 |
| SARSA | Slippery, β = −0.05 | −34.15 · −121 · 0.13 | −44.73 · −133 · 0.21 | 0.83 |
| Q-Learning | Deterministic | −13.00 · −13 · 0.00 | −50.61 · −224 · 0.34 | 0.75 |
| Q-Learning | Slippery, β = 0 | −29.83 · −50 · 0.00 | −61.08 · −182 · 0.29 | 0.77 |
| Q-Learning | Slippery, β = +0.02 | −29.82 · −50 · 0.00 | −60.33 · −173 · 0.29 | 0.77 |
| Q-Learning | Slippery, β = −0.05 | −34.03 · −121 · 0.13 | −45.75 · −136 · 0.22 | 0.82 |

### Training behavior (100,000 steps, mean over 30 runs)

| Algorithm | Environment | Cumulative reward | Goal-reaching episodes | Falls |
|---|---|---|---|---|
| SARSA | Deterministic | −126,935 | 5,170 | 272 |
| Q-Learning | Deterministic | −274,435 | 5,279 | 1,762 |
| SARSA | Slippery, β = 0 | −173,230 | 3,216 | 740 |
| SARSA | Slippery, β = +0.02 | −162,495 | 2,921 | 631 |
| SARSA | Slippery, β = −0.05 | −195,802 | 3,401 | 968 |
| Q-Learning | Slippery, β = 0 | −183,738 | 2,653 | 846 |
| Q-Learning | Slippery, β = +0.02 | −182,361 | 2,631 | 832 |
| Q-Learning | Slippery, β = −0.05 | −194,845 | 3,419 | 958 |

### Deterministic environment: Q-Learning is shorter, SARSA is safer

- **Greedy policies:** Q-Learning converges to the 13-step shortest path along the cliff edge, while SARSA converges to a safer 15-step route through the top row. Q-Learning's greedy performance stabilizes after about 20,000 steps and SARSA's after about 40,000.
- **With exploration still on:** SARSA's fall-free success rate is 0.96 versus 0.75 for Q-Learning, and its fall rate is 2.2 versus 19.3 falls per 1,000 steps. Q-Learning's *typical* ε-greedy episode is actually slightly better (median −15 vs. −17), but its tail is far worse (5th-percentile reward −224 vs. −24), which is why the mean reward is −50.61 vs. −20.94.
- **During training:** both agents reach the goal a similar number of times, but Q-Learning accumulates 1,762 falls versus 272 for SARSA, which accounts for its much lower cumulative reward. Falls, not path length, dominate the gap.

### Slippery environment (*p* = 0.8): stochasticity helps Q-Learning's safety, and the ranking depends on evaluation mode

- **Stochasticity affects the two algorithms differently.** Moving from the deterministic to the slippery environment makes SARSA's training worse (cumulative reward −126,935 → −173,230; falls 272 → 740), but makes Q-Learning's *better* (−274,435 → −183,738; falls 1,762 → 846), so the gap between them largely closes. The greedy policy maps show why: in the slippery environment Q-Learning abandons the cliff-edge route, takes "left" at the start (using the wall so that slips cannot reach the cliff), and keeps the row above the cliff pointing upward.
- **Greedy evaluation favors Q-Learning on risk:** with β = 0 it essentially never falls (0.00 falls per episode over 3,000 final evaluation episodes; mean reward −29.83, 5th percentile −50), while SARSA still falls 0.12 times per episode (mean −36.26, 5th percentile −124). The typical episode is the opposite: SARSA's median is −23 versus −27 for Q-Learning, so SARSA is faster in the common case but much worse in the tail.
- **ε-greedy evaluation favors SARSA:** mean reward −46.40 vs. −61.08, 5th percentile −136 vs. −182, fall-free success 0.84 vs. 0.77. Judging the algorithms from a single evaluation mode, or from training curves alone, would give a misleading answer about which agent to deploy.

### Utility function: a clear effect on SARSA, almost none on Q-Learning, and convergence under risk-seeking

- **SARSA:** the risk-averse setting (β = +0.02) gives the fewest training falls (631 vs. 740 for β = 0) and the best cumulative reward (−162,495), at the cost of fewer goal-reaching episodes (2,921 vs. 3,216). However, it does not produce a measurably safer final greedy policy (0.12 falls per episode, mean reward −37.08 vs. −36.26).
- **Q-Learning:** β = 0 and β = +0.02 are practically indistinguishable in training (846 vs. 832 falls), final metrics (−29.83 vs. −29.82), and policy maps. Its greedy route already avoids the cliff, so the risk-averse utility leaves nothing to change, and risk aversion does not make Q-Learning behave like SARSA in this environment.
- **Risk-seeking (β = −0.05):** both algorithms learn shorter routes (about 21 steps, versus about 24 for SARSA and about 30 for Q-Learning at β = 0), suffer the most training falls (about 960), and converge to the same greedy policy. Q-Learning therefore gives up its zero-fall route (0.00 → 0.13 falls per episode, 5th-percentile reward −50 → −121).
- **No single best agent.** The best choice depends on the objective: SARSA with β = +0.02 for cumulative training reward; Q-Learning with β = 0 or +0.02 for post-training average reward, zero greedy falls, and the best tail outcomes; SARSA or Q-Learning with β = −0.05 for the fastest route (about 21 steps). A risk-averse utility alone cannot guarantee safety when falls are irreversible, since stochastic transitions can still cause falls even for a greedy agent.

### Removing exploration and conceptual conclusions

- **Eliminating exploration** improves both algorithms but is far more important for Q-Learning (deterministic mean reward −50.61 → −13, versus −20.94 → −15 for SARSA; slippery β = 0: −61.08 → −29.83 versus −46.40 → −36.26), because its target policy (greedy) differs from the behavior policy that it is evaluated under. It does not remove all randomness, since slippery transitions still cause falls for greedy SARSA agents. Training-time comparisons are therefore not enough to select an agent that will be deployed without exploration.
- **The utility is applied per step, not to the return.** The agents optimize `E[Σ γᵗ U_β(R_{t+1})]` rather than `E[U_β(Σ γᵗ R_{t+1})]`, so a concave per-step utility does not guarantee risk aversion toward the total episode reward. The utility function acts mainly by changing the relative weight of step costs and fall costs, and risk aversion cannot be diagnosed from the movement path alone.
- **Stable performance is not proof of convergence.** Average reward stabilizes within the first few evaluation checkpoints, but that does not show the Q-table has converged; the notebook proposes tracking Q-table change and the fraction of states whose greedy action changes between checkpoints.

*(Full training curves, periodic-evaluation curves, state-visit heatmaps, greedy policy maps, reward-distribution plots, the length-vs-falls trade-off scatter plot, the complete 16-row evaluation table with confidence intervals, and the written analysis of every assignment question are in the notebook.)*

## Reproducing the Results

1. Install dependencies: `pip install gymnasium numpy scipy pandas matplotlib tqdm`. The reported results used numpy 2.1.2, scipy 1.15.2, matplotlib 3.10.0, gymnasium 1.4.0, pandas 2.2.3, and tqdm 4.67.1 (the notebook prints these versions).
2. Open [`main.ipynb`](./main.ipynb), restart the kernel, and run all cells from the top. No external data is needed. The environment is created through Gymnasium and the slippery variant through the wrapper defined in the notebook.
3. All randomness is controlled by `BASE_SEED` (default 0) via `SeedSequence`, so results are reproducible. Training all eight conditions (30 runs × 100,000 steps each) took about 41 minutes in the original run.

## Notes on Scope

- SARSA and Q-Learning are implemented directly in NumPy; Gymnasium is used only to provide the environment, and the slippery environment is a thin wrapper around it rather than a reimplementation.
- Reward-distribution statistics (mean, median, standard deviation, 5th percentile) are computed over all final-evaluation episodes pooled across the 30 runs (3,000 episodes per condition and evaluation policy). Mean-based and median-based rankings can differ because of the heavy −100 fall penalty, and the notebook reports both.
- Differences are assessed with 95% confidence intervals; no formal hypothesis tests were run, so statements about "significant" differences refer to non-overlapping intervals and effect sizes visible in the plots and tables rather than p-values.
- Results are for the fixed hyperparameters and training budget prescribed by the assignment (ε = 0.1, 100,000 steps), so conclusions about, for example, Q-Learning's insensitivity to β apply to this setting and may change with other budgets or utility parameters.
- The assignment PDF is written in Persian.
