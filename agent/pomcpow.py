"""POMCPOW (Sunberg & Kochenderfer, 2018) for the insider-aware trading POMDP.

The proposal's planner for the question "does planning ahead for uncertainty
beat QMDP?". QMDP assumes the hidden state becomes known after one step, so it
never values waiting to learn more. POMCPOW searches a tree of actions and
observations a few steps deep, keeping a weighted particle belief at each
observation node, and so can value waiting.

Design
------
Belief. The real belief is `agent.particle.ParticleFilter` over (outcome Y,
insider active I). At each decision every tree iteration starts from a root
state with (y, i) drawn from the filter's particles and the observed public
state: t, log-odds, our position and cash.

Generative model. `market.sim.step` on a `MarketState` built from the state
(onset = t when the insider is active, None otherwise). Our own trades go
through it, so the position limit and budget hold inside the tree.

Actions. The six discrete `Action`s, chosen by UCB1 (every action tried once
first); there is no action widening.

Observations. Continuous (price, news, large trades), so observation nodes
are added by progressive widening: an action node with N visits gets a new
child while it has at most k_o * N^alpha_o of them; otherwise an existing
child is picked in proportion to how often it has been reached.

Particle weights inside the tree. POMCPOW weights each new state s' placed in
an observation node by Z(o | s, a, s'). The public part of a state (t,
log-odds, position, cash) is fully determined by the observation, so a state
in a node is just its hidden pair (y, i'), with the public part relabelled to
the node's values. Its weight is

    Z = exp(observation_loglik(o, prev_log_odds, params)[y, i'])

from `agent.belief`: the same likelihood the filters use. The 2x2 table
depends only on the observation and its parent's log-odds, so it is computed
once per node and looked up per particle. Because the hidden pair has four
values, a node's particle collection is stored as four accumulated weights,
and resampling a state from the node draws one of the four pairs.

Leaf value. At the depth limit, or at a newly added observation node, QMDP
supplies the value instead of a random rollout. Two choices:

- leaf="belief" (default): QMDP's value of the node's belief,
  max_a sum_{y,i} b(y, i) Q_QMDP(t, x, position)[y, i, a]. Each node also
  carries an exact 2x2 belief (the parent's, predicted one step and
  multiplied by the same likelihood table), so this is cheap. The end-of-market
  settlement is valued the same way, as position * P(Y = 1).
- leaf="particle": the sampled state's fully observed value,
  max_a Q_QMDP(...)[y, i, a], and settlement position * y.

The belief version averages over the outcome instead of sampling it, which
removes most of the Monte Carlo noise: the outcome swings a settlement by up
to the whole position, while the actions' values differ by cents. On 66
tuning markets it did clearly better.

Choosing among near-ties. With a fair price most trades are worth about the
same as holding, so noise in the estimates decides between them and the agent
trades at random. Two optional guards: `hold_z` (trade only when the best
action beats HOLD by that many standard errors) and `prior_visits` (start
each action at QMDP's value, worth that many visits, as in POMCP's
domain-knowledge initialisation). Neither helped on the tuning markets, so
both default to off.

Widening. With k_o = 2, alpha_o = 0.25 (a common choice) an action node
visited 30 times has about 5 observation children, so the expectation over
the next price move rests on a handful of samples. k_o = 4, alpha_o = 0.5
keeps about 20 and did much better. With 500 iterations the tree rarely
gets past two levels, so `depth` above 2 or 3 changes little.

Rewards are cash flows: the trade's cash (the same for every state in a node,
since the public state is shared) plus the settlement position * y at the end.
No discounting, as in the finite-horizon QMDP.
"""
from __future__ import annotations

import math
import time

import numpy as np

from agent.belief import observation_loglik
from agent.particle import ParticleFilter
from agent.qmdp import QMDPSolver
from market import sim
from market.sim import Action, MarketParams, MarketState, Observation, logit

ACTIONS = tuple(Action)


class _ActionNode:
    __slots__ = ("n", "q", "children", "counts", "counts_offset", "k", "mean", "m2")

    def __init__(self):
        self.counts_offset = 0   # prior visits, which have no observation children
        self.k, self.mean, self.m2 = 0, 0.0, 0.0   # sample statistics of the returns
        self.n = 0
        self.q = 0.0
        self.children: list[_BeliefNode] = []
        self.counts: list[int] = []


class _BeliefNode:
    """A belief (observation) node: the shared public state plus particle weights."""

    __slots__ = ("t", "log_odds", "position", "cash", "done", "table", "weights", "n",
                 "actions", "belief", "trade_reward")

    def __init__(self, t: int, log_odds: float, position: int, cash: float, done: bool,
                 table: np.ndarray | None = None, belief: np.ndarray | None = None):
        self.belief = belief
        self.t = t
        self.log_odds = log_odds
        self.position = position
        self.cash = cash
        self.done = done
        self.table = None if table is None else table - table.max()
        self.weights = np.zeros((2, 2))
        self.n = 0
        self.actions = [_ActionNode() for _ in ACTIONS]
        # Cash from the trade that led here. With limit orders a fill is random, so
        # it belongs to the child (filled or not), not to the action.
        self.trade_reward = 0.0


class POMCPOWPlanner:
    """Plans one action from a set of root (y, i) samples and the public state."""

    def __init__(self, params: MarketParams, solver: QMDPSolver, iterations: int = 500,
                 depth: int = 3, exploration: float = 1.0, k_obs: float = 4.0,
                 alpha_obs: float = 0.5, leaf: str = "belief", prior_visits: int = 0,
                 select: str = "value", hold_z: float = 0.0, seed: int = 0):
        if leaf not in ("particle", "belief"):
            raise ValueError(f"leaf must be 'particle' or 'belief', not {leaf!r}")
        if select not in ("value", "visits"):
            raise ValueError(f"select must be 'value' or 'visits', not {select!r}")
        self.params = params
        self.leaf = leaf
        self.prior_visits = prior_visits
        self.select = select
        self.hold_z = hold_z
        self.solver = solver
        self.iterations = iterations
        self.depth = depth
        self.c = exploration
        self.k_obs = k_obs
        self.alpha_obs = alpha_obs
        self.rng = np.random.default_rng(seed)

    def plan(self, root_y: np.ndarray, root_i: np.ndarray, t: int, log_odds: float,
             position: int, cash: float,
             belief: np.ndarray | None = None) -> tuple[Action, _BeliefNode]:
        """`belief` is the root's 2x2 belief; by default, the histogram of the samples."""
        if belief is None:
            belief = np.zeros((2, 2))
            np.add.at(belief, (np.asarray(root_y), np.asarray(root_i)), 1.0)
            belief /= belief.sum()
        root = _BeliefNode(t, log_odds, position, cash, done=False, belief=belief)
        for y, i in zip(root_y, root_i):
            self._simulate(root, int(y), int(i), self.depth)
        key = (lambda an: an.n) if self.select == "visits" else (lambda an: an.q)
        visited = [(key(an), an.q, a) for a, an in zip(ACTIONS, root.actions) if an.n > 0]
        best = max(visited)[2]
        if self.hold_z > 0 and best != Action.HOLD and not self._beats_hold(root, best):
            best = Action.HOLD
        return best, root

    def _beats_hold(self, root: _BeliefNode, a: Action) -> bool:
        """Whether action a's estimated value exceeds HOLD's by more than
        hold_z standard errors. Many actions are worth almost the same (a fair
        price makes most trades zero-value), and picking among them by Monte
        Carlo noise makes the agent trade at random."""
        best, hold = root.actions[a], root.actions[Action.HOLD]
        if best.k < 2 or hold.k < 2:
            return True
        se2 = best.m2 / (best.k - 1) / best.k + hold.m2 / (hold.k - 1) / hold.k
        return best.q - hold.q > self.hold_z * math.sqrt(se2)

    # -- tree search ---------------------------------------------------------

    def _ucb(self, node: _BeliefNode) -> int:
        log_n = math.log(max(node.n, 1))
        best, best_value = 0, -math.inf
        for a, an in enumerate(node.actions):
            if an.n == 0:
                return a
            value = an.q + self.c * math.sqrt(log_n / an.n)
            if value > best_value:
                best, best_value = a, value
        return best

    def _leaf(self, node: _BeliefNode, y: int, i: int) -> float:
        if node.done:
            return 0.0
        q = self.solver.q_values(node.t, node.log_odds, node.position)
        if self.leaf == "belief":
            return float(np.einsum("yi,yia->a", node.belief, q).max())
        return float(q[y, i].max())

    def _init_from_qmdp(self, node: _BeliefNode) -> None:
        """Start each action at QMDP's value under the node's belief, worth
        `prior_visits` visits (POMCP's domain-knowledge initialisation)."""
        q = self.solver.q_values(node.t, node.log_odds, node.position)
        values = np.einsum("yi,yia->a", node.belief, q)
        for an, v in zip(node.actions, values):
            an.n, an.q = self.prior_visits, float(v)
            an.counts_offset = self.prior_visits
        node.n = self.prior_visits * len(node.actions)

    def _settlement(self, node: _BeliefNode, y: int) -> float:
        if not node.done:
            return 0.0
        if self.leaf == "belief":
            return node.position * float(node.belief[1].sum())
        return float(node.position * y)

    def _child_belief(self, node: _BeliefNode, table: np.ndarray) -> np.ndarray:
        """Exact Bayes update of the node's 2x2 belief."""
        b = node.belief.copy()
        on = b[:, 0] * self.params.onset_rate
        b[:, 0] -= on
        b[:, 1] += on
        b = b * np.exp(table - table.max())
        return b / b.sum()

    def _simulate(self, node: _BeliefNode, y: int, i: int, depth: int) -> float:
        if node.done:
            return 0.0
        if depth == 0:
            return self._leaf(node, y, i)
        if node.n == 0 and self.prior_visits:
            self._init_from_qmdp(node)

        a = self._ucb(node)
        an = node.actions[a]
        state = MarketState(t=node.t, log_odds=node.log_odds, position=node.position,
                            outcome=y, onset=node.t if i else None, cash=node.cash)
        next_state, obs, reward = sim.step(state, ACTIONS[a], self.rng, self.params)
        i_next = int(next_state.insider)
        settlement = next_state.position * y if obs.done else 0.0

        if len(an.children) <= self.k_obs * max(an.n - an.counts_offset, 1) ** self.alpha_obs:
            table = observation_loglik(obs, node.log_odds, self.params)
            child = _BeliefNode(next_state.t, next_state.log_odds, next_state.position,
                                next_state.cash, obs.done, table,
                                self._child_belief(node, table))
            child.trade_reward = reward - settlement
            an.children.append(child)
            an.counts.append(1)
            new = True
        else:
            counts = np.asarray(an.counts, dtype=float)
            k = int(self.rng.choice(len(counts), p=counts / counts.sum()))
            an.counts[k] += 1
            child = an.children[k]
            new = False

        child.weights[y, i_next] += math.exp(child.table[y, i_next])

        if new:
            total = child.trade_reward + self._settlement(child, y) + self._leaf(child, y, i_next)
        else:
            y2, i2 = self._sample_hidden(child, y, i_next)
            total = (child.trade_reward + self._settlement(child, y2)
                     + self._simulate(child, y2, i2, depth - 1))

        node.n += 1
        an.n += 1
        an.q += (total - an.q) / an.n
        an.k += 1
        delta = total - an.mean
        an.mean += delta / an.k
        an.m2 += delta * (total - an.mean)
        return total

    def _sample_hidden(self, node: _BeliefNode, y: int, i: int) -> tuple[int, int]:
        w = node.weights.ravel()
        total = w.sum()
        if total <= 0.0:          # only particles the observation rules out so far
            return y, i
        k = int(self.rng.choice(4, p=w / total))
        return k // 2, k % 2


class POMCPOWPolicy:
    """POMCPOW on top of the particle filter; same interface as QMDPPolicy."""

    full_information = False

    def __init__(self, params: MarketParams, solver: QMDPSolver, iterations: int = 500,
                 depth: int = 3, exploration: float = 1.0, k_obs: float = 4.0,
                 alpha_obs: float = 0.5, leaf: str = "belief", prior_visits: int = 0,
                 select: str = "value", hold_z: float = 0.0, particles: int = 2000,
                 seed: int = 0):
        self.params = params
        self.filter = ParticleFilter(params, particles, seed=seed)
        self.planner = POMCPOWPlanner(params, solver, iterations, depth, exploration,
                                      k_obs, alpha_obs, leaf, prior_visits, select,
                                      hold_z, seed=seed + 1)
        self.rng = np.random.default_rng(seed + 2)
        self.name = "POMCPOW"
        self.decision_seconds: list[float] = []

    def reset(self, obs: Observation) -> None:
        self.obs = obs
        self.position = 0
        self.beliefs = [self.filter.reset(obs)]

    def update(self, obs: Observation) -> None:
        self.obs = obs
        self.position += obs.executed
        self.beliefs.append(self.filter.update(obs))

    def act(self) -> Action:
        start = time.perf_counter()
        f = self.filter
        idx = self.rng.choice(f.n, size=self.planner.iterations, p=f.weights)
        action, _ = self.planner.plan(f.y[idx], f.i[idx], self.obs.t,
                                      float(logit(self.obs.price)), self.position,
                                      self.obs.cash, f.belief)
        self.decision_seconds.append(time.perf_counter() - start)
        return action
