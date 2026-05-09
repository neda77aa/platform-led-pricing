"""
Model of algorithms and competition
"""

import numpy as np
from itertools import product
from scipy.optimize import fsolve

class LinearDuopolyModel(object):
    """ 
    Simple 2-firm linear-demand duopoly for Q-learning.

    This implements the demand system from the duopoly PDF:

        q_i = m - w * p_i + theta * (p_j - p_i)
            = m - (w + theta) * p_i + theta * p_j

    Firms choose discrete prices on a grid between a competitive (Nash) price
    and a collusive price. Rewards depend on the chosen objective mode:

    1. "self_self"        : each firm maximizes its own profit π_i
    2. "self_platform"    : firm 1 maximizes own profit, firm 2 maximizes platform profit Π_PL
    3. "platform_platform": both firms maximize platform profit Π_PL

    The class is kept intentionally simple but exposes the same interface that
    `input.qlearning` expects: attributes like `n`, `k`, `sdim`, `A`, `PI`,
    `Q`, `num_sessions`, etc., and methods `init_Q` and precomputed `PI`.
    """

    def __init__(self, **kwargs):
        # --- Core game parameters ---
        self.n = 2  # Fixed to two firms by construction

        # Linear demand parameters (from the paper notation)
        self.m = kwargs.get("m", 5.0)        # market size
        self.w = kwargs.get("w", 1.0)        # substitution with outside option
        self.theta = kwargs.get("theta", 1.0) # substitution between sellers
        self.c = kwargs.get("c", 1.0)        # marginal cost
        # Accept either 'lambda' (from dict unpacking) or 'lambda_' (valid identifier)
        self.lambda_ = kwargs.get("lambda_", kwargs.get("lambda", 0.1))  # platform revenue share λ

        # Optional price-setting costs G1, G2 (default 0)
        self.G1 = kwargs.get("G1", 0.0)
        self.G2 = kwargs.get("G2", 0.0)

        # Learning parameters
        self.alpha = kwargs.get("alpha", 0.1)
        self.beta = kwargs.get("beta", 0.1 / 2500)
        self.delta = kwargs.get("delta", 0.95)

        # Discrete price grid size and state memory
        self.k = kwargs.get("k", 15)           # number of discrete prices
        self.memory = kwargs.get("memory", 1)  # how many past periods in the state

        # How much to extend the price grid beyond [p_competitive, p_collusive]
        # as a fraction of the interval length (similar to legacy init_actions).
        # For example, extend=0.1 makes the grid 10% wider on each side.
        self.extend = kwargs.get("extend", 0.1)

        # Q-learning run control
        self.num_sessions = kwargs.get("num_sessions", 100)
        self.tstable = kwargs.get("tstable", 1e5)
        self.tmax = kwargs.get("tmax", 1e7)
        self.aprint = kwargs.get("aprint", True)

        # Objective mode: how rewards are assigned to firms
        #   "self_self"        -> both maximize own profit π_i
        #   "self_platform"    -> firm 1: own profit, firm 2: total revenue (p1*q1 + p2*q2)
        #   "platform_platform"-> both maximize total revenue
        self.objective_mode = kwargs.get("objective_mode", "self_self")

        # This environment has no reference-price effects; we keep demand_type
        # only to route Q-learning into the simple branch.
        self.demand_type = "noreference"

        # Dummy attributes used only by generic consumer_surplus code; they do
        # NOT affect the linear demand or rewards, but avoid attribute errors
        # in utilities written for the logit model.
        self.a = kwargs.get("a", 0.0)
        self.a0 = kwargs.get("a0", 0.0)
        self.mu = kwargs.get("mu", 1.0)

        # --- Derived state/action spaces ---
        # Action space: each firm chooses one of k prices
        self.adim = tuple([self.k] * self.n)  # (k, k) for 2 firms
        # State: last `memory` prices of all firms (no reference component here)
        self.sdim = tuple([self.k] * (self.n * self.memory))
        self.s0 = np.zeros(len(self.sdim), dtype=int)

        # Compute competitive (Nash), collusive, and platform-led prices (continuous)
        self.p_competitive, self.p_collusive, self.p_platform = self._compute_competitive_and_collusive_prices()
        self.A = self._init_price_grid()

        # Compute benchmark Nash/Coop profits based on own-profit objectives
        self.NashProfits, self.CoopProfits = self._compute_profits_nash_coop()

        # Precompute immediate rewards for all joint actions
        self.PI = self.init_PI()

        # Initialize Q-table (simple zero prior)
        self.Q = self.init_Q()

        # Derived counts
        self.num_states = self.k ** (self.n * self.memory)
        self.num_actions = self.k ** self.n
        self.num_periods = self.num_states + 1

        # --- Game logs expected by qlearning.run_sessions / detect_cycle (no reference tracking) ---
        self.converged = np.zeros(self.num_sessions, dtype=bool)
        self.time_to_convergence = np.zeros(self.num_sessions, dtype=float)
        self.index_strategies = np.zeros((self.n,) + self.sdim + (self.num_sessions,), dtype=int)
        self.index_last_state = np.zeros((self.n, self.memory, self.num_sessions), dtype=int)
        self.cycle_length = np.zeros(self.num_sessions, dtype=int)
        self.cycle_states = np.zeros((self.num_periods, self.num_sessions), dtype=int)
        self.cycle_prices = np.zeros((self.n, self.num_periods, self.num_sessions), dtype=float)
        self.cycle_consumer_surplus = np.zeros((self.num_periods, self.num_sessions), dtype=float)
        self.cycle_profits = np.zeros((self.n, self.num_periods, self.num_sessions), dtype=float)
        # New: platform profit along the detected cycle (one value per period)
        self.cycle_platform_profit = np.zeros((self.num_periods, self.num_sessions), dtype=float)

        self.index_actions = np.zeros((self.num_actions, self.n), dtype=int)
        self.profit_gains = np.zeros((self.num_actions, self.n), dtype=float)

        self.last_observed_prices = np.zeros((self.n, self.memory), dtype=int)

    # ------------------------------------------------------------------
    #   Economic primitives
    # ------------------------------------------------------------------
    def linear_demand(self, p):
        """Compute *normalized* 2-firm demands q given price vector p.

        We align the duopoly demand with the N-firm normalized
        specification used in LinearOligopolyModel, specialized to
        N = 2:

            q_i = m/2 - (w/2) * p_i + (θ/2) * (p_j - p_i).

        This ensures that when both firms charge the same price p, the
        total demand on the platform is m - w p (independent of N), and
        that LinearDuopolyModel's linear_demand matches
        LinearOligopolyModel(n=2). Demands are clipped to [0, m] for
        numerical stability.
        """

        p = np.asarray(p, dtype=float)
        if p.shape[0] != 2:
            raise ValueError("linear_demand expects a 2-element price vector.")

        p1, p2 = p[0], p[1]
        m2 = self.m / 2.0
        w2 = self.w / 2.0
        th2 = self.theta / 2.0

        q1 = m2 - w2 * p1 + th2 * (p2 - p1)
        q2 = m2 - w2 * p2 + th2 * (p1 - p2)

        q = np.array([q1, q2], dtype=float)
        q = np.clip(q, 0.0, self.m)
        return q

    def _compute_competitive_and_collusive_prices(self):
        """ 
        Compute continuous benchmark prices for the duopoly model.

        We use three reference prices from the paper:

        1. Competitive (FF) price (both firms set their own prices), eq. (4):

               p*_i|FF = ((1-λ) m + c (w + θ)) / ((1-λ) (2w + θ))

        2. Platform-led symmetric price when both firms adopt PL pricing, eq. (7):

               p*_i|PP = m / (2w)

        3. "Collusive" price p*_i|F+F, taken here as:

               p*_i|F+F = ((1-λ) m + c w) / ((1-λ) (2w))

        Symmetry implies the same scalar price for both firms in each case.
        We return all three prices (p_competitive, p_collusive, p_platform)
        so that callers can unpack them explicitly.
        """
        if abs(1.0 - self.lambda_) < 1e-8:
            raise ValueError("lambda close to 1 makes competitive price ill-defined in this formula.")

        # Competitive FF price
        p_comp = ((1.0 - self.lambda_) * self.m + self.c * (self.w + self.theta)) / (
            (1.0 - self.lambda_) * (2.0 * self.w + self.theta)
        )

        # Platform-led symmetric price when both firms adopt PL pricing (PP)
        p_pl = self.m / (2.0 * self.w)

        # Collusive / F+F price
        p_coll = ((1.0 - self.lambda_) * self.m + self.c * self.w) / (
            (1.0 - self.lambda_) * (2.0 * self.w)
        )

        # Normalize to floats
        p_comp = float(p_comp)
        p_pl   = float(p_pl)
        p_coll = float(p_coll)

        # Store all three benchmarks on the instance
        self.p_competitive = p_comp
        self.p_platform    = p_pl
        self.p_collusive   = p_coll

        return p_comp, p_coll, p_pl

    def _init_price_grid(self):
        """Create the discrete price grid A around competitive and collusive prices.

        We start from the interval [p_min, p_max] where

            p_min = min(p_competitive, p_collusive, p_platform),
            p_max = max(p_competitive, p_collusive, p_platform),

        and then extend it symmetrically by `self.extend` times the length
        (p_max - p_min), clamped at zero to avoid negative prices. This
        mirrors the logic in the legacy `init_actions` implementation.
        """

        # Use all three benchmark prices for the base interval
        candidates = [self.p_competitive, self.p_collusive, self.p_platform]

        p_min_raw = min(candidates)
        p_max_raw = max(candidates)

        interval = p_max_raw - p_min_raw
        # In degenerate cases (p_competitive == p_collusive), keep a tiny interval
        if interval <= 0:
            interval = max(abs(p_min_raw), 1.0)  # fallback scale

        lower_bound = p_min_raw - self.extend * interval
        upper_bound = p_max_raw + self.extend * interval

        # Ensure non-negative prices
        lower_bound = max(0.0, lower_bound)
        upper_bound = max(lower_bound + 1e-8, upper_bound)  # avoid zero-length grid
        return np.linspace(lower_bound, upper_bound, self.k)

    def _base_profits(self, p):
        """Own-profit vector π_i for given prices p (ignores objective_mode)."""
        q = self.linear_demand(p)
        # Profit formula from the paper (eq. 2), without fixed cost G (added below):
        #   π_i = (1-λ) * p_i * q_i - c * q_i - G_i
        pi = (1.0 - self.lambda_) * p * q - self.c * q
        pi[0] -= self.G1
        pi[1] -= self.G2
        return pi, q

    def compute_platform_reward(self, p):
        """Platform revenue lambda * sum p_i * q_i.

        LinearDuopolyModel is the symmetric two-firm baseline, so the
        clipped and unclipped demands coincide on the platform's
        optimum and there is no participation pathology to guard
        against. We expose this method only so that joint-agent code
        (which calls `game.compute_platform_reward` to share an
        implementation across model classes) works uniformly here.
        """
        p = np.asarray(p, dtype=float)
        q = self.linear_demand(p)
        return float(self.lambda_ * float(np.dot(p, q)))

    def _reward_vector(self, p):
        """Return reward vector (length 2) according to the chosen objective_mode.

        Modes implement the three cases you described:

        1. "self_self"        : each firm maximizes its own profit π_i.
        2. "self_platform"    : firm 1 maximizes own profit, firm 2 maximizes **platform profit** Π_PL.
        3. "platform_platform": both firms maximize **platform profit** Π_PL.

        Platform profit Π_PL follows equation (6) in the paper:

            Π_PL = λ * (p1*q1 + p2*q2)
                  = λ * [p1 (m - w p1) + p2 (m - w p2) - θ (p1 - p2)^2].

        We compute it as λ * (p1*q1 + p2*q2) using the linear demand.
        """
        pi, q = self._base_profits(p)
        # Platform profit Π_PL = λ * (p1*q1 + p2*q2). The duopoly model is
        # symmetric, so the clipped and unclipped expressions coincide.
        platform_profit = self.compute_platform_reward(p)

        mode = self.objective_mode
        if mode == "self_self":
            # Case 1: each firm maximizes its own profit
            r1, r2 = pi[0], pi[1]
        elif mode == "self_platform":
            # Case 2: firm 1 -> own profit, firm 2 -> platform profit Π_PL
            r1, r2 = pi[0], platform_profit
        elif mode == "platform_platform":
            # Case 3: both firms maximize platform profit Π_PL
            r1 = r2 = platform_profit
        else:
            raise ValueError(
                f"Unknown objective_mode '{mode}'. Expected 'self_self', 'self_platform', or 'platform_platform'."
            )

        return np.array([r1, r2], dtype=float)

    def _compute_profits_nash_coop(self):
        """Compute Nash and cooperative profits (based on own-profit objective)."""
        # Nash: both charge p_competitive
        p_nash = np.array([self.p_competitive] * self.n)
        pi_nash, _ = self._base_profits(p_nash)

        # Cooperative: both charge p_collusive
        p_coop = np.array([self.p_collusive] * self.n)
        pi_coop, _ = self._base_profits(p_coop)

        return pi_nash, pi_coop

    # ------------------------------------------------------------------
    #   Objects required by qlearning.py
    # ------------------------------------------------------------------
    def init_PI(self):
        """Precompute tensor PI(actions x agents).

        In this linear-duopoly class, PI[a] stores the **per-agent payoff**
        used as the immediate reward in Q-learning for a given action profile
        `a` (price indices). Its last axis is agent index i = 0,1.

        For 2 firms with k discrete prices each, PI has shape (k, k, n).
        """
        PI = np.zeros(self.adim + (self.n,))
        for a in product(*[range(i) for i in self.adim]):
            # a is a tuple of indices (a1, a2)
            p = np.asarray(self.A[np.asarray(a)], dtype=float)
            PI[a] = self._reward_vector(p)
        return PI

    def init_Q(self):
        """Initialize Q-table using the same logic as the original model.

        For each agent n and own action a_n, we set the initial Q-value equal
        to the expected discounted payoff if that agent always plays a_n while
        the other agent(s) randomize uniformly over their actions.

        Formally (for our 2-firm case):

            Q_n(s, a_n) ≈ E_{a_j ~ U}[ R_n(a_n, a_j) ] / (1 - δ),

        and this value is broadcast to all states s (so the prior is
        state-independent but action-dependent).

        Q has shape (n, sdim..., k), exactly as expected by qlearning.py.
        """
        Q = np.zeros((self.n,) + self.sdim + (self.k,))

        for n in range(self.n):
            other_agents = [i for i in range(self.n) if i != n]

            # Sum rewards for agent n over all actions of the other agents
            # PI[..., n] has shape (k, k); summing over other_agents leaves
            # a vector of length k for own actions a_n.
            pi_summed = np.sum(
                self.PI.take(indices=n, axis=-1),
                axis=tuple(other_agents)
            )
            num_actions_other_agents = np.prod([self.k for _ in other_agents])

            # Expected one-period payoff for each a_n, then divide by (1-δ)
            q_n_actions = pi_summed / ((1 - self.delta) * num_actions_other_agents)

            # Broadcast over all states: shape (sdim..., k)
            Q[n] = q_n_actions

        return Q


class LinearOligopolyModel(object):
    """Linear N-firm model with normalized demand for Q-learning.

    This generalises the 2-firm LinearDuopolyModel to an arbitrary
    number of firms n, using the normalized demand specification you
    provided:

        q_i = m / N - (w / N) * p_i + (θ / N) * Σ_{j≠i} (p_j - p_i),

    so that when all firms set the same price p, total demand on the
    platform satisfies q_total = m - w p, independent of N.

    The class is designed to expose the same interface that
    `input.qlearning` expects: attributes like `n`, `k`, `sdim`, `A`,
    `PI`, `Q`, `num_sessions`, etc., and methods `init_Q` and
    precomputed `PI`.
    """

    def __init__(self, **kwargs):
        # --- Core game parameters ---
        self.n = int(kwargs.get("n", 2))  # number of firms (N)

        # Toggle asymmetric seller case (e.g., duopoly with mH, mL).
        # When False, the model behaves exactly like the symmetric baseline.
        self.asymmetry_case = bool(kwargs.get("asymmetry_case", False))

        # Linear demand parameters (from the paper notation)
        #
        # Symmetric baseline: m is a scalar.
        # Asymmetric extension: when asymmetry_case=True, allow m to be a
        # length-n vector [m_1, ..., m_n]. Internally we always store a
        # per-firm vector self.m_vec (length n). For backward compatibility
        # with existing code and saved-result schemas, we also keep self.m as
        # a scalar summary (the cross-firm average).
        m_arg = kwargs.get("m", 5.0)
        m_arr = np.asarray(m_arg, dtype=float)
        if m_arr.size == 1:
            self.m_vec = np.full(self.n, float(m_arr), dtype=float)
        else:
            if m_arr.size != self.n:
                raise ValueError(
                    f"For asymmetry_case=True, m must have length n={self.n}, got {m_arr.size}."
                )
            self.m_vec = m_arr.astype(float)

        # Scalar average (used by existing sweep logic; also used as the
        # symmetric benchmark when asymmetry_case=False).
        self.m = float(np.mean(self.m_vec))
        self.w = kwargs.get("w", 1.0)        # substitution with outside option
        self.theta = kwargs.get("theta", 1.0) # substitution between sellers
        self.c = kwargs.get("c", 1.0)        # marginal cost
        # Accept either 'lambda' (from dict unpacking) or 'lambda_' (valid identifier)
        self.lambda_ = kwargs.get("lambda_", kwargs.get("lambda", 0.1))  # platform revenue share λ

        # Optional price-setting costs G_i.
        #
        # Cleaner interface: always use a vector G of length n.
        # Accept either
        #   - G: scalar  -> same fixed cost for all firms
        #   - G: array   -> per-firm fixed costs of length n
        # If not provided, default is zero fixed cost for all firms.
        G_arg = kwargs.get("G", 0.0)
        G_arr = np.asarray(G_arg, dtype=float)
        if G_arr.size == 1:
            self.G = np.full(self.n, float(G_arr), dtype=float)
        else:
            if G_arr.size != self.n:
                raise ValueError(
                    f"Fixed-cost vector G must have length n={self.n}, got {G_arr.size}."
                )
            self.G = G_arr.astype(float)

        # Learning parameters
        self.alpha = kwargs.get("alpha", 0.1)
        self.beta = kwargs.get("beta", 0.1 / 2500)
        self.delta = kwargs.get("delta", 0.95)

        # Discrete price grid size and state memory
        self.k = kwargs.get("k", 15)           # number of discrete prices
        self.memory = kwargs.get("memory", 1)  # how many past periods in the state

        # How much to extend the price grid beyond [p_competitive, p_collusive]
        self.extend = kwargs.get("extend", 0.1)

        # Q-learning run control
        self.num_sessions = kwargs.get("num_sessions", 100)
        self.tstable = kwargs.get("tstable", 1e5)
        self.tmax = kwargs.get("tmax", 1e7)
        self.aprint = kwargs.get("aprint", True)

        # Objective mode: how rewards are assigned to firms
        #   "self_self"        -> all maximize own profit π_i
        #   "platform_platform"-> all maximize platform profit Π_PL
        #   "self_platform"    -> currently only well-defined for n=2
        self.objective_mode = kwargs.get("objective_mode", "self_self")

        # No reference-price effects
        self.demand_type = "noreference"

        # Dummy attributes used only by generic consumer_surplus code
        self.a = kwargs.get("a", 0.0)
        self.a0 = kwargs.get("a0", 0.0)
        self.mu = kwargs.get("mu", 1.0)

        # --- Derived state/action spaces ---
        self.adim = tuple([self.k] * self.n)
        self.sdim = tuple([self.k] * (self.n * self.memory))
        self.s0 = np.zeros(len(self.sdim), dtype=int)

        # Compute benchmark prices using the same formulas as the duopoly
        # model; under the normalized specification, the symmetric
        # equilibrium prices remain the same for all N.
        self.p_competitive, self.p_collusive, self.p_platform = (
            self._compute_competitive_and_collusive_prices()
        )
        self.A = self._init_price_grid()

        # Compute benchmark Nash/Coop profits based on own-profit objectives
        self.NashProfits, self.CoopProfits = self._compute_profits_nash_coop()

        # Precompute immediate rewards for all joint actions
        self.PI = self.init_PI()

        # Initialize Q-table (simple zero prior)
        self.Q = self.init_Q()

        # Derived counts
        self.num_states = self.k ** (self.n * self.memory)
        self.num_actions = self.k ** self.n
        self.num_periods = self.num_states + 1

        # --- Game logs expected by qlearning.run_sessions / detect_cycle ---
        self.converged = np.zeros(self.num_sessions, dtype=bool)
        self.time_to_convergence = np.zeros(self.num_sessions, dtype=float)
        self.index_strategies = np.zeros((self.n,) + self.sdim + (self.num_sessions,), dtype=int)
        self.index_last_state = np.zeros((self.n, self.memory, self.num_sessions), dtype=int)
        self.cycle_length = np.zeros(self.num_sessions, dtype=int)
        self.cycle_states = np.zeros((self.num_periods, self.num_sessions), dtype=int)
        self.cycle_prices = np.zeros((self.n, self.num_periods, self.num_sessions), dtype=float)
        self.cycle_consumer_surplus = np.zeros((self.num_periods, self.num_sessions), dtype=float)
        self.cycle_profits = np.zeros((self.n, self.num_periods, self.num_sessions), dtype=float)
        self.cycle_platform_profit = np.zeros((self.num_periods, self.num_sessions), dtype=float)

        self.index_actions = np.zeros((self.num_actions, self.n), dtype=int)
        self.profit_gains = np.zeros((self.num_actions, self.n), dtype=float)

        self.last_observed_prices = np.zeros((self.n, self.memory), dtype=int)

    # ------------------------------------------------------------------
    #   Economic primitives
    # ------------------------------------------------------------------
    def _raw_linear_demand(self, p):
        """Unclipped N-firm linear demands (signed)."""
        p = np.asarray(p, dtype=float)
        if p.shape[0] != self.n:
            raise ValueError(f"_raw_linear_demand expects a {self.n}-element price vector.")

        N = float(self.n)
        if self.asymmetry_case:
            q = (self.m_vec / N) - (self.w / N) * p
        else:
            q = (self.m / N) - (self.w / N) * p

        sum_p = np.sum(p)
        q += (self.theta / N) * (sum_p - N * p)
        return q

    def linear_demand(self, p):
        """Compute normalized N-firm linear demands q given price vector p.

        Implements

            q_i = m/N - (w/N) p_i + (θ/N) * Σ_{j≠i} (p_j - p_i),

        with demands clipped to [0, m] for stability.
        """
        q = self._raw_linear_demand(p)

        # NOTE: with asymmetry_case=True, per-firm intercepts differ, so the
        # natural per-firm upper bound is m_i (not the cross-firm average).
        # We therefore clip by m_vec in that case.
        if self.asymmetry_case:
            q = np.minimum(np.maximum(q, 0.0), self.m_vec)
        else:
            q = np.clip(q, 0.0, self.m)
        return q

    def compute_platform_reward(self, p):
        """Platform revenue lambda * sum_i p_i * q_i.

        Symmetric case: uses the clipped demand (existing behaviour).
        Symmetric platform optima never push any firm to q_i = 0, so this
        is identical to the unclipped expression.

        Asymmetric case: uses the UNCLIPPED demand. With clipped demand
        and the linear cross-substitution term, Q-learning can find a
        corner solution that pushes the low-demand firm above its exit
        price (q_i -> 0), while still inflating the other firm's demand
        through the cross term -- a "free spillover" that isn't an
        equilibrium of the underlying continuous-demand game. Scoring on
        unclipped demand makes the negative pre-clip q_i contribute
        p_i * q_i < 0 to revenue, exactly cancelling the spillover and
        restoring the analytical interior optimum as the unique
        platform-revenue maximum.
        """
        p = np.asarray(p, dtype=float)
        if self.asymmetry_case:
            q = self._raw_linear_demand(p)
        else:
            q = self.linear_demand(p)
        return float(self.lambda_ * float(np.dot(p, q)))

    def _compute_competitive_and_collusive_prices(self):
        """Competitive/collusive prices for the N-firm normalized model.

        For the competitive (FF) price with N firms, we now use the
        general formula you provided:

            p*_FF(N) = ((1-λ) m + c [w + θ (N-1)])
                       / ((1-λ) [2 w + θ (N-1)]).

        For the platform-led symmetric price p*_PP and the collusive
        price p*_F+F, we keep the same expressions as in the 2-firm
        case (these are independent of N in this specification):

            p*_PP   = m / (2 w),
            p*_F+F  = ((1-λ) m + c w) / ((1-λ) (2 w)).
        """

        if abs(1.0 - self.lambda_) < 1e-8:
            raise ValueError("lambda close to 1 makes competitive price ill-defined in this formula.")

        N = float(self.n)
        one_minus_l = 1.0 - self.lambda_

        # --------------------------------------------------------------
        # Baseline (symmetric) benchmarks: SCALARS based on m_bar = self.m
        # --------------------------------------------------------------
        # NOTE: We ALWAYS return these scalars because many parts of the
        # pipeline (saving/visualization) expect scalar p_competitive,
        # p_collusive, p_platform.
        num_comp = one_minus_l * self.m + self.c * (self.w + self.theta * (N - 1.0))
        den_comp = one_minus_l * (2.0 * self.w + self.theta * (N - 1.0))
        p_comp = float(num_comp / den_comp)

        p_pl = float(self.m / (2.0 * self.w))

        p_coll = float(
            (one_minus_l * self.m + self.c * self.w) / (one_minus_l * (2.0 * self.w))
        )

        self.p_competitive = p_comp
        self.p_platform = p_pl
        self.p_collusive = p_coll

        # --------------------------------------------------------------
        # Asymmetric seller case: VECTORS based on m_i = self.m_vec
        # --------------------------------------------------------------
        # These are NOT returned; they are stored as attributes and used by:
        #   - _init_price_grid() (to widen bounds)
        #   - _compute_profits_nash_coop() (to define asymmetric benchmarks)
        if self.asymmetry_case:
            m_i = np.asarray(self.m_vec, dtype=float)

            num_comp_i = one_minus_l * m_i + self.c * (self.w + self.theta * (N - 1.0))
            den_comp_i = one_minus_l * (2.0 * self.w + self.theta * (N - 1.0))
            self.p_competitive_vec = (num_comp_i / den_comp_i).astype(float)

            self.p_platform_vec = (m_i / (2.0 * self.w)).astype(float)

            self.p_collusive_vec = (
                (one_minus_l * m_i + self.c * self.w) / (one_minus_l * (2.0 * self.w))
            ).astype(float)
        else:
            # Keep attributes defined for downstream convenience
            self.p_competitive_vec = None
            self.p_platform_vec = None
            self.p_collusive_vec = None

        return self.p_competitive, self.p_collusive, self.p_platform

    def _init_price_grid(self):
        # Symmetric baseline: use scalar benchmarks.
        if not self.asymmetry_case:
            candidates = [self.p_competitive, self.p_collusive, self.p_platform]
            p_min_raw = min(candidates)
            p_max_raw = max(candidates)
        else:
            # Asymmetric case: widen bounds to cover all firms' benchmark prices.
            all_candidates = np.concatenate(
                [
                    np.asarray(self.p_competitive_vec, dtype=float).ravel(),
                    np.asarray(self.p_collusive_vec, dtype=float).ravel(),
                    np.asarray(self.p_platform_vec, dtype=float).ravel(),
                ]
            )
            p_min_raw = float(np.min(all_candidates))
            p_max_raw = float(np.max(all_candidates))

        interval = p_max_raw - p_min_raw
        if interval <= 0:
            interval = max(abs(p_min_raw), 1.0)

        lower_bound = p_min_raw - self.extend * interval
        upper_bound = p_max_raw + self.extend * interval

        lower_bound = max(0.0, lower_bound)
        upper_bound = max(lower_bound + 1e-8, upper_bound)
        return np.linspace(lower_bound, upper_bound, self.k)

    def _base_profits(self, p):
        """Own-profit vector π_i for given prices p (ignores objective_mode)."""
        q = self.linear_demand(p)
        # Vectorised own-profit: π_i = (1-λ) p_i q_i - c q_i - G_i
        pi = (1.0 - self.lambda_) * p * q - self.c * q - self.G
        return pi, q

    def _reward_vector(self, p):
        """Return reward vector (length n) according to objective_mode."""

        pi, q = self._base_profits(p)
        # `compute_platform_reward` applies the asymmetric participation
        # penalty (uses unclipped q) when asymmetry_case=True; for the
        # symmetric model it returns lambda * sum(p * clipped_q) as before.
        platform_profit = self.compute_platform_reward(p)

        mode = self.objective_mode
        if mode == "self_self":
            rewards = pi
        elif mode == "platform_platform":
            rewards = np.full(self.n, platform_profit, dtype=float)
        elif mode == "self_platform":
            # Mixed case: all but the last firm maximize own profit,
            # the last firm maximizes platform profit Π_PL.
            rewards = pi.copy().astype(float)
            rewards[-1] = platform_profit
        else:
            raise ValueError(
                f"Unknown objective_mode '{mode}'. Expected 'self_self', 'self_platform', or 'platform_platform'."
            )

        return rewards.astype(float)

    def _compute_profits_nash_coop(self):
        """Compute Nash and cooperative profits (based on own-profit objective)."""
        if not self.asymmetry_case:
            p_nash = np.array([self.p_competitive] * self.n)
            pi_nash, _ = self._base_profits(p_nash)

            p_coop = np.array([self.p_collusive] * self.n)
            pi_coop, _ = self._base_profits(p_coop)
        else:
            # Asymmetric benchmarks: evaluate profits at the per-firm
            # benchmark price profiles.
            p_nash = np.asarray(self.p_competitive_vec, dtype=float)
            pi_nash, _ = self._base_profits(p_nash)

            p_coop = np.asarray(self.p_collusive_vec, dtype=float)
            pi_coop, _ = self._base_profits(p_coop)

        return pi_nash, pi_coop

    # ------------------------------------------------------------------
    #   Objects required by qlearning.py
    # ------------------------------------------------------------------
    def init_PI(self):
        """Precompute tensor PI(actions x agents) for N firms."""
        PI = np.zeros(self.adim + (self.n,))
        for a in product(*[range(i) for i in self.adim]):
            p = np.asarray(self.A[np.asarray(a)], dtype=float)
            PI[a] = self._reward_vector(p)
        return PI

    def init_Q(self):
        """Initialize Q-table for N firms using same logic as duopoly case."""
        Q = np.zeros((self.n,) + self.sdim + (self.k,))

        for n_idx in range(self.n):
            other_agents = [i for i in range(self.n) if i != n_idx]

            pi_summed = np.sum(
                self.PI.take(indices=n_idx, axis=-1),
                axis=tuple(other_agents) if other_agents else None,
            )

            num_actions_other_agents = np.prod([self.k for _ in other_agents]) if other_agents else 1.0
            q_n_actions = pi_summed / ((1 - self.delta) * num_actions_other_agents)
            Q[n_idx] = q_n_actions

        return Q

