"""Q-learning functions for the linear duopoly model.

This is a simplified version of the original Q-learning module:

* Only supports the **noreference** case (no reference-price dynamics).
* Assumes a small number of firms (here 2) with discrete price actions.
* Uses a generic `game` object that provides:
    - n, k, sdim, A, PI, Q, delta, alpha, beta
    - num_sessions, tstable, tmax, aprint
    - logging arrays like cycle_prices, cycle_profits, etc.

It is designed to work directly with `LinearDuopolyModel` defined in
`input.init`, but remains generic enough for other simple games with
discrete actions and tabular Q-learning.
"""

import sys
import numpy as np
import random


def generate_init_state(game):
    """Generate a random initial state (vector of price indices).

    We draw a random discrete price index for each dimension of the state
    space. For memory=1 and n=2, this is just two random prices.
    """
    u = np.random.uniform(low=0.0, high=1.0, size=len(game.sdim))
    init_state = (u * game.k).astype(int)
    return init_state



def pick_strategies(game, s, t):
    """Pick strategies by exploration vs exploitation"""
    a = np.zeros(game.n).astype(int)
    pr_explore = np.exp(- t * game.beta)
    e = (pr_explore > np.random.rand(game.n))
    for n in range(game.n):
        if e[n]:
            a[n] = np.random.randint(0, game.k)
        else:
            a[n] = np.argmax(game.Q[(n,) + tuple(s)])
    return a


def update_q(game, s, a, sprime, pi, stable):
    """Update Q matrix"""
    for n in range(game.n):
        subj_state = (n,) + tuple(s) + (a[n],)
        old_value = game.Q[subj_state]
        max_qprime = np.max(game.Q[(n,) + tuple(sprime)])
        new_value = pi[n] + game.delta * max_qprime
        old_argmax = np.argmax(game.Q[(n,) + tuple(s)])
        game.Q[subj_state] = (1 - game.alpha) * old_value + game.alpha * new_value
        # Check stability
        new_argmax = np.argmax(game.Q[(n,) + tuple(s)])
        same_argmax = (old_argmax == new_argmax)
        stable = (stable + same_argmax) * same_argmax
    return game.Q, stable

def check_convergence(game, t, stable):

    """Check if game converged"""
    if (t % game.tstable == 0) & (t > 0):
        if game.aprint:
            sys.stdout.write("\rt=%i" % t)
            sys.stdout.flush()
    if stable > game.tstable:
        if game.aprint:
            print('Converged!')
        return True
    if t == game.tmax:
        if game.aprint:
            print('ERROR! Not Converged!')
        return True
    return False
def simulate_game(game):
    """Run one Q-learning simulation until convergence or tmax (no reference).

    - State s is just the history of past price indices.
    - At each t, agents choose actions via ε-greedy on Q.
    - Immediate payoffs come from `game.PI[tuple(a)]`.
    - We update Q with standard Bellman recursion and track a simple
      stability measure to detect convergence.
    """

    # Random initial state of price indices
    s = generate_init_state(game)

    # Initialize history of last observed prices (shape: n x memory)
    game.last_observed_prices = np.reshape(
        s[: game.n * game.memory], (game.n, game.memory)
    ).copy()

    stable = 0
    converged = False

    for t in range(int(game.tmax)):
        # 1. Action selection (explore vs exploit)
        a = pick_strategies(game, s, t)

        # 2. Immediate rewards from precomputed PI tensor
        pi = game.PI[tuple(a)]

        # 3. Update last observed prices (shift older prices, insert new ones)
        if game.memory > 1:
            game.last_observed_prices[:, 1:] = game.last_observed_prices[:, :-1]
        game.last_observed_prices[:, 0] = a

        # 4. New state is the flattened price-history
        sprime = game.last_observed_prices.flatten()

        # 5. Q-learning update
        game.Q, stable = update_q(game, s, a, sprime, pi, stable)
        s = sprime

        # 6. Convergence check
        if check_convergence(game, t, stable):
            converged = True
            break

    return game, converged, t, None


def run_sessions(game):
    """
    Runs multiple learning sessions, calling simulate_game() for each session.

    Parameters:
    -----------
    game : object
        The game instance containing learning parameters and state space.

    Returns:
    --------
    game : object
        The updated game instance after running multiple sessions.
    """
    for iSession in range(game.num_sessions):
        if game.aprint:
            print(f"\nStarting Session {iSession + 1}/{game.num_sessions}")

        game.Q = game.init_Q()  # Reset Q-values
        game.last_observed_prices = np.zeros((game.n, game.memory), dtype=int)  # Reset prices

        # Run Q-learning for this session
        game, converged, t_convergence, _ = simulate_game(game)

        # Store convergence results
        game.converged[iSession] = converged
        game.time_to_convergence[iSession] = t_convergence

        # Store last observed prices
        game.index_last_state[:, :, iSession] = game.last_observed_prices

        # Store the learned strategies (optimal strategies at convergence)
        game.index_strategies[..., iSession] = game.Q.argmax(axis=-1)

        # If converged, analyze post-convergence cycles (noreference version)
        if converged:
            (
                cycle_length,
                visited_states,
                visited_profits,
                price_history,
                consumer_surplus_history,
            ) = detect_cycle(game, iSession)

            cycle_data = {
                "cycle_length": cycle_length,
                "visited_states": visited_states,
                "visited_profits": visited_profits,
                "price_history": price_history,
                "consumer_surplus_history": consumer_surplus_history,
            }

    print("\nAll sessions completed.")
    return game


def compute_consumer_surplus(game, prices, r):
    """Compute a simple consumer-surplus proxy given current prices.

    For the linear-duopoly project we mostly care about prices and profits.
    This helper is kept only because the existing results/visualization
    pipeline expects a `cycle_consumer_surplus` array. We therefore provide
    a monotone-in-demand proxy:

    * If the game has a `linear_demand` method (as in LinearDuopolyModel),
      we return the sum of quantities q_1 + q_2.
    * Otherwise we fall back to the original logit-style expression.

    The argument `r` is accepted for backward compatibility but ignored.
    """

    if hasattr(game, "linear_demand"):
        q = game.linear_demand(prices)
        return float(np.sum(q))

    # Fallback: original logit-based specification (never used in linear model)
    e = np.exp((game.a - prices) / game.mu)
    surplus = game.mu * np.log(np.sum(e) + np.exp(game.a0 / game.mu))
    return float(surplus)


def detect_cycle(game, session_idx):
    """Detect cycles in the price dynamics (noreference only).

    Starting from the last observed prices and the learned policy
    `game.index_strategies`, we iterate the induced Markov chain over states
    until we hit a previously visited state. The segment between the first
    and second visit to that state is treated as the cycle.

    This function updates the `game.cycle_*` arrays in place and returns
    the cycle length plus the trimmed histories.
    """

    # Initialize arrays to store visited states, firm profits, and platform profit
    visited_states = np.zeros(game.num_periods, dtype=int)
    visited_profits = np.zeros((game.n, game.num_periods))  # firm profits
    platform_profit_history = np.zeros(game.num_periods)    # scalar Π_PL per period
    price_history = np.zeros((game.n, game.num_periods), dtype=int)
    consumer_surplus_history = np.zeros(game.num_periods)

    # Start from last observed prices (n x memory)
    p = np.copy(game.last_observed_prices)
    state = p.flatten()

    # Initial optimal action from current state
    p_prime = game.index_strategies[(slice(None),) + tuple(state) + (session_idx,)]

    for i_period in range(game.num_periods):
        # Update price history
        if game.memory > 1:
            p[:, 1:] = p[:, :-1]
        p[:, 0] = p_prime

        price_history[:, i_period] = p_prime

        # Record state and profits (state index depends only on prices)
        visited_states[i_period] = compute_state_number(game, p)

        # Convert price indices to actual prices for logging true firm profits
        current_prices = np.asarray(game.A[np.asarray(p_prime)])
        firm_profits, q = game._base_profits(current_prices)
        visited_profits[:, i_period] = firm_profits

        # Platform profit Π_PL = λ * (p1*q1 + p2*q2)
        platform_profit_history[i_period] = float(game.lambda_ * np.dot(current_prices, q))

        # Consumer surplus (placeholder based on linear_demand if available)
        consumer_surplus_history[i_period] = compute_consumer_surplus(game, current_prices, None)

        # Check for cycles
        if i_period >= 1:
            for prev_period in range(i_period):
                if visited_states[prev_period] == visited_states[i_period]:
                    cycle_length = i_period - prev_period
                    cycle_start = i_period - cycle_length + 1

                    # Trim histories to the cycle
                    visited_states_cycle = visited_states[cycle_start : i_period + 1]
                    visited_profits_cycle = visited_profits[:, cycle_start : i_period + 1]
                    price_history_cycle = price_history[:, cycle_start : i_period + 1]
                    consumer_surplus_cycle = consumer_surplus_history[cycle_start : i_period + 1]
                    platform_profit_cycle = platform_profit_history[cycle_start : i_period + 1]

                    # Store in game
                    game.cycle_length[session_idx] = cycle_length
                    game.cycle_states[: len(visited_states_cycle), session_idx] = visited_states_cycle
                    for i in range(game.n):
                        game.cycle_prices[i, :cycle_length, session_idx] = price_history_cycle[i, :cycle_length]
                        game.cycle_profits[i, :cycle_length, session_idx] = visited_profits_cycle[i, :cycle_length]
                    game.cycle_consumer_surplus[:cycle_length, session_idx] = consumer_surplus_cycle
                    game.cycle_platform_profit[:cycle_length, session_idx] = platform_profit_cycle

                    # Return trimmed histories for this cycle
                    return (
                        cycle_length,
                        visited_states_cycle,
                        visited_profits_cycle,
                        price_history_cycle,
                        consumer_surplus_cycle,
                    )

        # Next action from current state under learned policy
        state = p.flatten()
        p_prime = game.index_strategies[(slice(None),) + tuple(state) + (session_idx,)]

    # If no cycle found within num_periods, use full histories
    game.cycle_length[session_idx] = game.num_periods
    game.cycle_states[:, session_idx] = visited_states
    for i in range(game.n):
        game.cycle_prices[i, :, session_idx] = price_history[i, :]
        game.cycle_profits[i, :, session_idx] = visited_profits[i, :]
    game.cycle_consumer_surplus[:, session_idx] = consumer_surplus_history
    game.cycle_platform_profit[:, session_idx] = platform_profit_history

    return (
        game.num_periods,
        visited_states,
        visited_profits,
        price_history,
        consumer_surplus_history,
    )


def compute_state_number(game, prices):
    """Compute a scalar state index from a price configuration.

    The state index treats the flattened price-history as a base-k number,
    where k is the number of discrete price levels. There is **no**
    reference-price component in the state for this linear-duopoly model.
    """
    state = 0
    multiplier = 1
    
    # Flatten prices array and convert to index in state space
    flat_prices = prices.flatten()
    for i in range(len(flat_prices)):
        state += flat_prices[i] * multiplier
        multiplier *= game.k

    return state


# ---------------------------------------------------------------------------
# Experimental: joint platform Q-learning agent
# ---------------------------------------------------------------------------

def run_joint_platform_agent(game, num_sessions: int | None = None):
    """Run Q-learning for a *single* virtual platform agent controlling both prices.

    This is an experimental helper that does **not** modify or depend on the
    standard multi-agent Q-learning logic above. Instead, we treat the
    platform as one Q-learning agent whose **action** is a joint price pair
    (p1, p2), chosen from the same discrete price grid `game.A` used by the
    two-firm model.

    Key design choices:

    * State space: same as the existing linear-duopoly model with memory=1,
      i.e. the last observed price indices for the two firms, (i1, i2).
    * Action space: joint price indices (j1, j2), giving k^2 possible
      actions. We store Q-values as Q[i1, i2, j1, j2].
    * Reward: platform profit Π_PL = λ * (p1*q1 + p2*q2), computed via
      `game.linear_demand` and the existing demand parameters.

    This function leaves all existing behavior untouched. It is intended to
    be called explicitly from a notebook or script to compare the behavior
    of a centralized platform agent with the usual `platform_platform`
    regime where two Q-learning agents each choose one price with platform
    profit as their reward.

    Parameters
    ----------
    game : LinearDuopolyModel
        The underlying economic model; its parameters (A, m, w, theta,
        lambda_, alpha, beta, delta, etc.) are reused here.
    num_sessions : int, optional
        Number of independent learning sessions to run. Defaults to
        `game.num_sessions`.

    Returns
    -------
    np.ndarray
        Array of shape (num_sessions, 2) containing the final greedy
        (p1, p2) price pair chosen by the joint platform agent in each
        session (in **price levels**, not indices).
    """

    k = game.k
    alpha = game.alpha
    beta = game.beta
    delta = game.delta
    tstable = int(getattr(game, "tstable", 1e5))
    tmax = int(getattr(game, "tmax", 1e7))

    if num_sessions is None:
        num_sessions = game.num_sessions

    # ------------------------------------------------------------------
    # Q initialisation: platform-profit prior, same for all states
    # ------------------------------------------------------------------
    # For each joint action (j1, j2) we compute the one-period platform
    # profit Π_PL(j1, j2) and set the initial Q-value equal to the
    # infinite-horizon discounted value of always playing that action:
    #
    #     Q_0(j1, j2) = Π_PL(j1, j2) / (1 - δ).
    #
    # This mirrors LinearDuopolyModel.init_Q, but for a single agent with
    # joint actions. The same prior is broadcast to all states (i1, i2),
    # exactly as you requested.

    joint_rewards = np.zeros((k, k), dtype=float)
    for j1 in range(k):
        for j2 in range(k):
            prices = np.array([game.A[j1], game.A[j2]], dtype=float)
            joint_rewards[j1, j2] = game.compute_platform_reward(prices)

    base_Q_actions = joint_rewards / (1.0 - delta)

    final_prices = []  # list of [p1, p2] in levels

    for i_session in range(num_sessions):
        # Q[state, action] with state=(i1,i2), action=(j1,j2)
        Q = np.zeros((k, k, k, k), dtype=float)
        # Broadcast the platform-profit prior across all states
        Q[:] = base_Q_actions[None, None, :, :]

        # Random initial state of price indices (two firms, memory=1)
        s = generate_init_state(game)
        i1, i2 = int(s[0]), int(s[1])

        stable = 0
        converged = False

        for t in range(tmax):
            # ε-greedy style exploration probability
            pr_explore = np.exp(-t * beta)

            # Current best joint action under exploitation
            q_slice = Q[i1, i2]  # shape (k, k)
            old_argmax_flat = int(np.argmax(q_slice))

            if np.random.rand() < pr_explore:
                j1 = np.random.randint(0, k)
                j2 = np.random.randint(0, k)
            else:
                j1, j2 = divmod(old_argmax_flat, k)

            # Convert indices to price levels and compute platform reward.
            # The model's compute_platform_reward applies the asymmetric
            # participation penalty when asymmetry_case=True; under the
            # symmetric model it equals the original lambda * dot(p, q).
            prices = np.array([game.A[j1], game.A[j2]], dtype=float)
            reward = game.compute_platform_reward(prices)

            # One-step Q-learning update
            old_value = Q[i1, i2, j1, j2]
            max_qprime = float(np.max(Q[j1, j2]))  # next state is last prices
            target = reward + delta * max_qprime
            Q[i1, i2, j1, j2] = (1.0 - alpha) * old_value + alpha * target

            # Stability check: did the greedy joint action at this state change?
            new_argmax_flat = int(np.argmax(Q[i1, i2]))
            same_argmax = (old_argmax_flat == new_argmax_flat)
            stable = (stable + same_argmax) * same_argmax

            # Transition: new state is the chosen price pair
            i1, i2 = j1, j2

            if stable > tstable:
                converged = True
                break

        # After learning, take the greedy joint action at the last state
        q_slice = Q[i1, i2]
        best_flat = int(np.argmax(q_slice))
        best_j1, best_j2 = divmod(best_flat, k)
        final_prices.append([float(game.A[best_j1]), float(game.A[best_j2])])

    return np.asarray(final_prices)


def run_joint_platform_agent_general(game, num_sessions=None):
    """Joint platform agent for arbitrary N firms (flat-indexed Q-table).

    Returns array of shape (num_sessions, N) with final greedy prices.
    """
    N = game.n
    k = game.k
    alpha, beta, delta = game.alpha, game.beta, game.delta
    tstable = int(getattr(game, "tstable", 1e5))
    tmax = int(getattr(game, "tmax", 1e7))
    if num_sessions is None:
        num_sessions = game.num_sessions

    S = k ** N
    dims = tuple([k] * N)

    # Precompute platform reward for every joint action
    rewards = np.zeros(S)
    for a in range(S):
        idx = np.unravel_index(a, dims)
        p = np.array([game.A[i] for i in idx])
        rewards[a] = game.compute_platform_reward(p)

    base_Q = rewards / (1.0 - delta)
    final_prices = []

    for _ in range(num_sessions):
        Q = np.tile(base_Q, (S, 1)).copy()
        s = int(np.ravel_multi_index(tuple(np.random.randint(0, k, N)), dims))
        stable = 0

        for t in range(tmax):
            old_best = int(np.argmax(Q[s]))
            if np.random.rand() < np.exp(-t * beta):
                a = np.random.randint(0, S)
            else:
                a = old_best

            Q[s, a] += alpha * (rewards[a] + delta * np.max(Q[a]) - Q[s, a])

            new_best = int(np.argmax(Q[s]))
            same = (old_best == new_best)
            stable = (stable + same) * same
            s = a

            if stable > tstable:
                break

        best = np.unravel_index(int(np.argmax(Q[s])), dims)
        final_prices.append([float(game.A[i]) for i in best])

    return np.asarray(final_prices)
