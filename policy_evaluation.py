import numpy as np

from marsrover import GAMMA, GRID, MarsRoverEnv, value_iteration

CHECKPOINTS = (1_000, 5_000, 20_000)
MC_CHECKPOINTS = (*CHECKPOINTS, 100_000)


def monte_carlo(env, policy, gamma=GAMMA, checkpoints=MC_CHECKPOINTS):
    values = np.zeros(len(policy))
    visits = np.zeros(len(policy), dtype=int)
    snapshots = {}
    start_history = []
    for number in range(1, checkpoints[-1] + 1):
        start, _ = env.reset(seed=42 if number == 1 else None)
        state = start
        episode = []
        done = False
        while not done:
            next_state, reward, terminated, truncated, _ = env.step(policy[state])
            episode.append((state, reward))
            state = next_state
            done = terminated or truncated

        total_return = 0.0
        for state, reward in reversed(episode):
            total_return = reward + gamma * total_return
            visits[state] += 1
            values[state] += (total_return - values[state]) / visits[state]

        start_history.append(values[start])
        if number in checkpoints:
            snapshots[number] = values.copy()
    return snapshots, np.array(start_history)


def td_zero(env, policy, alpha=0.01, gamma=GAMMA):
    values = np.zeros(len(policy))
    snapshots = {}
    start_history = []
    for number in range(1, CHECKPOINTS[-1] + 1):
        start, _ = env.reset(seed=42 if number == 1 else None)
        state = start
        done = False
        while not done:
            next_state, reward, terminated, truncated, _ = env.step(policy[state])
            future_value = 0.0 if terminated else values[next_state]
            target = reward + gamma * future_value
            values[state] += alpha * (target - values[state])
            state = next_state
            done = terminated or truncated

        start_history.append(values[start])
        if number in CHECKPOINTS:
            snapshots[number] = values.copy()
    return snapshots, np.array(start_history)


if __name__ == "__main__":
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    dp_values, policy = value_iteration(MarsRoverEnv())
    for label, evaluate in (("Monte Carlo", monte_carlo), ("TD(0)", td_zero)):
        snapshots, history = evaluate(MarsRoverEnv(), policy)
        for number, values in snapshots.items():
            print(f"{label} after {number:,} episodes")
            print(values.reshape(GRID, GRID).round(2))
        print(f"First within 0.25 of DP: {np.flatnonzero(abs(history - dp_values[0]) < 0.25)[0] + 1}")
        print(f"Last 5,000 estimates: mean={history[-5000:].mean():.3f}, SD={history[-5000:].std():.3f}")
        plt.plot(np.arange(1, len(history) + 1), history, label=label, linewidth=0.9)

    plt.axhline(dp_values[0], color="black", linestyle="--", label="DP")
    plt.xlabel("Episodes")
    plt.ylabel("Value estimate at (0, 0)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("policy_convergence.png", dpi=160)
