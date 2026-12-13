import numpy as np, gymnasium as gym
from gymnasium import spaces

GRID=5; GOAL=(4,4); CRATERS={(2,2),(1,3)}; SLIP=0.1; GAMMA=0.95
MOVES={0:(-1,0),1:(0,1),2:(1,0),3:(0,-1)}; PERP={0:[3,1],1:[0,2],2:[1,3],3:[2,0]}

def rc(s): return divmod(s,GRID)
def idx(r,c): return r*GRID+c

class MarsRoverEnv(gym.Env):
    def __init__(self, slip=SLIP):
        super().__init__()
        self.observation_space = spaces.Discrete(GRID*GRID)
        self.action_space = spaces.Discrete(4)
        self.goal = idx(*GOAL); self.craters = {idx(*c) for c in CRATERS}
        self.terminals = self.craters | {self.goal}
        self.slip = slip
        self.P = self._build_model()

    def _move(self, s, a): # move one cell, clipped at the walls
        r,c = rc(s); dr,dc = MOVES[a]
        return idx(min(max(r+dr,0),GRID-1), min(max(c+dc,0),GRID-1))
    
    def _reward(self, s_next):
        # TODO 1: return +10 at the goal, -10 in a crater, -1 otherwise
        if s_next == self.goal:
            return 10
        elif s_next in self.craters:
            return -10
        return -1
        
    def _build_model(self): # P[s][a] = [(prob, s_next, reward, terminated), ...]
        P = {s:{a:[] for a in range(4)} for s in range(GRID*GRID)}
        for s in range(GRID*GRID):
            for a in range(4):
                if s in self.terminals:
                    P[s][a]=[(1.0,s,0.0,True)]; continue

                outcomes = {}
                s_next = self._move(s, a)
                outcomes[s_next] = 1 - 2 * self.slip

                # Different directions can land on the same cell at a wall.
                for direction in PERP[a]:
                    s_next = self._move(s, direction)
                    outcomes[s_next] = outcomes.get(s_next, 0.0) + self.slip

                P[s][a] = [
                    (prob, sn, self._reward(sn), sn in self.terminals)
                    for sn, prob in outcomes.items()
                ]
        return P
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed); self.s = idx(0,0)
        return self.s, {}
    
    def step(self, action):
        tr = self.P[self.s][action]
        i = self.np_random.choice(len(tr), p=[t[0] for t in tr])
        _, s_next, reward, terminated = tr[i]
        self.s = s_next
        return s_next, reward, terminated, False, {}

def value_iteration(env, gamma=GAMMA, theta=1e-6):
    """Return the optimal state values and greedy actions."""
    values = np.zeros(env.observation_space.n)
    states = [s for s in range(len(values)) if s not in env.terminals]

    def action_values(state):
        scores = []
        for action in range(env.action_space.n):
            score = 0.0
            for probability, next_state, reward, terminated in env.P[state][action]:
                future_value = 0.0 if terminated else values[next_state]
                score += probability * (reward + gamma * future_value)
            scores.append(score)
        return scores

    while True:
        delta = 0.0
        for state in states:
            new_value = max(action_values(state))
            delta = max(delta, abs(new_value - values[state]))
            values[state] = new_value
        if delta < theta:
            break

    policy = np.full(len(values), -1, dtype=int)
    for state in states:
        policy[state] = np.argmax(action_values(state))
    return values, policy


if __name__ == "__main__":
    for slip in (0.1, 0.0):
        env = MarsRoverEnv(slip=slip)
        values, policy = value_iteration(env)
        print(f"Slip = {slip}")
        print(values.reshape(GRID, GRID).round(2))
        for row in range(GRID):
            symbols = []
            for col in range(GRID):
                state = idx(row, col)
                if state == env.goal:
                    symbols.append("G")
                elif state in env.craters:
                    symbols.append("X")
                else:
                    symbols.append("^>v<"[policy[state]])
            print(" ".join(symbols))
