import gymnasium as gym
from gymnasium.utils.env_checker import check_env
from marsrover import MarsRoverEnv


def test_random_episode():
    gym.register(id="MarsRover-v0", entry_point=MarsRoverEnv)
    with gym.make("MarsRover-v0") as env:
        check_env(env.unwrapped, skip_render_check=True)
        s, info = env.reset(seed=51)
        env.action_space.seed(51)
        assert s == 0

        print("(s, a, reward, s_next)")
        for _ in range(1000):  # Fail the test if the episode never ends.
            a = int(env.action_space.sample())
            result = env.step(a)
            if _ == 0:
                print("First step:", result)
            assert isinstance(result, tuple) and len(result) == 5
            s_next, reward, terminated, truncated, info = result
            print((s, a, reward, s_next))

            assert env.observation_space.contains(s_next)
            assert reward == {8: -10, 12: -10, 24: 10}.get(s_next, -1)
            assert terminated == (s_next in {8, 12, 24})
            assert not truncated
            if terminated:
                print("Reached goal" if s_next == 24 else "Fell into crater")
                return
            s = s_next

        raise AssertionError("Episode exceeded 1000 steps")


if __name__ == "__main__":
    test_random_episode()
