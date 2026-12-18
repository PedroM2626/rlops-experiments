"""Matched CartPole training and held-out force sensitivity for direct search."""
import json
from pathlib import Path
import time
import subprocess
import jax
import jax.numpy as jnp
import gymnax
from src.environments import make_pop_eval_fn, forward_mlp
from src.family1_direct import SimpleGA, OpenAIES

POP, GENERATIONS, ROLLOUTS = 32, 25, 4
TEST_SEED = 99999
FORCES = (8., 10., 12.)
TASK = "CartPole-v1"


def trainer(algorithm):
    evaluate = make_pop_eval_fn(TASK, ROLLOUTS)

    @jax.jit
    def train(key):
        key, init = jax.random.split(key)
        state = algorithm.init(init, evaluate.n_params)

        def generation(state, key):
            ask, score, update = jax.random.split(key, 3)
            pop, state = algorithm.ask(state, ask)
            fitness = evaluate(pop, score)
            if isinstance(algorithm, SimpleGA):
                state = algorithm.tell(state, fitness, update)
            else:
                state = algorithm.tell(state, fitness)
            return state, fitness.sum() * ROLLOUTS

        state, steps = jax.lax.scan(generation, state, jax.random.split(key, GENERATIONS))
        return algorithm.best_params(state), steps.sum()
    return train


@jax.jit
def test(policy, force):
    env, default = gymnax.make(TASK)
    params = default.replace(force_mag=force)

    def episode(key):
        reset, run = jax.random.split(key)
        obs, state = env.reset(reset, params)

        def step(carry, key):
            obs, state, done = carry
            action = jnp.argmax(forward_mlp(policy, obs, 4, 2))
            obs, state, reward, term, trunc, _ = env.step(key, state, action, params)
            return (obs, state, done | term | trunc), jnp.where(done, 0., reward)

        _, rewards = jax.lax.scan(step, (obs, state, False), jax.random.split(run, 500))
        return rewards.sum()
    return jax.vmap(episode)(jax.random.split(jax.random.PRNGKey(TEST_SEED), 100))


def main():
    algorithms = [trainer(cls(pop_size=POP)) for cls in (SimpleGA, OpenAIES)]
    records = dict(task=TASK, population=POP, generations=GENERATIONS, rollouts=ROLLOUTS,
                   test_seed=TEST_SEED, jax=jax.__version__, backend=jax.default_backend(),
                   base_revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
                   runs=[])
    for train in algorithms:
        jax.block_until_ready(train(jax.random.PRNGKey(999)))
    for seed in range(10):
        for train in algorithms[::1 if seed % 2 == 0 else -1]:
            start = time.perf_counter()
            policy, steps = jax.block_until_ready(train(jax.random.PRNGKey(seed)))
            elapsed = time.perf_counter() - start
            name = "SimpleGA" if train is algorithms[0] else "OpenAI-ES"
            scores = {str(force): test(policy, force).tolist() for force in FORCES}
            records["runs"].append(dict(algorithm=name, seed=seed, train_seconds=elapsed,
                                        active_steps=int(steps), returns=scores))
            print(name, seed, elapsed, [sum(r)/len(r) for r in scores.values()], flush=True)
    Path("results/force_robustness.json").write_text(json.dumps(records, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
