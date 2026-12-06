"""Unit and regression tests for evolutionary-strategies algorithms, GP ops, and README markers."""

from __future__ import annotations

import os
import re
import sys
import unittest
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

REPO_ROOT = Path(__file__).resolve().parents[1]
ES_DIR = REPO_ROOT / "evolutionary-strategies"
if str(ES_DIR) not in sys.path:
    sys.path.insert(0, str(ES_DIR))

try:
    import jax
    import jax.numpy as jnp
    import numpy as np

    HAS_JAX = True
except ImportError:
    HAS_JAX = False


@unittest.skipUnless(HAS_JAX, "JAX not installed in current interpreter")
class TestEvolutionaryStrategiesInvariants(unittest.TestCase):
    def test_apply_op_jax_all_ops_finite_and_clipped(self) -> None:
        from src.family2_programs import N_OPS, apply_op_jax

        for op_id in range(N_OPS):
            out = apply_op_jax(jnp.array(op_id), jnp.array(1e5, dtype=jnp.float32), jnp.array(1e5, dtype=jnp.float32))
            self.assertTrue(bool(jnp.isfinite(out)), msg=f"Non-finite output for op {op_id}")
            self.assertLessEqual(float(jnp.abs(out)), 100.0 + 1e-5)

            out_nan = apply_op_jax(jnp.array(op_id), jnp.array(jnp.nan, dtype=jnp.float32), jnp.array(1.0, dtype=jnp.float32))
            self.assertTrue(bool(jnp.isfinite(out_nan)), msg=f"NaN leaked for op {op_id}")

    def test_forward_lgp_and_cgp_shapes(self) -> None:
        from src.family2_programs import CartesianGP, LinearGP, forward_cgp_jax, forward_lgp_jax

        rng = jax.random.PRNGKey(0)
        obs = jnp.array([0.1, -0.2, 0.3], dtype=jnp.float32)

        lgp = LinearGP(pop_size=8, prog_len=12, obs_dim=3, act_dim=1, n_extra_regs=4)
        st_l = lgp.init(rng)
        self.assertEqual(st_l.programs.shape[0], 8)
        out_l = forward_lgp_jax(st_l.programs[0], obs, 3, 1, lgp.n_regs, lgp.out_start)
        self.assertEqual(out_l.shape, (1,))
        self.assertTrue(bool(jnp.all(jnp.isfinite(out_l))))

        cgp = CartesianGP(n_cols=10, obs_dim=3, act_dim=1, pop_size=5)
        st_c = cgp.init(rng)
        self.assertEqual(st_c.programs.shape[0], 5)
        out_c = forward_cgp_jax(st_c.programs[0], obs, 3, 1, cgp.n_cols)
        self.assertEqual(out_c.shape, (1,))
        self.assertTrue(bool(jnp.all(jnp.isfinite(out_c))))

    def test_family1_and_family3_ask_tell_contract(self) -> None:
        from src.family1_direct import DE, OpenAIES, SimpleGA
        from src.family3_eda import CMAES, PBIL

        dim = 12
        rng = jax.random.PRNGKey(42)

        for algo in (SimpleGA(pop_size=8), DE(pop_size=8), OpenAIES(pop_size=8), CMAES(pop_size=8, sigma0=0.5), PBIL(pop_size=8)):
            rng, k_init, k_ask = jax.random.split(rng, 3)
            state = algo.init(k_init, dim)
            pop, state = algo.ask(state, k_ask)
            self.assertEqual(pop.shape[1], dim, msg=f"{algo.__class__.__name__} wrong dim")
            fitness = jnp.array(-np.sum(np.asarray(pop) ** 2, axis=1), dtype=jnp.float32)
            if isinstance(algo, DE):
                state2 = algo.tell(state, fitness, pop)
            elif isinstance(algo, SimpleGA):
                state2 = algo.tell(state, fitness, k_ask)
            elif isinstance(algo, CMAES):
                state2 = algo.tell(state, pop, fitness)
            elif isinstance(algo, OpenAIES):
                state2 = algo.tell(state, fitness)
            else:
                state2 = algo.tell(state, fitness, pop, k_ask)
            best = algo.best_params(state2)
            self.assertEqual(np.asarray(best).shape, (dim,))
            self.assertTrue(np.all(np.isfinite(best)))

    def test_readme_table_markers_balanced(self) -> None:
        readme = (ES_DIR / "README.md").read_text(encoding="utf-8")
        begins = re.findall(r"<!-- BEGIN:(\w+) -->", readme)
        ends = re.findall(r"<!-- END:(\w+) -->", readme)
        self.assertGreater(len(begins), 0, "Expected auto-generated table markers in README")
        self.assertEqual(begins, ends, "Mismatched BEGIN/END table markers in evolutionary-strategies/README.md")


if __name__ == "__main__":
    unittest.main()
