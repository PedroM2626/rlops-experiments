"""Unit and regression tests for ppo-empirical-studies (Phase 2 specs, variants, GAE)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PHASE2_DIR = REPO_ROOT / "ppo-empirical-studies" / "02_factorial_attribution"
if str(PHASE2_DIR) not in sys.path:
    sys.path.insert(0, str(PHASE2_DIR))

import specs  # noqa: E402
import variants  # noqa: E402


def compute_gae_reference(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    last_value: float,
    last_done: float,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
    use_shifted_done: bool = False,
) -> np.ndarray:
    """Reference GAE computation contrasting canonical dones[t] vs shifted dones[t+1]."""
    n_steps = len(rewards)
    advantages = np.zeros(n_steps, dtype=np.float64)
    last_gae = 0.0
    for t in reversed(range(n_steps)):
        if t == n_steps - 1:
            next_val = last_value
            next_non_terminal = 1.0 - (last_done if use_shifted_done else dones[t])
        else:
            next_val = values[t + 1]
            next_non_terminal = 1.0 - (dones[t + 1] if use_shifted_done else dones[t])
        delta = rewards[t] + gamma * next_val * next_non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[t] = last_gae
    return advantages


class TestPPOSpecsAndVariants(unittest.TestCase):
    def test_spec_sb3_vs_cleanrl_exact_deltas(self) -> None:
        sb3 = specs.SPEC_SB3
        crl = specs.SPEC_CLEANRL
        self.assertFalse(sb3["clip_value_loss"])
        self.assertTrue(crl["clip_value_loss"])
        self.assertFalse(sb3["anneal_lr"])
        self.assertTrue(crl["anneal_lr"])
        self.assertFalse(sb3["value_loss_half"])
        self.assertTrue(crl["value_loss_half"])
        self.assertTrue(sb3["timeout_bootstrap"])
        self.assertFalse(crl["timeout_bootstrap"])
        # Shared invariants
        for key in ("advantage_normalisation", "ortho_hidden_gain", "ortho_actor_gain", "ortho_critic_gain"):
            self.assertEqual(sb3[key], crl[key], msg=f"Unexpected delta on shared key {key}")

    def test_variants_registry_completeness(self) -> None:
        expected_main = {
            "sb3_torch",
            "cleanrl_torch",
            "cleanrl_sb3mode_torch",
            "jax_sb3",
            "jax_cleanrl",
        }
        expected_abls = {
            "jax_abl_novclip",
            "jax_abl_noanneal",
            "jax_abl_fullmse",
            "jax_abl_tboot",
        }
        ids = set(variants.VARIANT_IDS)
        self.assertTrue(expected_main.issubset(ids))
        self.assertTrue(expected_abls.issubset(ids))
        self.assertEqual(len(variants.VARIANT_IDS), len(ids), "Duplicate variant IDs detected")

    def test_timesteps_floor(self) -> None:
        self.assertGreaterEqual(variants.timesteps_for("CartPole-v1", scale=0.0001), 1)
        self.assertEqual(
            variants.timesteps_for("LunarLander-v3", scale=1.0),
            variants.timesteps_for("LunarLander-v3", scale=1.0),
        )

    def test_gae_boundary_indexing_contrast(self) -> None:
        """Canonical dones[t] must zero bootstrap AT terminal step t; shifted dones[t+1] leaks across boundary."""
        rewards = np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float64)
        values = np.array([10.0, 10.0, 10.0, 10.0], dtype=np.float64)
        # Episode terminates at step t=1 (done=1 at index 1)
        dones = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
        adv_canonical = compute_gae_reference(rewards, values, dones, last_value=10.0, last_done=0.0, use_shifted_done=False)
        adv_shifted = compute_gae_reference(rewards, values, dones, last_value=10.0, last_done=0.0, use_shifted_done=True)

        from unittest.mock import patch
        import config
        from common import compute_gae
        for mode, expected in (("legacy", adv_shifted), ("canonical", adv_canonical)):
            with patch.object(config, "GAE_MODE", mode):
                adv, ret = compute_gae(rewards, values, dones, 10., False, .99, .95)
                np.testing.assert_allclose(adv, expected, atol=1e-6)
                np.testing.assert_allclose(ret, values + expected, atol=1e-6)

        # At terminal step t=1, canonical delta must be r_1 - V(s_1) = 1 - 10 = -9 (no bootstrap)
        self.assertAlmostEqual(adv_canonical[1], -9.0, places=6)
        # Shifted indexing erroneously bootstraps at t=1 using dones[2]=0
        self.assertNotAlmostEqual(adv_shifted[1], -9.0, places=3)


if __name__ == "__main__":
    unittest.main()
