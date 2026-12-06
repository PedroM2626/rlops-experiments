# CartPole-v1 planned contrasts

| contrast | A - B | boot_mean | 95% CI | p | cliff_d | n |
|---|---|---|---|---|---|---|
| Q1_total_gap | sb3_torch $-$ cleanrl_torch | -0.62 | [-40.85, 46.20] | 0.9380 | -0.150 | 10 |
| Q2_stack_given_SB3spec | sb3_torch $-$ jax_sb3 | 65.92 | [17.33, 113.57] | 0.0092 | 0.490 | 10 |
| Q3_stack_given_CleanRLspec | cleanrl_torch $-$ jax_cleanrl | -12.51 | [-43.75, 11.05] | 0.4036 | 0.290 | 10 |
| Q4_specBridge_torch | sb3_torch $-$ cleanrl_sb3mode_torch | 3.56 | [-12.99, 24.50] | 0.7628 | 0.120 | 10 |
| Q5_spec_within_JAX | jax_sb3 $-$ jax_cleanrl | -79.85 | [-129.47, -31.92] | 0.0012 | -0.550 | 10 |
| Q6_bridge_vs_JAXSB3 | cleanrl_sb3mode_torch $-$ jax_sb3 | 62.84 | [21.26, 106.74] | 0.0024 | 0.460 | 10 |