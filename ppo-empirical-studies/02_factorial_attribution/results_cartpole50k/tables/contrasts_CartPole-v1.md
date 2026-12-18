# CartPole-v1 planned contrasts

| contrast | A - B | mean | 95% CI | p | cliff_d | n | Holm p |
|---|---|---|---|---|---|---|---|
| Q1_total_gap | sb3_torch − cleanrl_torch | -0.9050 | [-40.8540,46.1961] | 0.957031 | -0.1500 | 10 | 1 |
| Q2_stack_given_SB3spec | sb3_torch − jax_sb3 | 66.4440 | [17.3346,113.5673] | 0.0390625 | 0.4900 | 10 | 0.15625 |
| Q3_stack_given_CleanRLspec | cleanrl_torch − jax_cleanrl | -12.5490 | [-43.7519,11.0510] | 0.521484 | 0.2900 | 10 | 1 |
| Q4_specBridge_torch | sb3_torch − cleanrl_sb3mode_torch | 3.6010 | [-12.9923,24.4951] | 0.796875 | 0.1200 | 10 | 1 |
| Q5_spec_within_JAX | jax_sb3 − jax_cleanrl | -79.8980 | [-129.4740,-31.9205] | 0.0195312 | -0.5500 | 10 | 0.117188 |
| Q6_bridge_vs_JAXSB3 | cleanrl_sb3mode_torch − jax_sb3 | 62.8430 | [21.2631,106.7354] | 0.0234375 | 0.4600 | 10 | 0.117188 |