# CartPole-v1 planned contrasts

| contrast | A - B | mean | 95% CI | p | cliff_d | n | Holm p |
|---|---|---|---|---|---|---|---|
| Q1_total_gap | sb3_torch − cleanrl_torch | 0.0000 | [0.0000,0.0000] | 1 | 0.0000 | 5 | 1 |
| Q2_stack_given_SB3spec | sb3_torch − jax_sb3 | 1.6040 | [0.0000,4.8120] | 1 | 0.2000 | 5 | 1 |
| Q3_stack_given_CleanRLspec | cleanrl_torch − jax_cleanrl | 0.0000 | [0.0000,0.0000] | 1 | 0.0000 | 5 | 1 |
| Q4_specBridge_torch | sb3_torch − cleanrl_sb3mode_torch | 59.5820 | [16.4400,111.6000] | 0.125 | 0.8000 | 5 | 0.75 |
| Q5_spec_within_JAX | jax_sb3 − jax_cleanrl | -1.6040 | [-4.8120,0.0000] | 1 | -0.2000 | 5 | 1 |
| Q6_bridge_vs_JAXSB3 | cleanrl_sb3mode_torch − jax_sb3 | -57.9780 | [-106.7880,-16.4400] | 0.125 | -0.7600 | 5 | 0.75 |