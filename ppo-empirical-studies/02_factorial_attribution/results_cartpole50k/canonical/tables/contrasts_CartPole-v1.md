# CartPole-v1 planned contrasts

| contrast | A - B | mean | 95% CI | p | cliff_d | n | Holm p |
|---|---|---|---|---|---|---|---|
| Q1_total_gap | sb3_torch − cleanrl_torch | -17.8280 | [-72.0960,32.2883] | 0.578125 | -0.1200 | 10 | 1 |
| Q2_stack_given_SB3spec | sb3_torch − jax_sb3 | -1.0960 | [-63.9092,69.0672] | 0.978516 | 0.0200 | 10 | 1 |
| Q3_stack_given_CleanRLspec | cleanrl_torch − jax_cleanrl | -13.5440 | [-44.0802,12.1548] | 0.425781 | -0.0900 | 10 | 1 |
| Q4_specBridge_torch | sb3_torch − cleanrl_sb3mode_torch | 51.5470 | [-15.4468,122.7081] | 0.238281 | 0.4000 | 10 | 1 |
| Q5_spec_within_JAX | jax_sb3 − jax_cleanrl | -30.2760 | [-85.1598,12.1073] | 0.324219 | -0.2600 | 10 | 1 |
| Q6_bridge_vs_JAXSB3 | cleanrl_sb3mode_torch − jax_sb3 | -52.6430 | [-119.0115,5.3428] | 0.177734 | -0.3200 | 10 | 1 |