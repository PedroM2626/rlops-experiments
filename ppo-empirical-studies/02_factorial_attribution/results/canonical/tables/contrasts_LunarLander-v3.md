# LunarLander-v3 planned contrasts

| contrast | A - B | mean | 95% CI | p | cliff_d | n | Holm p |
|---|---|---|---|---|---|---|---|
| Q1_total_gap | sb3_torch − cleanrl_torch | 14.5871 | [-49.1737,75.3518] | 0.662109 | 0.2000 | 10 | 1 |
| Q2_stack_given_SB3spec | sb3_torch − jax_sb3 | -5.6984 | [-95.9729,81.5317] | 0.919922 | 0.0200 | 10 | 1 |
| Q3_stack_given_CleanRLspec | cleanrl_torch − jax_cleanrl | 4.3003 | [-20.3999,25.2096] | 0.746094 | 0.2400 | 10 | 1 |
| Q4_specBridge_torch | sb3_torch − cleanrl_sb3mode_torch | -23.5326 | [-62.0016,14.7924] | 0.285156 | -0.1200 | 10 | 1 |
| Q5_spec_within_JAX | jax_sb3 − jax_cleanrl | 24.5858 | [-12.4158,61.1852] | 0.246094 | 0.2200 | 10 | 1 |
| Q6_bridge_vs_JAXSB3 | cleanrl_sb3mode_torch − jax_sb3 | 17.8342 | [-53.1878,92.2854] | 0.650391 | 0.1000 | 10 | 1 |