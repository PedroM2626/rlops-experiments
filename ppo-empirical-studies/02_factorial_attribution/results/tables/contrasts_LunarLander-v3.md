# LunarLander-v3 planned contrasts

| contrast | A - B | mean | 95% CI | p | cliff_d | n | Holm p |
|---|---|---|---|---|---|---|---|
| Q1_total_gap | sb3_torch − cleanrl_torch | 27.4859 | [-28.0808,79.4494] | 0.376953 | 0.3200 | 10 | 1 |
| Q2_stack_given_SB3spec | sb3_torch − jax_sb3 | -7.1753 | [-55.5895,40.9708] | 0.777344 | -0.0200 | 10 | 1 |
| Q3_stack_given_CleanRLspec | cleanrl_torch − jax_cleanrl | 15.5041 | [-10.4693,41.7220] | 0.294922 | 0.3200 | 10 | 1 |
| Q4_specBridge_torch | sb3_torch − cleanrl_sb3mode_torch | -15.8192 | [-59.5765,25.6277] | 0.537109 | -0.1200 | 10 | 1 |
| Q5_spec_within_JAX | jax_sb3 − jax_cleanrl | 50.1653 | [25.4776,78.0741] | 0.00585938 | 0.7200 | 10 | 0.0351562 |
| Q6_bridge_vs_JAXSB3 | cleanrl_sb3mode_torch − jax_sb3 | 8.6439 | [-13.0704,32.3796] | 0.513672 | 0.1600 | 10 | 1 |