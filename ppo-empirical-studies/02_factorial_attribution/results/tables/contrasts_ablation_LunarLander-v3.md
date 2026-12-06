# LunarLander-v3 ablation contrasts (per-delta, JAX)

| contrast | A - B | boot_mean | 95% CI | p | cliff_d | n |
|---|---|---|---|---|---|---|
| ABL_novclip_vs_cleanrl | jax_abl_novclip $-$ jax_cleanrl | 31.74 | [7.95, 53.49] | 0.0096 | 0.520 | 10 |
| ABL_noanneal_vs_cleanrl | jax_abl_noanneal $-$ jax_cleanrl | 22.99 | [8.30, 40.10] | 0.0004 | 0.300 | 10 |
| ABL_fullmse_vs_cleanrl | jax_abl_fullmse $-$ jax_cleanrl | -0.69 | [-23.55, 25.20] | 0.9192 | 0.020 | 10 |
| ABL_tboot_vs_cleanrl | jax_abl_tboot $-$ jax_cleanrl | -18.29 | [-40.21, 3.77] | 0.1028 | -0.300 | 10 |
| ABL_novclip_vs_sb3 | jax_abl_novclip $-$ jax_sb3 | -18.50 | [-47.14, 10.85] | 0.2188 | -0.320 | 10 |
| ABL_noanneal_vs_sb3 | jax_abl_noanneal $-$ jax_sb3 | -26.91 | [-42.91, -11.30] | 0.0004 | -0.460 | 10 |
| ABL_fullmse_vs_sb3 | jax_abl_fullmse $-$ jax_sb3 | -50.93 | [-62.69, -37.25] | 0.0000 | -0.840 | 10 |
| ABL_tboot_vs_sb3 | jax_abl_tboot $-$ jax_sb3 | -67.97 | [-87.82, -47.26] | 0.0000 | -0.920 | 10 |