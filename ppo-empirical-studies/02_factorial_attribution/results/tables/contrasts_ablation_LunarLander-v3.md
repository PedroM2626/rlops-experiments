# LunarLander-v3 ablation contrasts (per-delta, JAX)

| contrast | A - B | mean | 95% CI | p | cliff_d | n | Holm p |
|---|---|---|---|---|---|---|---|
| ABL_novclip_vs_cleanrl | jax_abl_novclip − jax_cleanrl | 31.5439 | [7.9490,53.4895] | 0.0371094 | 0.5200 | 10 | 0.148438 |
| ABL_noanneal_vs_cleanrl | jax_abl_noanneal − jax_cleanrl | 22.9502 | [8.2956,40.1035] | 0.0175781 | 0.3000 | 10 | 0.0878906 |
| ABL_fullmse_vs_cleanrl | jax_abl_fullmse − jax_cleanrl | -0.6522 | [-23.5460,25.1973] | 0.964844 | 0.0200 | 10 | 0.964844 |
| ABL_tboot_vs_cleanrl | jax_abl_tboot − jax_cleanrl | -18.0454 | [-40.2103,3.7682] | 0.15625 | -0.3000 | 10 | 0.46875 |
| ABL_novclip_vs_sb3 | jax_abl_novclip − jax_sb3 | -18.6214 | [-47.1385,10.8521] | 0.255859 | -0.3200 | 10 | 0.511719 |
| ABL_noanneal_vs_sb3 | jax_abl_noanneal − jax_sb3 | -27.2151 | [-42.9068,-11.2993] | 0.0117188 | -0.4600 | 10 | 0.0703125 |
| ABL_fullmse_vs_sb3 | jax_abl_fullmse − jax_sb3 | -50.8176 | [-62.6891,-37.2480] | 0.00195312 | -0.8400 | 10 | 0.015625 |
| ABL_tboot_vs_sb3 | jax_abl_tboot − jax_sb3 | -68.2107 | [-87.8206,-47.2594] | 0.00195312 | -0.9200 | 10 | 0.015625 |