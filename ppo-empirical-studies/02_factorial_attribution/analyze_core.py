"""Data loading for analyze.py: reads the per-variant/per-seed evaluation
reward table and collapses its columns into one array of seed means per variant.
"""


def load_rewards(env_id):
    import csv as _csv
    import numpy as _np
    from pathlib import Path as _P
    import variants as _v
    p = _P(_v.TABLES_DIR) / f"eval_rewards_{env_id}.csv"
    with open(p, encoding="utf-8") as f:
        reader = _csv.DictReader(f)
        cols = reader.fieldnames or []
        if not cols or len(set(cols)) != len(cols):
            raise ValueError(f"Empty or duplicate reward columns in {p}")
        rows = list(reader)
    import config
    if len(rows) != config.N_EVAL_EPISODES or any(None in row for row in rows):
        raise ValueError(f"Expected {config.N_EVAL_EPISODES} complete episodes in {p}")
    data = {c: _np.asarray([float(r[c]) for r in rows]) for c in cols}
    if not all(_np.isfinite(values).all() for values in data.values()):
        raise ValueError(f"Non-finite reward in {p}")
    return data


def per_variant_seed_means(data):
    import numpy as _np
    out: dict[str, list[float]] = {}
    for col, arr in data.items():
        vid, _, seed = col.rpartition("__seed")
        out.setdefault(vid, []).append(float(arr.mean()))
    return {k: _np.asarray(sorted(v)) for k, v in out.items()}
