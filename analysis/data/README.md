# Data downloads

Shards go to `fineweb10B/` and `fineweb100B/` in `analysis/` (gitignored), or where `env.local.sh` puts them. Paths are relative to `analysis/`, where every command runs (`source env.sh` goes there).

| file | role |
|---|---|
| `data/download_shards.py`, `data/cached_fineweb100B.py` | FineWeb shard download (10B sample used for final results) |

```bash
python -m data.download_shards 1 2 10 11     # validation shard + training shards 1, 2, 10, 11
python -m data.cached_fineweb100B 0          # FineWeb-100B validation shard (for checks/val_check.py)
```
