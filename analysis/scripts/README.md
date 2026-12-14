# Runs across folders

Paths are relative to `analysis/`, where every command runs (`source env.sh` goes there).

| file | role |
|---|---|
| `scripts/run_geometry_sweep.sh` | missing layer-11 matrices, then the step-918 lm_head analyses (μ, one step, Adam's geometry) at other checkpoints; time-limited, skips existing results. Each result and log goes to its folder; `RES=<dir>` puts them all under `<dir>` (smoke test). Launch lines in its header |
| `scripts/logs/` | the sweep's own log |
