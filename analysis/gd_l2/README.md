# Gradient descent (ℓ2 geometry)

The smoothness constant L = λ_max(G) is in [`L/`](L/README.md), the strong-convexity constant μ = λ_min(G) and κ₂ = L/μ in [`mu/`](mu/README.md). `gd_l2/mu/cv_structure.py` also gives L of single layer-11 matrices (`gd_l2/L/run_groups.sh` calls it). Paths are relative to `analysis/`, where every command runs (`source env.sh` goes there).

Each subfolder keeps the work that the report does not use in an `experimental/` folder: [`L/experimental/`](L/README.md#files) (the study of the number of windows) and [`mu/experimental/`](mu/README.md#files) (μ by token frequency, the Lanczos feasibility test and the float64 check of attention c_v). Their results and logs stay in `L/results/`, `L/logs/`, `mu/results/` and `mu/logs/`.
