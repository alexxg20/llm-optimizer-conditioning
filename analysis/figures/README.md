# Figures

The figures are shown in the [analysis README](../README.md#figures). Paths are relative to `analysis/`, where every command runs (`source env.sh` goes there).

| file | role |
|---|---|
| `figures/make_figures.py` | the figures in `figures/`, from the result files |
| `figures/make_report_figure.py` | Figure 1 of the 4-page report (`figures/lambda_over_training.pdf`), from `gd_l2/L/results/checkpoints/summary.csv` |

```bash
python -m figures.make_figures      # reads the results of every folder, writes figures/*.png and .pdf
python -m figures.make_report_figure   # Figure 1 of the 4-page report: figures/lambda_over_training.pdf
```