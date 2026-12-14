# One step on the quadratic: GD, sign descent and Adam

The same comparison at six checkpoints, with the split by target count, is in [`adam/README.md`](../adam/README.md) (Adam over training). Paths are relative to `analysis/`, where every command runs (`source env.sh` goes there).

## Step 918 (lm_head)

- **One step on the quadratic** (`one_step/results/direction_curvature`): with the best step size for each direction,
  sign descent lowers the quadratic 86.5× more than gradient descent, Adam's next update 80× more and Adam
  without momentum 104× more (the actual loss: 92.9×, 83.0×, 108.9×). The quadratic predicts the actual loss
  change within 5.2% for every direction.
  Split additively over rows grouped by how often their token is a target (`--split`,
  `step000918_20261125-115250.json`; row j contributes ηg_j·d_j − η²d_j·(Gd)_j/2), GD gets 88% of its decrease
  from the 516 rows of tokens seen at least 100 times. Adam gets 70% from rows of tokens seen 1–9 times, 30%
  from 10–99 times and 1.4% from tokens with target count 0, while the frequent rows cost 1.3%; sign descent gets 75%,
  41% and 6.5%, and its frequent rows cost 22%. The actual loss by target position agrees: GD's step raises
  it at positions whose target has count 1–99, Adam's at those whose target has count ≥ 100. For this step, GD
  makes progress on frequent tokens and the per-coordinate methods on rare ones.

## Files

| file | role |
|---|---|
| `one_step/direction_curvature.py` | one step of GD, sign descent and Adam on the quadratic model of lm_head: best step size, predicted and actual loss decrease (needs the full checkpoint with the optimizer state) |
| `one_step/results/direction_curvature/` | one `.json` per run |
| `one_step/logs/` | raw logs of the runs |
