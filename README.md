# Four-Mass Time Series Dataset

This dataset follows the masses of A, B, C, and D over time. Each CSV row gives the four masses at one time point, starting from `(1, 1, 0, 0)` at time zero. The three task folders share an identical training file. Their test files let you examine reconstruction of the training trajectory, behavior on a finer time grid, and extrapolation beyond the training period.

## Files and time ranges

Each folder contains `train.csv` and `test.csv`. All three training files have 100 rows covering `t = 0` through `99` in steps of 1. The table describes the **test files**. Time ranges include both endpoints, and row counts exclude the header.

| Folder | Test rows | Time range | Time step | How to interpret the test set |
| --- | ---: | --- | ---: | --- |
| `reconstruction/` | 100 | 0 to 99 | 1 | The test file is byte-for-byte identical to the training file. Scores measure reconstruction of the observed trajectory. |
| `completion/` | 200 | 0 to 99.5 | 0.5 | The finer grid includes all 100 training times. Only the initial state matches exactly across all four masses. The final point at 99.5 is outside the training range. |
| `extrapolation/` | 100 | 0 to 198 | 2 | The first 50 points, from 0 to 98, overlap training times. The remaining 50, from 100 to 198, measure performance beyond the training period. |

## Columns

| CSV header | Meaning |
| --- | --- |
| *(empty first header)* | Numeric index interpreted as time `t`. It increases at a constant step within each file. |
| `mass A`, `mass B`, `mass C`, `mass D` | Four numeric mass values at that time, ordered A through D. |

Every file contains a value for each mass at every recorded time. The archive gives no physical units for time or mass and supplies no definitions for A through D.

## Properties of the trajectories

한 단계에서 A가 감소하는 양은 **` × 0.1 × A × B`**입니다. 매 단계가 시작될 때의 A와 B

- In every row, `A + D = 1` and `B + C = 1` to within `1e-15`. Knowing A and B therefore determines D and C to that precision.
- A decreases and D increases throughout each trajectory. C rises to a peak and then falls. In the training data its peak is about 0.423 at `t = 14`.
- The time step affects the values at shared times. For example, at `t = 1`, training gives `mass A = 0.9`, while the completion test gives `0.904875` after two half-steps. Compare rows by time when measuring this difference.

The following update rule reproduces the supplied trajectories to floating-point precision. It was inferred from the numerical values. The archive does not document the original generation procedure. In the equations, `h` is the time step and the right-hand side uses the masses at the start of the step.

```text
r1 = 0.1 * A * B
r2 = 0.05 * C
A_next = A - h * r1
B_next = B + h * (r2 - r1)
C_next = C + h * (r1 - r2)
D_next = D + h * r1
```

## Load and compare with pandas

Run this example from the directory containing the three task folders. It compares the completion test with training at their shared times and identifies the time of the largest absolute difference across the four masses.

```python
from pathlib import Path
import pandas as pd

folder = Path("completion")
train = pd.read_csv(folder / "train.csv", index_col=0).rename_axis("t")
test = pd.read_csv(folder / "test.csv", index_col=0).rename_axis("t")

shared = train.index.intersection(test.index)
gap = (test.loc[shared] - train.loc[shared]).abs().max(axis=1)
print(f"Largest difference across {len(shared)} shared times = {gap.max():.5f} at t={gap.idxmax():g}")
# Largest difference across 100 shared times = 0.01146 at t=5
```
