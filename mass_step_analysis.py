"""시간 간격 h에 따른 질량 궤적 비교. 실행 예: python mass_step_analysis.py "/path/to/archive 2"

필요한 라이브러리: pandas, numpy, matplotlib
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")  # 화면이 없는 환경에서도 PNG로 저장한다.
import matplotlib.pyplot as plt
from matplotlib import font_manager


TASKS = ("reconstruction", "completion", "extrapolation")
MASSES = ["mass A", "mass B", "mass C", "mass D"]


def read_series(path):
    """단위가 표시되지 않은 첫 번째 열을 시간 인덱스 t로 사용한다."""
    frame = pd.read_csv(path, index_col=0, float_precision="round_trip")
    if list(frame.columns) != MASSES:
        raise ValueError(f"{path}: 예상 질량 열은 {MASSES}입니다.")
    frame = frame.apply(pd.to_numeric, errors="raise")
    frame.index = pd.Index(pd.to_numeric(frame.index, errors="raise"), name="t")
    times = frame.index.to_numpy(dtype=float)
    if len(times) < 2 or not np.isfinite(times).all() or not np.isfinite(frame).all().all():
        raise ValueError(f"{path}: 시간과 질량에는 유효한 숫자가 두 행 이상 필요합니다.")
    steps = np.diff(times)
    if (steps <= 0).any() or not np.allclose(steps, steps[0]):
        raise ValueError(f"{path}: 이 비교는 등간격으로 증가하는 시계열을 전제합니다.")
    return frame


def fit_rates(train):
    """학습 데이터에서 A의 감소율과 B의 회복률을 최소제곱법으로 추정한다."""
    a, b, c, _ = train.to_numpy().T
    dt = np.diff(train.index)
    da, db = np.diff(a) / dt, np.diff(b) / dt
    # 가정한 변화식: ΔA/h = -k1·A·B, (ΔB - ΔA)/h = k2·C.
    ab = (a[:-1] * b[:-1])[:, None]
    k1 = np.linalg.lstsq(ab, -da, rcond=None)[0].item()
    k2 = np.linalg.lstsq(c[:-1, None], db - da, rcond=None)[0].item()
    return k1, k2


def simulate(times, initial, k1, k2):
    """초기값부터 반복 계산한다. 중간에 관측된 질량을 다시 입력하지 않는다."""
    predicted = np.empty((len(times), len(MASSES)))
    predicted[0] = initial
    for i, h in enumerate(np.diff(times)):
        a, b, c, _ = predicted[i]
        loss = k1 * a * b
        recovery = k2 * c
        predicted[i + 1] = predicted[i] + h * np.array(
            [-loss, recovery - loss, loss - recovery, loss]
        )
    return pd.DataFrame(predicted, index=times, columns=MASSES)


def compare(train, tests, k1, k2):
    records, differences = [], {}
    for task, test in tests.items():
        # pandas가 시간과 질량 이름을 모두 맞춘 뒤 차이를 계산하게 한다.
        shared = train.index.intersection(test.index)
        if shared.empty:
            raise ValueError(f"{task}: 학습과 공통인 시점이 없습니다.")
        difference = (test.loc[shared] - train.loc[shared]).abs().max(axis=1)
        differences[task] = difference
        pred = simulate(test.index, test.iloc[0].to_numpy(), k1, k2)
        errors = (pred - test).abs()
        future = errors.loc[errors.index > train.index.max()]
        records.append({
            "과제": task, "행 수": len(test), "마지막 t": test.index[-1],
            "간격 h": test.index[1] - test.index[0], "공통 시점 수": len(shared),
            "공통 시점 최대차": difference.max(),
            "최대차 시점": difference.idxmax() if difference.max() > 0 else np.nan,
            "C 최고점 시점": test["mass C"].idxmax(), "C 최댓값": test["mass C"].max(),
            "전체 예측 최대오차": errors.to_numpy().max(),
            "학습 범위 이후 행 수": len(future),
            "이후 예측 최대오차": future.to_numpy().max() if len(future) else np.nan,
        })
    return pd.DataFrame(records).set_index("과제"), differences


def plot_comparison(tests, differences, path):
    """왼쪽은 C의 초기 변화, 오른쪽은 네 질량 중 가장 큰 공통 시점 차이다."""
    available_fonts = set(font_manager.get_font_names())
    korean_font = next((name for name in ("Apple SD Gothic Neo", "Malgun Gothic",
                                           "Noto Sans CJK KR", "NanumGothic")
                        if name in available_fonts), None)
    if korean_font:
        plt.rcParams["font.family"] = korean_font

    def label(korean, english):
        return korean if korean_font else english

    fig, (curves, gaps) = plt.subplots(1, 2, figsize=(11.4, 4.6))
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.17, top=0.80, wspace=0.25)
    fig.suptitle(label("시간 간격에 따른 질량 궤적의 변화", "How the time step changes the mass trajectories"),
                 x=0.075, y=0.97, ha="left", fontsize=19, fontweight="bold")
    styles = {"completion": ("#086d78", "-"), "reconstruction": ("#45536a", "--"),
              "extrapolation": ("#b04f25", "-.")}
    for task, (color, style) in styles.items():
        frame = tests[task]
        h = frame.index[1] - frame.index[0]
        early = frame.loc[frame.index <= 30, "mass C"]
        curves.plot(early.index, early, style, color=color, lw=2, label=f"h = {h:g}")
        if task == "reconstruction":  # 이 테스트는 학습 데이터와 같다. 기준선은 0이다.
            continue
        gap = differences[task]
        gaps.plot(gap.index, gap, style, color=color, lw=2, label=f"h = {h:g}")
        x, y = gap.idxmax(), gap.max()
        gaps.scatter(x, y, s=24, color=color, zorder=3)
        gaps.annotate(f"{y:.4f}  (t={x:g})", (x, y), xytext=(9, 5),
                      textcoords="offset points", fontsize=9, color=color)
    curves.set_title(label("초기 구간의 질량 C", "Mass C in the first 30 time units"), loc="left")
    curves.set(xlabel=label("시간 t", "Time t"), ylabel=label("질량 C", "Mass C"), xlim=(0, 30))
    gaps.set_title(label("학습값과 같은 시점에서의 차이", "Difference from training at shared times"),
                   loc="left")
    gaps.set(xlabel=label("공통 시점 t", "Shared time t"),
             ylabel=label("네 질량 중 최대 절대차", "Max. absolute difference across masses"))
    gaps.set_ylim(bottom=0, top=max(s.max() for s in differences.values()) * 1.22 or 1)
    curves.legend(frameon=False, loc="lower right")
    gaps.legend(frameon=False, loc="upper right")
    for ax in (curves, gaps):
        ax.grid(axis="y", color="#e2e7ea")
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#afbac1")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", nargs="?", type=Path,
                        default=Path.home() / "Downloads" / "archive 2")
    parser.add_argument("--figure", type=Path,
                        default=Path(__file__).with_name("mass_step_comparison.png"))
    args = parser.parse_args()
    trains = {task: read_series(args.data_dir / task / "train.csv") for task in TASKS}
    tests = {task: read_series(args.data_dir / task / "test.csv") for task in TASKS}
    train = trains["reconstruction"]
    if not all(frame.equals(train) for frame in trains.values()):
        raise ValueError("학습 파일들이 달라서 공통 학습 궤적을 사용할 수 없습니다.")
    if not tests["reconstruction"].equals(train):
        raise ValueError("reconstruction 테스트가 공통 학습 궤적과 다릅니다.")
    k1, k2 = fit_rates(train)
    summary, differences = compare(train, tests, k1, k2)
    print(f"공통 학습 데이터: {len(train)}행, t={train.index.min():g}~{train.index.max():g}")
    print(f"학습 데이터에서 추정한 계수: k1={k1:.8g}, k2={k2:.8g}")
    print("\n테스트 궤적 비교")
    print(summary.iloc[:, :8].to_string(float_format=lambda x: f"{x:.6g}", na_rep="—"))
    print("\n초기값에서 반복 계산한 예측 오차")
    print(summary.iloc[:, 8:].to_string(float_format=lambda x: f"{x:.3e}", na_rep="—"))
    plot_comparison(tests, differences, args.figure)
    print(f"그림: {args.figure.resolve()}")


if __name__ == "__main__":
    main()
