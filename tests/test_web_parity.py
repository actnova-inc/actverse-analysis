"""웹 그래프(actverse web analysisGraph)와 같은 숫자를 내는지 보는 시험.

- 이동평균은 데이터가 창(25)보다 짧아도 길이가 데이터 길이이고, 값은 창 [i-12, i+12] 합 ÷ 25 다(웹 smooth 와 같음).
- 데이터가 창 이상이면 옛 np.convolve(mode="same") 와 비트까지 같다(이미 나간 노트북의 긴 영상 값은 그대로).
- 각도 차이가 정확히 +180 이면 -180 으로 본다(웹 wrapDegrees 의 [-180, 180)).
- 쥐가 검출되지 않으면 그래프 셀 전에 안내 문구로 멈춘다(새 노트북부터).
실행: python -m pytest tests/test_web_parity.py
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from actverse._template_hashes import TEMPLATE_CELL_HASHES  # noqa: E402
from actverse.analysis import calc_angular_speed  # noqa: E402
from actverse.telemetry import normalize_source  # noqa: E402
from actverse.utils import moving_average  # noqa: E402

WINDOW = 25


def centered_window_average(values, window):
    """웹 smooth 의 정의를 그대로 옮긴 기대값: 창 [i-half, i+half] 안의 값 합 ÷ 창 크기(빈칸이 있으면 빈칸 아닌 값 수)."""
    half = window // 2
    finite = [v for v in values if math.isfinite(v)]
    has_blank = len(finite) != len(values)
    out = []
    for i, v in enumerate(values):
        inside = [values[j] for j in range(max(0, i - half), min(len(values), i + half + 1)) if math.isfinite(values[j])]
        out.append(float("nan") if not math.isfinite(v) else sum(inside) / (len(inside) if has_blank else window))
    return out


@pytest.mark.parametrize("n", [1, 5, 10, 24])
def test_창보다_짧은_영상도_길이가_같고_가운데_창_평균이다(n):
    values = list(np.random.default_rng(n).normal(size=n) * 30)
    out = moving_average(values, WINDOW)
    assert len(out) == n
    assert np.allclose(out, centered_window_average(values, WINDOW), rtol=1e-12, atol=1e-12)


def test_웹_시험과_같은_짧은_영상_기대값():
    # 웹 metrics.test.ts 의 속력 [0, 10, 0, 20, 10] 을 창 25 로 평활한 값과 같아야 한다.
    assert np.allclose(moving_average([0, 10, 0, 20, 10], WINDOW), [1.6] * 5, rtol=0, atol=1e-12)


@pytest.mark.parametrize("window", [3, 4, 24, 25])
@pytest.mark.parametrize("n", [25, 26, 100, 3000])
def test_창_이상_길이는_옛_same_과_비트까지_같다(window, n):
    if n < window:
        pytest.skip("창보다 짧음")
    values = np.random.default_rng(window * 10000 + n).normal(size=n) * 50
    assert np.array_equal(moving_average(values, window), np.convolve(values, np.ones(window) / window, mode="same"))


def old_blank_moving_average(values, window):
    """고치기 전 빈칸 갈래 식 그대로(np.convolve mode="same")."""
    finite = np.isfinite(values)
    sums = np.convolve(np.where(finite, values, 0.0), np.ones(window), mode="same")
    counts = np.convolve(finite.astype(float), np.ones(window), mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        averaged = sums / counts
    averaged[~finite] = np.nan
    return averaged


@pytest.mark.parametrize("window", [3, 4, 24, 25])
@pytest.mark.parametrize("n", [25, 26, 100, 3000])
def test_빈칸이_섞인_창_이상_길이도_옛_same_과_비트까지_같다(window, n):
    if n < window:
        pytest.skip("창보다 짧음")
    rng = np.random.default_rng(window * 20000 + n)
    values = rng.normal(size=n) * 50
    values[rng.random(n) < 0.2] = np.nan
    values[0] = np.nan  # 빈칸 갈래를 반드시 타게 한다
    assert np.array_equal(moving_average(values, window), old_blank_moving_average(values, window), equal_nan=True)


@pytest.mark.parametrize("n", [10, 24, 60])
def test_빈칸이_있는_짧은_영상도_멈추지_않고_빈칸을_뺀다(n):
    values = list(np.random.default_rng(n + 7).normal(size=n) * 30)
    values[n // 2] = float("nan")
    out = moving_average(values, WINDOW)
    assert len(out) == n and math.isnan(out[n // 2])
    assert np.allclose(out, centered_window_average(values, WINDOW), rtol=1e-12, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize(
    "current, previous, expected",
    [(90.0, -90.0, -180.0), (-90.0, 90.0, -180.0), (100.0, -90.0, -170.0), (-100.0, 90.0, 170.0), (10.0, 0.0, 10.0)],
)
def test_각속도는_차이를_마이너스180_이상_180_미만으로_맞춘다(current, previous, expected):
    assert calc_angular_speed(current, previous, 0.5) == expected / 0.5


@pytest.mark.parametrize("lang", ["ko", "en"])
def test_쥐가_없으면_그래프_셀_전에_안내로_멈춘다(lang):
    notebook = json.loads((REPO_ROOT / "bin" / lang / "custom_analysis.ipynb").read_text(encoding="utf-8"))
    sources = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    metrics_cell = next(i for i, s in enumerate(sources) if "measure_physical_metrics(prediction" in s)
    guard = sources[metrics_cell + 1]
    assert guard.startswith("assert ids, ") and "$" not in guard
    first_graph_cell = next(i for i, s in enumerate(sources) if "mouse_id = ids[0]" in s)
    assert metrics_cell + 1 < first_graph_cell
    # 새 셀도 텔레메트리 셀 지문에 들어 있어야 '원본 셀'로 분류된다.
    assert hashlib.sha256(normalize_source(guard).encode("utf-8")).hexdigest() in TEMPLATE_CELL_HASHES
