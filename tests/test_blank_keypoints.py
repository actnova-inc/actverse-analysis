"""빈칸 관절(null) 처리 시험.

관절 있음을 켠 Actverse 결과는 보이지 않는 관절을 null 로 쓴다(JSON null → Python None).
- 빈칸은 NaN 으로 읽고(object 배열 금지), 지표 계산이 끝까지 돈다.
- 이웃 프레임이 필요한 값(이동 거리·속력·각도 변화·각속도)은 두 프레임 중 하나라도 빈칸이면 NaN 이다.
- 누적값과 평균 속력은 빈칸을 뺀 값이다(평균 속력의 시간도 빈칸 구간을 뺀다).
- 몸 중앙의 몸 각도처럼 여러 관절(양 귀·몸 중앙)을 쓰는 값은 그중 하나라도 빈칸이면 NaN 이다.
- 빈칸이 없는 결과와 옛 (0,0) 표기는 지금과 같은 값이다.
실행: python -m pytest tests/test_blank_keypoints.py
"""
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from actverse.analysis import count_blank_frames, measure_physical_metrics  # noqa: E402
from actverse.entity import Mouse  # noqa: E402
from actverse.entity.mouse import BODY_PART_INDEX  # noqa: E402
from actverse.utils import moving_average  # noqa: E402

W, H = 640, 480
BODY_PARTS = list(BODY_PART_INDEX.keys())


def pose(x, y):
    """관절 11개, 몸 중앙(10)이 (x, y), 다른 관절은 조금씩 떨어진 정규 좌표."""
    points = [[x + 0.01 * (j - 5), y + 0.005 * j] for j in range(11)]
    points[10] = [x, y]
    return points


def prediction(frames, fps=10.0):
    """frames = 프레임마다 관절 목록(없으면 None = 그 프레임은 쥐 없음)."""
    results = []
    for f, keypoints in enumerate(frames):
        if keypoints is None:
            results.append({"ids": [], "boxes": [], "boxes_score": [], "keypoints": [], "keypoints_score": [],
                            "smoothed_keypoints": [], "timestamp": f / fps})
        else:
            results.append({"ids": [1], "boxes": [[0.5, 0.5, 0.2, 0.2]], "boxes_score": [0.9], "keypoints": [keypoints],
                            "keypoints_score": [[0.95] * 11], "smoothed_keypoints": [keypoints], "timestamp": f / fps})
    return {"metadata": {"origin_width": W, "origin_height": H}, "results": results}


def blank(points, *joints):
    out = [list(p) for p in points]
    for j in joints:
        out[j] = [None, None]
    return out


def test_빈칸은_NaN_float_로_읽고_빈칸이_없으면_배열이_그대로다():
    plain = pose(0.5, 0.5)
    m = Mouse(1, [0.5, 0.5, 0.2, 0.2], 0.9, plain, [0.9] * 11, 0.0, origin_shape=(H, W), normalized=True)
    assert m.keypoints.dtype == np.array(plain).dtype
    with_blank = Mouse(1, [0.5, 0.5, 0.2, 0.2], 0.9, blank(plain, 9), [0.9] * 11, 0.0, origin_shape=(H, W), normalized=True)
    assert with_blank.keypoints.dtype == np.float64
    assert np.isnan(with_blank.tail_tip).all() and np.isfinite(with_blank.nose).all()
    assert np.isnan(with_blank.get_keypoint("tail tip")).all()
    # 옛 (0,0) 표기는 빈칸이 아니다(바꾸지 않는다)
    old = Mouse(1, [0.5, 0.5, 0.2, 0.2], 0.9, [[0, 0]] * 11, [0.9] * 11, 0.0, origin_shape=(H, W), normalized=True)
    assert np.array_equal(old.tail_tip, [0, 0])


def test_모든_부위가_빈칸이_있어도_끝까지_돌고_이웃_값은_양쪽이_있어야_한다():
    frames = [pose(0.3 + 0.01 * f, 0.4) for f in range(8)]
    frames[3] = blank(frames[3], 9, 1)  # 꼬리 끝·왼쪽 귀 빈칸
    frames[5] = None  # 쥐 없는 프레임(지금처럼 건너뜀)
    metrics, ids = measure_physical_metrics(prediction(frames), BODY_PARTS)
    assert ids == [1]
    tail = metrics[1]["tail tip"]
    # 관측 프레임 0,1,2,3,4,6,7 → 3번째 관측(프레임 3)이 빈칸
    assert np.isnan(tail["position"][3]).all() and np.isfinite(tail["position"][2]).all()
    assert math.isnan(tail["distance_change"][3]) and math.isnan(tail["distance_change"][4])  # 3(빈칸)·4(이전이 빈칸)
    assert math.isnan(tail["speed"][3]) and math.isnan(tail["speed"][4])
    assert all(np.isfinite(tail["cumulative_distance_change"]))
    finite = [d for d in tail["distance_change"] if np.isfinite(d)]
    assert tail["cumulative_distance_change"][-1] == pytest.approx(sum(finite))
    # 평균 속력 = 빈칸 뺀 거리 / 빈칸 뺀 시간
    blank_time = (tail["timestamp"][3] - tail["timestamp"][2]) + (tail["timestamp"][4] - tail["timestamp"][3])
    elapsed = tail["timestamp"][-1] - tail["timestamp"][0] - blank_time
    assert tail["average_speed"][-1] == pytest.approx(tail["cumulative_distance_change"][-1] / elapsed)
    # 꼬리 끝이 빈칸이 아닌 부위는 영향 없음
    nose = metrics[1]["nose"]
    assert all(np.isfinite(nose["distance_change"]))
    # 몸 각도: 왼쪽 귀가 빈칸인 프레임은 각도·각도 변화·각속도가 NaN, 누적 각도 변화는 빈칸을 뺀다
    center = metrics[1]["body center"]
    assert np.isfinite(center["position"][3]).all()  # 몸 중앙 자체는 있음
    assert math.isnan(center["angle"][3])
    assert math.isnan(center["angle_change"][3]) and math.isnan(center["angle_change"][4])
    assert math.isnan(center["angular_speed"][3]) and math.isnan(center["angular_speed"][4])
    assert all(np.isfinite(center["cumulative_angle_change"]))
    assert count_blank_frames(tail["position"]) == (1, 7)
    assert count_blank_frames(center["position"]) == (0, 7)
    assert count_blank_frames(center["angle"]) == (1, 7)


def test_첫_프레임이_빈칸이어도_돈다():
    frames = [blank(pose(0.3, 0.4), *range(11))] + [pose(0.3 + 0.01 * f, 0.4) for f in range(1, 5)]
    metrics, _ = measure_physical_metrics(prediction(frames), BODY_PARTS)
    for part in BODY_PARTS:
        m = metrics[1][part]
        assert np.isnan(m["position"][0]).all() and math.isnan(m["distance_change"][1])
        assert np.isfinite(m["distance_change"][2]) and np.isfinite(m["average_speed"][-1])


def test_빈칸이_없으면_누적과_평균이_지금_식과_같다():
    frames = [pose(0.3 + 0.013 * f, 0.4 + 0.007 * f * f / 10) for f in range(12)]
    frames[6] = [[0, 0]] * 11  # 옛 (0,0) 표기 그대로
    metrics, _ = measure_physical_metrics(prediction(frames, fps=29.97), BODY_PARTS)
    for part in BODY_PARTS:
        m = metrics[1][part]
        assert "blank_duration" not in m
        positions = np.array(m["position"])
        steps = [np.linalg.norm(positions[i] - positions[i - 1]) for i in range(1, len(positions))]
        cumulative = [0]
        for s in steps:
            cumulative.append(cumulative[-1] + s)
        assert m["cumulative_distance_change"] == cumulative
        assert m["average_speed"][-1] == cumulative[-1] / max(1e-9, m["timestamp"][-1] - m["timestamp"][0])


def test_이동평균은_빈칸이_없으면_그대로_있으면_빈칸을_뺀다():
    data = list(np.linspace(0, 10, 40))
    assert np.array_equal(moving_average(data, 5), np.convolve(data, np.ones(5) / 5, mode="same"))
    with_nan = list(data)
    with_nan[10] = float("nan")
    out = moving_average(with_nan, 5)
    assert math.isnan(out[10]) and np.isfinite(np.delete(out, 10)).all()
    assert out[11] == pytest.approx(np.mean([data[9], data[11], data[12], data[13]]))


def test_늘_빈칸인_부위는_누적이_0이고_평균_속력은_빈칸이다():
    frames = [blank(pose(0.3 + 0.01 * f, 0.4), 7, 8, 9) for f in range(6)]
    metrics, _ = measure_physical_metrics(prediction(frames), BODY_PARTS)
    tail = metrics[1]["tail tip"]
    assert tail["cumulative_distance_change"][-1] == 0
    assert all(math.isnan(v) for v in tail["average_speed"][1:])
    assert count_blank_frames(tail["position"]) == (6, 6)
    assert all(np.isfinite(metrics[1]["nose"]["average_speed"]))
