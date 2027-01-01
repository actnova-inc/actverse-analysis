import numpy as np


def vector_to_degree(vector):
    return np.degrees(np.arctan2(vector[1], vector[0]))


def correct_angle(current_angle, previous_angle):
    while abs(current_angle - previous_angle) > 180:
        if current_angle - previous_angle > 180:  # np.pi
            current_angle -= 360  # 2 * np.pi
        else:  # -np.pi
            current_angle += 360  # * np.pi
    return current_angle


def wrap_angle_180(angle: float) -> float:
    """Wrap angle to [-180, 180] range"""
    return ((angle + 180) % 360) - 180


def _convolve_centered(values, kernel):
    # np.convolve(mode="same") 는 데이터가 창보다 짧으면 창 길이만큼 돌려주고 가운데도 어긋난다.
    # full 에서 같은 자리를 데이터 길이만큼 잘라 늘 창 [i-k//2, i+(k-1)//2] 의 합이 되게 한다(k=25 면 [i-12, i+12]).
    # 데이터가 창 이상이면 mode="same" 과 비트까지 같다. 창이 홀수(노트북은 25)면 웹 그래프 smooth 와 같은 창이다.
    offset = (len(kernel) - 1) // 2
    return np.convolve(values, kernel, mode="full")[offset : offset + len(values)]


def moving_average(data, window_size):
    kernel = np.ones(window_size) / window_size
    values = np.asarray(data, dtype=float)
    if np.isfinite(values).all():
        return _convolve_centered(values, kernel)
    # 빈칸(NaN)이 있으면 창 안의 빈칸 아닌 값만 평균하고, 빈칸 자리는 빈칸으로 둔다(그래프가 그 구간을 끊어 그린다).
    finite = np.isfinite(values)
    sums = _convolve_centered(np.where(finite, values, 0.0), np.ones(window_size))
    counts = _convolve_centered(finite.astype(float), np.ones(window_size))
    with np.errstate(invalid="ignore", divide="ignore"):
        averaged = sums / counts
    averaged[~finite] = np.nan
    return averaged
