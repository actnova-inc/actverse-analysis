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


def moving_average(data, window_size):
    kernel = np.ones(window_size) / window_size
    values = np.asarray(data, dtype=float)
    if np.isfinite(values).all():
        return np.convolve(data, kernel, mode="same")
    # 빈칸(NaN)이 있으면 창 안의 빈칸 아닌 값만 평균하고, 빈칸 자리는 빈칸으로 둔다(그래프가 그 구간을 끊어 그린다).
    finite = np.isfinite(values)
    sums = np.convolve(np.where(finite, values, 0.0), np.ones(window_size), mode="same")
    counts = np.convolve(finite.astype(float), np.ones(window_size), mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        averaged = sums / counts
    averaged[~finite] = np.nan
    return averaged
