from typing import List, TypedDict

import numpy as np

from actverse.entity import Animal, BodyPart, Mouse
from actverse.utils.math import vector_to_degree, wrap_angle_180


class Metadata(TypedDict):
    origin_width: int
    origin_height: int


class PoseResult(TypedDict):
    ids: List[str]
    boxes: List[np.ndarray]
    boxes_score: List[float]
    keypoints: List[np.ndarray]
    smoothed_keypoints: List[np.ndarray]
    keypoints_score: List[np.ndarray]
    timestamp: float


class Prediction(TypedDict):
    metadata: Metadata
    results: List[PoseResult]


class Metric(TypedDict):
    position: list[np.ndarray]
    distance_change: list[float]
    cumulative_distance_change: list[float]
    speed: list[float]
    average_speed: list[float]
    angle: list[float]
    angle_change: list[float]
    cumulative_angle_change: list[float]
    angular_speed: list[float]
    timestamp: list[float]
    # blank_duration: float — 빈칸 관절이 있었던 부위에만 생긴다(평균 속력에서 뺀 빈칸 구간 시간, 초)


def create_metric(animal: Animal, body_part: str) -> Metric:
    """Create initial metric entry for a body part at the first detection timestamp."""
    metric: Metric = {}
    metric["timestamp"] = [animal.timestamp]
    metric["position"] = [animal.get_keypoint(body_part)]
    metric["distance_change"] = [0]
    metric["cumulative_distance_change"] = [0]
    metric["speed"] = [0]
    metric["average_speed"] = [0]
    if body_part == "body center":
        metric["angle"] = [wrap_angle_180(calc_body_angle(animal))]
        metric["angle_change"] = [0]
        metric["cumulative_angle_change"] = [0]
        metric["angular_speed"] = [0]
    return metric


def _without_blank(value: float) -> float:
    """합계에 더할 값. 빈칸(NaN)이면 0 이라 합계는 빈칸을 뺀 값이 된다."""
    return value if np.isfinite(value) else 0.0


def update_metric(metric: Metric, animal: Animal, previous: Animal, body_part: str):
    """Append metric values using delta between current and previous observations.

    빈칸 관절(NaN)이 있는 결과: 이웃 프레임이 필요한 값(이동 거리·속력·각도 변화·각속도)은 두 프레임 중 하나라도
    빈칸이면 NaN 이고, 누적값과 평균 속력은 빈칸을 뺀 값이다(평균 속력의 시간도 빈칸 구간을 뺀다).
    """
    current_position = animal.get_keypoint(body_part)
    previous_position = previous.get_keypoint(body_part)
    distance_change = np.linalg.norm(current_position - previous_position)
    cumulative_distance_change = metric["cumulative_distance_change"][-1] + _without_blank(
        distance_change
    )
    dt = animal.timestamp - previous.timestamp
    speed = distance_change / dt
    if not np.isfinite(distance_change):
        metric["blank_duration"] = metric.get("blank_duration", 0.0) + dt
    first_ts = metric["timestamp"][0]
    if "blank_duration" not in metric:
        elapsed_since_first_detection = max(1e-9, animal.timestamp - first_ts)
        average_speed = cumulative_distance_change / elapsed_since_first_detection
    else:
        # 빈칸 구간을 뺀 시간. 그런 시간이 아직 없으면(처음부터 빈칸) 평균 속력도 빈칸이다.
        observed = animal.timestamp - first_ts - metric["blank_duration"]
        average_speed = cumulative_distance_change / observed if observed > 1e-9 else float("nan")

    metric["timestamp"].append(animal.timestamp)
    metric["position"].append(current_position)
    metric["distance_change"].append(distance_change)
    metric["cumulative_distance_change"].append(cumulative_distance_change)
    metric["speed"].append(speed)
    metric["average_speed"].append(average_speed)

    if body_part == "body center":
        raw_angle = calc_body_angle(animal)
        angle = wrap_angle_180(raw_angle)
        prev_angle = metric["angle"][-1]
        dt = animal.timestamp - previous.timestamp
        angular_speed = calc_angular_speed(angle, prev_angle, dt)
        angle_change = ((angle - prev_angle + 180) % 360) - 180
        cumulative_angle_change = metric["cumulative_angle_change"][-1] + _without_blank(
            angle_change
        )

        metric["angle"].append(angle)
        metric["angle_change"].append(angle_change)
        metric["cumulative_angle_change"].append(cumulative_angle_change)
        metric["angular_speed"].append(angular_speed)


def _build_video_mice_map(
    prediction: Prediction, image_height: int, image_width: int
) -> list[dict[str, Mouse]]:
    """Transform raw pose results into a list of frame-wise maps: id -> Mouse."""
    video_mice_map: list[dict[str, Mouse]] = []
    for pose_result in prediction["results"]:
        mice_map: dict[str, Mouse] = {}
        for index, animal_id in enumerate(pose_result["ids"]):
            boxes = pose_result.get("boxes", []) or []
            boxes_score = pose_result.get("boxes_score", []) or []
            keypoints_score = pose_result.get("keypoints_score", []) or []

            smoothed = pose_result.get("smoothed_keypoints", None)
            raw = pose_result.get("keypoints", None)

            keypoints = None
            if isinstance(smoothed, list) and index < len(smoothed):
                keypoints = smoothed[index]
            elif isinstance(raw, list) and index < len(raw):
                keypoints = raw[index]

            if (
                index >= len(boxes)
                or index >= len(boxes_score)
                or index >= len(keypoints_score)
                or keypoints is None
            ):
                continue

            mice_map[animal_id] = Mouse(
                id=int(animal_id),
                bbox=boxes[index],
                bbox_score=boxes_score[index],
                keypoints=keypoints,
                keypoints_score=keypoints_score[index],
                timestamp=pose_result["timestamp"],
                origin_shape=(image_height, image_width),
                normalized=True,
            )
        video_mice_map.append(mice_map)
    return video_mice_map


def _ensure_metrics_initialized_for_id(
    metrics: dict[str, dict[str, Metric]],
    animal_id: str,
    current_animal: Mouse,
    body_parts: list[BodyPart],
) -> None:
    """Ensure metric containers exist for an id, initializing on first detection."""
    if animal_id not in metrics:
        metrics[animal_id] = {}
    for body_part in body_parts:
        if body_part not in metrics[animal_id]:
            metrics[animal_id][body_part] = create_metric(current_animal, body_part)


def _accumulate_metrics_from_previous(
    metrics: dict[str, dict[str, Metric]],
    animal_id: str,
    current_animal: Mouse,
    previous_animal: Mouse,
    body_parts: list[BodyPart],
) -> None:
    """Accumulate metric values using the last seen observation for the same id."""
    for body_part in body_parts:
        metric: Metric = metrics[animal_id][body_part]
        update_metric(metric, current_animal, previous_animal, body_part)


def measure_physical_metrics(
    prediction: Prediction, body_parts: list[BodyPart]
) -> list[dict[str, dict[str, Metric]]]:
    """Compute per-id physical metrics, bridging re-appearances without interpolation.

    - Positions/angles are recorded only at observed timestamps.
    - Speed/angular speed use delta and dt across gaps when an id re-appears.
    """
    animal_ids = set()
    metadata = prediction["metadata"]
    image_width = metadata["origin_width"]
    image_height = metadata["origin_height"]
    video_mice_map = _build_video_mice_map(prediction, image_height, image_width)
    # collect unique ids
    for frame_map in video_mice_map:
        for animal_id in frame_map:
            animal_ids.add(animal_id)

    metrics: dict[str, dict[str, Metric]] = {}
    last_seen: dict[str, Mouse] = {}
    for mice_map in video_mice_map:
        for animal_id, current_animal in mice_map.items():
            if animal_id not in last_seen:
                _ensure_metrics_initialized_for_id(
                    metrics, animal_id, current_animal, body_parts
                )
            else:
                previous_animal = last_seen[animal_id]
                _accumulate_metrics_from_previous(
                    metrics, animal_id, current_animal, previous_animal, body_parts
                )
            last_seen[animal_id] = current_animal
    try:  # ACT-5939: 입력 형상·부위·개체 수 요약만 남긴다 (좌표는 보내지 않음)
        from actverse.telemetry import record_call

        record_call(
            "measure_physical_metrics",
            body_parts=[str(b) for b in body_parts],
            n_frames=len(prediction.get("results", [])),
            n_ids=len(animal_ids),
            image_size=[image_width, image_height],
        )
    except Exception:
        pass
    return metrics, sorted(list(animal_ids))


def count_blank_frames(values) -> tuple[int, int]:
    """(빈칸 프레임 수, 전체 프레임 수). values 는 한 부위의 position 목록(프레임마다 (x, y))이나 angle 목록이다.

    빈칸 = 그 프레임에서 값이 NaN(관절 있음을 켠 결과의 보이지 않는 관절). 옛 (0,0) 표기는 빈칸으로 세지 않는다.
    """
    array = np.asarray(values, dtype=float)
    blank = ~np.isfinite(array.reshape(len(array), -1)).all(axis=1) if len(array) else np.zeros(0, bool)
    return int(blank.sum()), len(array)


def calc_angular_speed(current_angle, previous_angle, time_interval):
    """Compute angular velocity with wrap-around handling at +/-180 degrees.

    차이를 [-180, 180) 로 맞춘다. 정확히 +180 이면 -180 으로 보아 웹 그래프(wrapDegrees)와 같게 한다.
    """
    if current_angle - previous_angle >= 180:  # np.pi
        previous_angle += 360  # 2 * np.pi
    elif current_angle - previous_angle < -180:  # -np.pi:
        previous_angle -= 360  # 2 * np.pi
    return (current_angle - previous_angle) / time_interval


def calc_body_angle(animal: Animal):
    """동물의 몸체의 각도, 동물이 정우측을 바라보는 경우 0도이며 시계방향으로 회전할수록 각도가 증가"""
    body_vector = animal.neck - animal.centre
    angle = vector_to_degree(body_vector)
    return angle
