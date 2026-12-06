"""Estimacao de pose por recorte ampliado e analise cinematica do gesto do passe."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np

from .config import (
    LOWER_BODY_KEYPOINTS,
    POSE_CONF_THRESH,
    POSE_CROP_PAD,
    POSE_IMG_SIZE,
)
from .geometry import bbox_center, compute_angle, distance


@dataclass
class PlayerPose:
    """Pose dos membros inferiores de um jogador em um quadro."""

    frame: int
    player_id: int
    keypoints: Dict[int, Tuple[float, float]]
    confidences: Dict[int, float]
    hidden_joints: List[int]
    left_knee_angle: Optional[float]
    right_knee_angle: Optional[float]


@dataclass
class KickGestureSummary:
    """Resumo cinematico do gesto de passe em torno do chute."""

    passer_id: int
    kicking_leg: str  # "esquerda" ou "direita"
    prep_frame: Optional[int]
    kick_frame: Optional[int]
    follow_frame: Optional[int]
    ankle_ball_distances: Dict[int, float] = field(default_factory=dict)
    ankle_speeds: Dict[int, float] = field(default_factory=dict)
    knee_angles: Dict[int, Optional[float]] = field(default_factory=dict)
    poses_by_frame: Dict[int, PlayerPose] = field(default_factory=dict)


def estimate_player_pose_in_crop(
    pose_model: object,
    frame_original: np.ndarray,
    frame_idx: int,
    player_id: int,
    player_box: List[float],
    device: object = "cpu",
    conf_thresh: float = POSE_CONF_THRESH,
) -> Optional[PlayerPose]:
    """
    Executa YOLO Pose em um recorte ampliado ao redor do jogador para maximizar
    a nitidez de quadril, joelho e tornozelo em camera aberta.
    """
    h, w = frame_original.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in player_box]
    cx1 = max(0, x1 - POSE_CROP_PAD)
    cy1 = max(0, y1 - POSE_CROP_PAD)
    cx2 = min(w, x2 + POSE_CROP_PAD)
    cy2 = min(h, y2 + POSE_CROP_PAD)
    if cx2 <= cx1 or cy2 <= cy1:
        return None

    crop = frame_original[cy1:cy2, cx1:cx2]
    result = pose_model.predict(
        crop,
        imgsz=POSE_IMG_SIZE,
        conf=0.15,
        device=device,
        verbose=False,
    )[0]

    if result.keypoints is None or len(result.keypoints.xy) == 0:
        return PlayerPose(
            frame=frame_idx,
            player_id=player_id,
            keypoints={},
            confidences={idx: 0.0 for idx in LOWER_BODY_KEYPOINTS},
            hidden_joints=list(LOWER_BODY_KEYPOINTS.keys()),
            left_knee_angle=None,
            right_knee_angle=None,
        )

    all_xy = result.keypoints.xy.cpu().numpy()
    all_conf = result.keypoints.conf.cpu().numpy() if result.keypoints.conf is not None else None
    target_cx, target_cy = bbox_center(player_box)

    # Seleciona a pessoa do recorte mais alinhada com o centro da caixa do jogador-alvo
    best_idx = 0
    if len(all_xy) > 1 and result.boxes is not None and len(result.boxes.xyxy) == len(all_xy):
        det_boxes = result.boxes.xyxy.cpu().numpy()
        best_dist = float("inf")
        for idx, dbox in enumerate(det_boxes):
            dcx, dcy = bbox_center((dbox[0] + cx1, dbox[1] + cy1, dbox[2] + cx1, dbox[3] + cy1))
            d = distance((dcx, dcy), (target_cx, target_cy))
            if d < best_dist:
                best_dist = d
                best_idx = idx

    person_xy = all_xy[best_idx]
    person_conf = all_conf[best_idx] if all_conf is not None else np.ones(len(person_xy))

    keypoints: Dict[int, Tuple[float, float]] = {}
    confidences: Dict[int, float] = {}
    hidden_joints: List[int] = []

    for j_idx in LOWER_BODY_KEYPOINTS:
        px = float(person_xy[j_idx][0]) + cx1
        py = float(person_xy[j_idx][1]) + cy1
        j_conf = float(person_conf[j_idx])
        confidences[j_idx] = j_conf
        keypoints[j_idx] = (px, py)
        if j_conf < conf_thresh or (person_xy[j_idx][0] <= 1.0 and person_xy[j_idx][1] <= 1.0):
            hidden_joints.append(j_idx)

    left_angle = None
    if all(j not in hidden_joints for j in (11, 13, 15)):
        left_angle = compute_angle(keypoints[11], keypoints[13], keypoints[15])

    right_angle = None
    if all(j not in hidden_joints for j in (12, 14, 16)):
        right_angle = compute_angle(keypoints[12], keypoints[14], keypoints[16])

    return PlayerPose(
        frame=frame_idx,
        player_id=player_id,
        keypoints=keypoints,
        confidences=confidences,
        hidden_joints=hidden_joints,
        left_knee_angle=left_angle,
        right_knee_angle=right_angle,
    )


def analyze_kick_gesture(
    passer_id: int,
    poses_by_frame: Dict[int, PlayerPose],
    ball_by_frame: Dict[int, object],
    release_frame: int,
    available_frames: List[int],
) -> KickGestureSummary:
    """
    Identifica a perna do chute, calcula metricas cinematicas (distancia tornozelo-bola,
    velocidade do tornozelo e angulo do joelho) e marca os tres momentos:
    PREPARACAO, CHUTE e FINALIZACAO.
    """
    left_dists = []
    right_dists = []
    for f, pose in poses_by_frame.items():
        b = ball_by_frame.get(f)
        if b is None or b.x is None or b.y is None:
            continue
        if 15 not in pose.hidden_joints:
            left_dists.append(distance(pose.keypoints[15], (b.x, b.y)))
        if 16 not in pose.hidden_joints:
            right_dists.append(distance(pose.keypoints[16], (b.x, b.y)))

    left_min = min(left_dists) if left_dists else float("inf")
    right_min = min(right_dists) if right_dists else float("inf")
    kicking_leg = "esquerda" if left_min <= right_min else "direita"
    ankle_idx = 15 if kicking_leg == "esquerda" else 16

    ankle_ball_distances: Dict[int, float] = {}
    knee_angles: Dict[int, Optional[float]] = {}
    ankle_positions: Dict[int, Tuple[float, float]] = {}

    for f in sorted(poses_by_frame):
        pose = poses_by_frame[f]
        knee_angles[f] = pose.left_knee_angle if kicking_leg == "esquerda" else pose.right_knee_angle
        if ankle_idx not in pose.hidden_joints:
            ankle_positions[f] = pose.keypoints[ankle_idx]
            b = ball_by_frame.get(f)
            if b is not None and b.x is not None and b.y is not None:
                ankle_ball_distances[f] = round(distance(pose.keypoints[ankle_idx], (b.x, b.y)), 2)

    ankle_speeds: Dict[int, float] = {}
    sorted_ankle_frames = sorted(ankle_positions)
    for i in range(1, len(sorted_ankle_frames)):
        f0, f1 = sorted_ankle_frames[i - 1], sorted_ankle_frames[i]
        dt = max(1, f1 - f0)
        ankle_speeds[f1] = round(distance(ankle_positions[f0], ankle_positions[f1]) / dt, 2)

    min_f = min(available_frames)
    max_f = max(available_frames)
    kick_frame = max(min_f, min(max_f, release_frame))

    # Preparacao: quadro de recuo/flexao logo antes do chute (entre -6 e -2 quadros)
    prep_candidates = [f for f in range(max(min_f, kick_frame - 6), max(min_f, kick_frame - 1))]
    prep_frame = max(min_f, kick_frame - 4)
    valid_prep_angles = [(knee_angles[f], f) for f in prep_candidates if knee_angles.get(f) is not None]
    if valid_prep_angles:
        prep_frame = min(valid_prep_angles)[1]
    elif prep_candidates:
        prep_frame = prep_candidates[len(prep_candidates) // 2]

    # Finalizacao: extensao da perna apos o afastamento da bola (entre +3 e +7 quadros)
    follow_candidates = [f for f in range(min(max_f, kick_frame + 3), min(max_f, kick_frame + 8))]
    follow_frame = min(max_f, kick_frame + 4)
    valid_follow_angles = [(knee_angles[f], f) for f in follow_candidates if knee_angles.get(f) is not None]
    if valid_follow_angles:
        follow_frame = max(valid_follow_angles)[1]
    elif follow_candidates:
        follow_frame = follow_candidates[len(follow_candidates) // 2]

    return KickGestureSummary(
        passer_id=passer_id,
        kicking_leg=kicking_leg,
        prep_frame=prep_frame,
        kick_frame=kick_frame,
        follow_frame=follow_frame,
        ankle_ball_distances=ankle_ball_distances,
        ankle_speeds=ankle_speeds,
        knee_angles=knee_angles,
        poses_by_frame=poses_by_frame,
    )
