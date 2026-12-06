"""Logica de identificacao do passe combinando trajetoria da bola, rastreamento e pose."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .ball_tracker import BallFrameState
from .config import (
    PASS_MIN_BALL_SPEED,
    PASS_MIN_DISTANCE_PX,
    PASS_MIN_FLIGHT_FRAMES,
)
from .geometry import bbox_center, bbox_foot_point, distance


@dataclass
class PassDetectionResult:
    """Resultado completo da identificacao de um passe no trecho."""

    passer_id: Optional[int]
    receiver_id: Optional[int]
    release_frame: Optional[int]
    reception_frame: Optional[int]
    duration_seconds: Optional[float]
    status: str  # "CONCLUIDO" ou "INCONCLUSIVO"
    reason: str
    ball_speeds: Dict[int, float]
    passer_distances: Dict[int, float]
    receiver_distances: Dict[int, float]


def _player_anchor_and_radius(box: List[float]) -> Tuple[Tuple[float, float], float]:
    """Retorna o ponto de referencia dos pes e o raio proporcional de posse/contato."""
    foot = bbox_foot_point(box)
    center = bbox_center(box)
    # Usa ponto intermediario entre centro inferior e centro para tolerar perspectiva
    anchor = (foot[0], 0.72 * foot[1] + 0.28 * center[1])
    height = max(20.0, box[3] - box[1])
    radius = max(48.0, min(85.0, 0.72 * height))
    return anchor, radius


def _compute_ball_speeds(ball_by_frame: Dict[int, BallFrameState]) -> Dict[int, float]:
    """Calcula a velocidade suavizada da bola (px/quadro) usando janela centrada."""
    frames = sorted(ball_by_frame)
    valid = {
        f: (ball_by_frame[f].x, ball_by_frame[f].y)
        for f in frames
        if ball_by_frame[f].x is not None and ball_by_frame[f].y is not None
    }
    speeds: Dict[int, float] = {}
    valid_frames = sorted(valid)
    for idx, f in enumerate(valid_frames):
        f_prev = valid_frames[max(0, idx - 1)]
        f_next = valid_frames[min(len(valid_frames) - 1, idx + 1)]
        dt = f_next - f_prev
        if dt > 0:
            speeds[f] = distance(valid[f_prev], valid[f_next]) / float(dt)
        else:
            speeds[f] = 0.0
    return speeds


def _best_foot_distance(
    frame_idx: int,
    player_id: int,
    player_box: List[float],
    ball_pos: Tuple[float, float],
    poses_by_frame: Optional[Dict[int, Dict[int, object]]] = None,
) -> Tuple[float, float]:
    """
    Calcula a menor distancia entre a bola e os pes do jogador (usando tornozelos
    da pose quando confiaveis, ou ancora da caixa delimitadora como fallback).
    """
    anchor, radius = _player_anchor_and_radius(player_box)
    dist = distance(anchor, ball_pos)

    if poses_by_frame and frame_idx in poses_by_frame and player_id in poses_by_frame[frame_idx]:
        pose = poses_by_frame[frame_idx][player_id]
        ankle_dists = [
            distance(pose.keypoints[j], ball_pos)
            for j in (15, 16)
            if j in pose.keypoints and j not in pose.hidden_joints
        ]
        if ankle_dists:
            dist = min(dist, min(ankle_dists))

    return dist, radius


def detect_pass_event(
    ball_by_frame: Dict[int, BallFrameState],
    players_by_frame: Dict[int, Dict[int, List[float]]],
    fps: float,
    poses_by_frame: Optional[Dict[int, Dict[int, object]]] = None,
) -> PassDetectionResult:
    """
    Identifica passador, recebedor, quadro de saida, quadro de recepcao e duracao
    combinando distancia jogador-bola, separacao pos-chute e desaceleracao na recepcao.
    """
    frames = sorted(ball_by_frame)
    valid_ball_frames = [
        f for f in frames if ball_by_frame[f].x is not None and ball_by_frame[f].y is not None
    ]
    ball_speeds = _compute_ball_speeds(ball_by_frame)

    if len(valid_ball_frames) < 8:
        return PassDetectionResult(
            passer_id=None,
            receiver_id=None,
            release_frame=None,
            reception_frame=None,
            duration_seconds=None,
            status="INCONCLUSIVO",
            reason="Deteccoes validas da bola insuficientes no trecho analisado.",
            ball_speeds=ball_speeds,
            passer_distances={},
            receiver_distances={},
        )

    # 1. Buscar candidato a (passador, quadro_saida)
    # Procura o ponto onde um jogador esta proximo da bola e, nos quadros seguintes,
    # a bola ganha velocidade e se afasta consistentemente dele.
    best_release: Optional[Tuple[float, int, int]] = None  # (score, frame, player_id)

    for f in valid_ball_frames[:-PASS_MIN_FLIGHT_FRAMES]:
        b_state = ball_by_frame[f]
        b_pos = (b_state.x, b_state.y)
        players = players_by_frame.get(f, {})
        if not players:
            continue

        # Velocidade futura media nos proximos quadros
        future_frames = [
            ff for ff in range(f + 1, min(frames[-1] + 1, f + 7)) if ff in valid_ball_frames
        ]
        if len(future_frames) < 3:
            continue
        future_speed = float(np.mean([ball_speeds.get(ff, 0.0) for ff in future_frames]))
        if future_speed < PASS_MIN_BALL_SPEED:
            continue

        for pid, pbox in players.items():
            dist_now, radius_now = _best_foot_distance(f, pid, pbox, b_pos, poses_by_frame)
            if dist_now > radius_now:
                continue

            # Verifica afastamento consistente apos o quadro f
            future_dists = []
            for ff in future_frames:
                fb = ball_by_frame[ff]
                fp = players_by_frame.get(ff, {}).get(pid)
                if fp is not None and fb.x is not None and fb.y is not None:
                    d_ff, _ = _best_foot_distance(ff, pid, fp, (fb.x, fb.y), poses_by_frame)
                    future_dists.append(d_ff)

            if len(future_dists) < 3:
                continue

            # A bola deve terminar claramente mais longe do que no quadro de saida
            separation = future_dists[-1] - dist_now
            monotonic_steps = sum(
                1 for i in range(1, len(future_dists)) if future_dists[i] >= future_dists[i - 1] - 2.0
            )
            if separation < 22.0 or monotonic_steps < len(future_dists) - 1:
                continue

            # Verifica se no proximo quadro imediato ela ainda estava colada ou ja saiu;
            # preferimos o ultimo quadro antes da separacao real com boa proximidade.
            score = future_speed * 2.0 + separation * 0.4 - dist_now * 1.2
            if best_release is None or score > best_release[0]:
                best_release = (score, f, pid)

    if best_release is None:
        return PassDetectionResult(
            passer_id=None,
            receiver_id=None,
            release_frame=None,
            reception_frame=None,
            duration_seconds=None,
            status="INCONCLUSIVO",
            reason="Nao foi possivel identificar a saida da bola junto aos pes de um passador.",
            ball_speeds=ball_speeds,
            passer_distances={},
            receiver_distances={},
        )

    _, release_frame, passer_id = best_release

    # Refinamento local da saida: na janela [release_frame - 6, release_frame + 3],
    # encontrar o ponto de menor distancia pe-bola antes da aceleracao e avancar
    # ate o ultimo quadro antes de a bola se afastar continuamente (> min_dist + 5 px).
    window_dists: List[Tuple[int, float]] = []
    for f in range(max(frames[0], release_frame - 6), min(frames[-1], release_frame + 3) + 1):
        if f not in valid_ball_frames or passer_id not in players_by_frame.get(f, {}):
            continue
        fb = ball_by_frame[f]
        d_f, _ = _best_foot_distance(
            f, passer_id, players_by_frame[f][passer_id], (fb.x, fb.y), poses_by_frame
        )
        window_dists.append((f, d_f))

    if window_dists:
        min_idx = min(range(len(window_dists)), key=lambda i: window_dists[i][1])
        min_dist = window_dists[min_idx][1]
        refined_release = window_dists[min_idx][0]
        for i in range(min_idx, len(window_dists) - 1):
            f_curr, d_curr = window_dists[i]
            _, d_next = window_dists[i + 1]
            if d_curr <= min_dist + 6.0 and d_next > d_curr + 2.0:
                refined_release = f_curr
        release_frame = refined_release
    release_ball = (ball_by_frame[release_frame].x, ball_by_frame[release_frame].y)

    # 2. Buscar recepcao e recebedor apos o trajeto do passe
    reception_frame: Optional[int] = None
    receiver_id: Optional[int] = None

    search_start = release_frame + PASS_MIN_FLIGHT_FRAMES
    contact_candidates: List[Tuple[int, int, float, float]] = []  # (frame, pid, dist, speed)

    for f in valid_ball_frames:
        if f < search_start:
            continue
        b_state = ball_by_frame[f]
        b_pos = (b_state.x, b_state.y)
        if distance(release_ball, b_pos) < PASS_MIN_DISTANCE_PX:
            continue

        players = players_by_frame.get(f, {})
        for pid, pbox in players.items():
            if pid == passer_id:
                continue
            dist_p, rad_p = _best_foot_distance(f, pid, pbox, b_pos, poses_by_frame)
            if dist_p <= rad_p * 1.05:
                contact_candidates.append((f, pid, dist_p, ball_speeds.get(f, 0.0)))

    if contact_candidates:
        # Primeiro contato real: pega o primeiro jogador que entra em contato e avalia
        # o instante em que a bola se aproxima dele (ou desacelera junto a ele).
        first_frame, first_pid, _, _ = contact_candidates[0]
        # Refina dentro de uma pequena janela inicial do mesmo recebedor
        same_player_window = [
            c for c in contact_candidates if c[1] == first_pid and c[0] <= first_frame + 10
        ]
        # O primeiro contato ocorre logo quando a distancia entra no limiar ou atinge o minimo inicial
        best_contact = min(same_player_window, key=lambda c: c[2] + 0.8 * c[3])
        # Se o primeiro quadro ja esta bem proximo (< 0.75 * distancia minima + 8), usa primeiro contato
        if same_player_window[0][2] <= best_contact[2] + 10.0:
            reception_frame = same_player_window[0][0]
        else:
            reception_frame = best_contact[0]
        receiver_id = first_pid

    # Calcular series de distancia para passador e recebedor (para diagnostico e graficos)
    passer_distances: Dict[int, float] = {}
    receiver_distances: Dict[int, float] = {}
    for f in valid_ball_frames:
        b_pos = (ball_by_frame[f].x, ball_by_frame[f].y)
        if passer_id in players_by_frame.get(f, {}):
            d_p, _ = _best_foot_distance(f, passer_id, players_by_frame[f][passer_id], b_pos, poses_by_frame)
            passer_distances[f] = round(d_p, 2)
        if receiver_id is not None and receiver_id in players_by_frame.get(f, {}):
            d_r, _ = _best_foot_distance(f, receiver_id, players_by_frame[f][receiver_id], b_pos, poses_by_frame)
            receiver_distances[f] = round(d_r, 2)

    if reception_frame is None or receiver_id is None:
        lost_after = sum(1 for f in frames if f >= search_start and ball_by_frame[f].status == "perdida")
        motivo = (
            f"Bola perdida por {lost_after} quadros apos a saida; recepcao nao confirmada."
            if lost_after > 0
            else "Nenhum jogador recebedor atingiu raio de contato apos a trajetoria da bola."
        )
        return PassDetectionResult(
            passer_id=passer_id,
            receiver_id=None,
            release_frame=release_frame,
            reception_frame=None,
            duration_seconds=None,
            status="INCONCLUSIVO",
            reason=motivo,
            ball_speeds=ball_speeds,
            passer_distances=passer_distances,
            receiver_distances=receiver_distances,
        )

    duration = round((reception_frame - release_frame) / fps, 3) if fps > 0 else None
    interp_used = any(
        ball_by_frame[f].status == "interpolada"
        for f in (release_frame, reception_frame)
        if f in ball_by_frame
    )
    reason = (
        "Passe identificado por proximidade pe-bola, afastamento pos-chute e primeiro contato do recebedor"
        + (" (com apoio de interpolacao na janela critica)." if interp_used else ".")
    )

    return PassDetectionResult(
        passer_id=passer_id,
        receiver_id=receiver_id,
        release_frame=release_frame,
        reception_frame=reception_frame,
        duration_seconds=duration,
        status="CONCLUIDO",
        reason=reason,
        ball_speeds=ball_speeds,
        passer_distances=passer_distances,
        receiver_distances=receiver_distances,
    )
