"""Renderizacao do replay anotado em MP4 e geracao dos quadros dos tres momentos da pose."""

from typing import Dict, List, Optional, Tuple
import os
import cv2
import numpy as np

from .ball_tracker import BallFrameState
from .config import (
    COLOR_BLUE,
    COLOR_CYAN,
    COLOR_DARK,
    COLOR_GREEN,
    COLOR_MAGENTA,
    COLOR_ORANGE,
    COLOR_RED,
    COLOR_WHITE,
    COLOR_YELLOW,
    LOWER_BODY_KEYPOINTS,
    POSE_CONNECTIONS,
)
from .depth_seg import KeyframeMaskInfo
from .geometry import draw_dashed_line, draw_label
from .pass_detector import PassDetectionResult
from .pose_analyzer import KickGestureSummary, PlayerPose


def _draw_passer_pose(frame: np.ndarray, pose: PlayerPose) -> None:
    """Desenha quadril, joelho e tornozelo do passador, destacando pontos ocultos/baixa confianca."""
    for a, b in POSE_CONNECTIONS:
        if a in pose.keypoints and b in pose.keypoints:
            p1 = (int(round(pose.keypoints[a][0])), int(round(pose.keypoints[a][1])))
            p2 = (int(round(pose.keypoints[b][0])), int(round(pose.keypoints[b][1])))
            if a in pose.hidden_joints or b in pose.hidden_joints:
                draw_dashed_line(frame, p1, p2, COLOR_RED, thickness=2, dash_len=5)
            else:
                cv2.line(frame, p1, p2, COLOR_BLUE, 3, cv2.LINE_AA)

    for j_idx in LOWER_BODY_KEYPOINTS:
        if j_idx not in pose.keypoints:
            continue
        pt = (int(round(pose.keypoints[j_idx][0])), int(round(pose.keypoints[j_idx][1])))
        if j_idx in pose.hidden_joints:
            cv2.drawMarker(frame, pt, COLOR_RED, cv2.MARKER_TILTED_CROSS, 10, 2, cv2.LINE_AA)
        else:
            cv2.circle(frame, pt, 5, COLOR_YELLOW, -1, cv2.LINE_AA)


def _save_pose_moment_card(
    annotated_frame: np.ndarray,
    frame_original: np.ndarray,
    pose: Optional[PlayerPose],
    player_box: Optional[List[float]],
    ball_state: Optional[BallFrameState],
    moment_title: str,
    frame_idx: int,
    kicking_leg: str,
    knee_angle: Optional[float],
    ankle_ball_dist: Optional[float],
    out_path: str,
) -> None:
    """Salva uma imagem com vista geral e zoom nitido da perna do passador em um dos tres momentos."""
    h, w = frame_original.shape[:2]
    zoom_size = 420
    zoom_panel = np.zeros((zoom_size, zoom_size, 3), dtype=np.uint8)
    zoom_panel[:] = (30, 30, 35)

    if player_box is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in player_box]
        pad = 75
        zx1, zy1 = max(0, x1 - pad), max(0, y1 - pad)
        zx2, zy2 = min(w, x2 + pad), min(h, y2 + pad)
        crop = frame_original[zy1:zy2, zx1:zx2]
        if crop.size > 0:
            cw, ch = max(1, zx2 - zx1), max(1, zy2 - zy1)
            sx, sy = zoom_size / float(cw), zoom_size / float(ch)
            zoom_panel = cv2.resize(crop, (zoom_size, zoom_size), interpolation=cv2.INTER_CUBIC)

            def to_zoom(pt: Tuple[float, float]) -> Tuple[int, int]:
                return (int(round((pt[0] - zx1) * sx)), int(round((pt[1] - zy1) * sy)))

            zx_b1, zy_b1 = to_zoom((x1, y1))
            zx_b2, zy_b2 = to_zoom((x2, y2))
            cv2.rectangle(zoom_panel, (zx_b1, zy_b1), (zx_b2, zy_b2), COLOR_CYAN, 2)

            if pose is not None:
                for a, b in POSE_CONNECTIONS:
                    if a in pose.keypoints and b in pose.keypoints:
                        p1, p2 = to_zoom(pose.keypoints[a]), to_zoom(pose.keypoints[b])
                        if a in pose.hidden_joints or b in pose.hidden_joints:
                            draw_dashed_line(zoom_panel, p1, p2, COLOR_RED, thickness=2, dash_len=6)
                        else:
                            cv2.line(zoom_panel, p1, p2, COLOR_BLUE, 2, cv2.LINE_AA)
                for j_idx in LOWER_BODY_KEYPOINTS:
                    if j_idx in pose.keypoints:
                        pt = to_zoom(pose.keypoints[j_idx])
                        if j_idx in pose.hidden_joints:
                            cv2.drawMarker(zoom_panel, pt, COLOR_RED, cv2.MARKER_TILTED_CROSS, 10, 2, cv2.LINE_AA)
                        else:
                            cv2.circle(zoom_panel, pt, 4, COLOR_YELLOW, -1, cv2.LINE_AA)
                            cv2.circle(zoom_panel, pt, 4, COLOR_DARK, 1, cv2.LINE_AA)

            if ball_state is not None and ball_state.x is not None and ball_state.y is not None:
                bx, by = to_zoom((ball_state.x, ball_state.y))
                if 0 <= bx < zoom_size and 0 <= by < zoom_size:
                    b_col = COLOR_YELLOW if ball_state.status == "detectada" else COLOR_CYAN
                    cv2.circle(zoom_panel, (bx, by), 7, b_col, 2, cv2.LINE_AA)
                    draw_label(zoom_panel, "BOLA" if ball_state.status == "detectada" else "ESTIMADA", (min(zoom_size - 90, bx + 8), max(22, by - 8)), b_col, COLOR_DARK, 0.45, 1)

            draw_label(zoom_panel, f"PASSADOR ID:{pose.player_id if pose else '?'}", (10, 24), COLOR_CYAN, COLOR_DARK, 0.50, 1)

    overview = cv2.resize(annotated_frame, (746, 420))
    canvas = np.zeros((490, 1190, 3), dtype=np.uint8)
    canvas[:] = (20, 20, 24)
    canvas[36:456, 10:756] = overview
    canvas[36:456, 766:1186] = zoom_panel

    draw_label(canvas, f"{moment_title} | Quadro {frame_idx}", (14, 25), COLOR_YELLOW, None, 0.62, 2)
    draw_label(canvas, "Zoom no Passador (Pose)", (770, 25), COLOR_CYAN, None, 0.58, 1)

    hidden_names = (
        [LOWER_BODY_KEYPOINTS[j] for j in pose.hidden_joints]
        if pose is not None and pose.hidden_joints
        else []
    )
    hidden_str = ", ".join(hidden_names) if hidden_names else "Nenhum (todos confiaveis)"
    angle_str = f"{knee_angle:.1f} deg" if knee_angle is not None else "N/A"
    dist_str = f"{ankle_ball_dist:.1f} px" if ankle_ball_dist is not None else "N/A"
    info = (
        f"Perna do chute: {kicking_leg} | Angulo joelho: {angle_str} | "
        f"Dist. tornozelo-bola: {dist_str} | Pontos ocultos/baixa conf.: {hidden_str}"
    )
    draw_label(canvas, info, (14, 478), COLOR_WHITE, None, 0.50, 1)
    cv2.imwrite(out_path, canvas)


def render_annotated_replay(
    frames_by_idx: Dict[int, np.ndarray],
    players_by_frame: Dict[int, Dict[int, List[float]]],
    ball_by_frame: Dict[int, BallFrameState],
    pass_result: PassDetectionResult,
    gesture_summary: Optional[KickGestureSummary],
    masks_per_keyframe: Dict[int, Dict[int, KeyframeMaskInfo]],
    clip_name: str,
    fps: float,
    output_video_path: str,
    output_dir: str,
) -> None:
    """Renderiza o replay MP4 anotado e salva os tres momentos da pose do passador."""
    ordered_frames = sorted(frames_by_idx)
    if not ordered_frames:
        raise RuntimeError("Nenhum quadro disponivel para renderizacao.")

    first_frame = frames_by_idx[ordered_frames[0]]
    height, width = first_frame.shape[:2]

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_video_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"Nao foi possivel inicializar o VideoWriter em {output_video_path}")

    moments_dir = os.path.join(output_dir, "momentos_pose")
    os.makedirs(moments_dir, exist_ok=True)

    moment_frames = {}
    if gesture_summary is not None:
        if gesture_summary.prep_frame is not None:
            moment_frames[gesture_summary.prep_frame] = ("1. PREPARACAO", "momento_1_preparacao.png")
        if gesture_summary.kick_frame is not None:
            moment_frames[gesture_summary.kick_frame] = ("2. CHUTE / SAIDA", "momento_2_chute.png")
        if gesture_summary.follow_frame is not None:
            moment_frames[gesture_summary.follow_frame] = ("3. FINALIZACAO", "momento_3_finalizacao.png")

    trail_points: List[BallFrameState] = []

    for frame_idx in ordered_frames:
        frame_original = frames_by_idx[frame_idx]
        frame = frame_original.copy()

        # 1. Sobreposicao de mascara de segmentacao nos quadros-chave para passador/recebedor
        if frame_idx in masks_per_keyframe:
            for pid, mask_info in masks_per_keyframe[frame_idx].items():
                if pid in (pass_result.passer_id, pass_result.receiver_id):
                    overlay = frame.copy()
                    mask_color = COLOR_MAGENTA if pid == pass_result.passer_id else COLOR_ORANGE
                    overlay[mask_info.mask] = mask_color
                    frame = cv2.addWeighted(overlay, 0.38, frame, 0.62, 0)
                    contours, _ = cv2.findContours(
                        mask_info.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    cv2.drawContours(frame, contours, -1, COLOR_YELLOW, 2)

        # 2. Caixas e IDs dos jogadores
        players_here = players_by_frame.get(frame_idx, {})
        for pid, box in players_here.items():
            x1, y1, x2, y2 = [int(round(v)) for v in box]
            if pid == pass_result.passer_id:
                color = COLOR_CYAN
                label = f"PASSADOR ID:{pid}"
                thickness = 3
            elif pid == pass_result.receiver_id:
                color = COLOR_ORANGE
                label = f"RECEBEDOR ID:{pid}"
                thickness = 3
            else:
                color = COLOR_GREEN
                label = f"ID:{pid}"
                thickness = 2
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            draw_label(frame, label, (x1, max(22, y1 - 8)), color, COLOR_DARK, 0.52, 1)

        # 3. Pose do passador
        pose_here: Optional[PlayerPose] = None
        if gesture_summary is not None and frame_idx in gesture_summary.poses_by_frame:
            pose_here = gesture_summary.poses_by_frame[frame_idx]
            _draw_passer_pose(frame, pose_here)

        # 4. Trajetoria da bola diferenciando DETECTADA vs INTERPOLADA vs PERDIDA
        b_state = ball_by_frame.get(frame_idx)
        if b_state is not None and b_state.x is not None and b_state.y is not None:
            trail_points.append(b_state)

        for i in range(1, len(trail_points)):
            prev_b = trail_points[i - 1]
            curr_b = trail_points[i]
            p1 = (int(round(prev_b.x)), int(round(prev_b.y)))
            p2 = (int(round(curr_b.x)), int(round(curr_b.y)))
            if curr_b.status == "interpolada" or prev_b.status == "interpolada":
                draw_dashed_line(frame, p1, p2, COLOR_CYAN, thickness=2, dash_len=7)
            else:
                cv2.line(frame, p1, p2, COLOR_YELLOW, 2, cv2.LINE_AA)

        if b_state is not None and b_state.x is not None and b_state.y is not None:
            bx, by = int(round(b_state.x)), int(round(b_state.y))
            if b_state.status == "detectada":
                if b_state.box is not None:
                    bx1, by1, bx2, by2 = [int(round(v)) for v in b_state.box]
                    cv2.rectangle(frame, (bx1, by1), (bx2, by2), COLOR_RED, 2)
                cv2.circle(frame, (bx, by), 6, COLOR_YELLOW, -1, cv2.LINE_AA)
                cv2.circle(frame, (bx, by), 6, COLOR_RED, 2, cv2.LINE_AA)
                draw_label(frame, f"BOLA ({b_state.source.upper()})", (bx + 10, max(24, by - 8)), COLOR_YELLOW)
            elif b_state.status == "interpolada":
                cv2.circle(frame, (bx, by), 8, COLOR_CYAN, 2, cv2.LINE_AA)
                draw_label(frame, "BOLA (ESTIMADA)", (bx + 10, max(24, by - 8)), COLOR_CYAN)

        # 5. Painel HUD com numeracao original dos quadros e status da jogada
        cv2.rectangle(frame, (12, 12), (560, 178), (15, 15, 18), -1)
        cv2.rectangle(frame, (12, 12), (560, 178), COLOR_WHITE, 1)

        tempo_s = frame_idx / fps if fps > 0 else 0.0
        draw_label(
            frame,
            f"TP2 [{clip_name.upper()}] | Quadro: {frame_idx} | Tempo: {tempo_s:.2f}s",
            (22, 36),
            COLOR_YELLOW,
            None,
            0.58,
            2,
        )

        ball_status_txt = "PERDIDA (OCULTA)"
        ball_status_col = COLOR_RED
        if b_state is not None:
            if b_state.status == "detectada":
                ball_status_txt = f"DETECTADA ({b_state.source.upper()}, conf={b_state.conf:.2f})"
                ball_status_col = COLOR_GREEN
            elif b_state.status == "interpolada":
                ball_status_txt = "ESTIMADA POR INTERPOLACAO"
                ball_status_col = COLOR_CYAN
        draw_label(frame, f"Bola: {ball_status_txt}", (22, 64), ball_status_col, None, 0.54, 1)

        if pass_result.status == "CONCLUIDO":
            pass_txt = (
                f"Passador ID:{pass_result.passer_id} -> Recebedor ID:{pass_result.receiver_id} | "
                f"Saida Q{pass_result.release_frame} | Recepcao Q{pass_result.reception_frame} ({pass_result.duration_seconds:.2f}s)"
            )
            draw_label(frame, pass_txt, (22, 92), COLOR_WHITE, None, 0.48, 1)
        else:
            draw_label(frame, f"Passe: {pass_result.status}", (22, 92), COLOR_RED, None, 0.52, 1)

        if pose_here is not None:
            if pose_here.hidden_joints:
                ocultos = ", ".join(LOWER_BODY_KEYPOINTS[j] for j in pose_here.hidden_joints[:3])
                pose_txt = f"Pose baixa conf/oculta: {ocultos}"
                pose_col = COLOR_ORANGE
            else:
                pose_txt = "Pose pernas: 6/6 articulacoes confiaveis"
                pose_col = COLOR_GREEN
            draw_label(frame, pose_txt, (22, 120), pose_col, None, 0.48, 1)
        else:
            draw_label(frame, "Pose: fora da janela principal do chute", (22, 120), (180, 180, 180), None, 0.48, 1)

        # Legenda compacta da trajetoria
        draw_label(
            frame,
            "Legenda: Linha Amarela=Detectada | Tracejada Ciano=Interpolada | X Vermelho=Pose Oculta",
            (22, 148),
            (200, 200, 200),
            None,
            0.44,
            1,
        )

        # Banner de evento (Momento Pose / Saida / Recepcao)
        event_banners: List[Tuple[str, Tuple[int, int, int]]] = []
        if frame_idx in moment_frames:
            event_banners.append((f"GESTO DO PASSE: {moment_frames[frame_idx][0]}", COLOR_CYAN))
        if pass_result.release_frame is not None and pass_result.release_frame <= frame_idx <= pass_result.release_frame + 5:
            event_banners.append((f"EVENTO: SAIDA DA BOLA (Quadro {pass_result.release_frame})", COLOR_YELLOW))
        if pass_result.reception_frame is not None and pass_result.reception_frame <= frame_idx <= pass_result.reception_frame + 6:
            dur_s = f"{pass_result.duration_seconds:.2f}s" if pass_result.duration_seconds is not None else "N/A"
            event_banners.append((f"EVENTO: RECEPCAO DA BOLA (Quadro {pass_result.reception_frame} | {dur_s})", COLOR_ORANGE))

        for b_i, (b_text, b_col) in enumerate(event_banners):
            draw_label(frame, b_text, (22, 205 + b_i * 28), b_col, COLOR_DARK, 0.62, 2)

        # Salva snapshot se este quadro for um dos 3 momentos da pose
        if frame_idx in moment_frames and gesture_summary is not None:
            m_title, m_file = moment_frames[frame_idx]
            p_box = players_here.get(gesture_summary.passer_id)
            _save_pose_moment_card(
                annotated_frame=frame,
                frame_original=frame_original,
                pose=pose_here,
                player_box=p_box,
                ball_state=b_state,
                moment_title=m_title,
                frame_idx=frame_idx,
                kicking_leg=gesture_summary.kicking_leg,
                knee_angle=gesture_summary.knee_angles.get(frame_idx),
                ankle_ball_dist=gesture_summary.ankle_ball_distances.get(frame_idx),
                out_path=os.path.join(moments_dir, m_file),
            )

        writer.write(frame)

    writer.release()
