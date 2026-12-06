"""
TP2 - Replay de Futebol com OpenCV e Ultralytics YOLO.
Pipeline integrado: deteccao de jogadores e bola (com ROI dinamica e Kalman),
rastreamento ByteTrack (persist=True), estimacao de pose em recorte ampliado,
segmentacao de instancias, profundidade monocular e identificacao automatica do passe.
"""

import argparse
import csv
import json
import os
import shutil
from collections import defaultdict
from typing import Dict, List, Optional

import cv2
import numpy as np
import pandas as pd
import torch
import ultralytics
from ultralytics import YOLO

from src.ball_tracker import BallFrameState, BallTracker, interpolate_ball_trajectory
from src.config import (
    ClipConfig,
    DEFAULT_CONF_RAW,
    DEFAULT_IMG_SIZE,
    MODEL_DEPTH,
    MODEL_DETECTION,
    MODEL_POSE,
    MODEL_SEGMENTATION,
    PERSON_CLASS,
    PLAYER_CONF_MIN,
    POSE_KICK_WINDOW,
    TRACKER_CONFIG,
    TRECHOS_PADRAO,
)
from src.depth_seg import analyze_keyframe_depth_and_seg, select_key_frames
from src.geometry import bbox_foot_point, build_pitch_mask, is_inside_pitch
from src.pass_detector import PassDetectionResult, detect_pass_event
from src.pose_analyzer import KickGestureSummary, analyze_kick_gesture, estimate_player_pose_in_crop
from src.renderer import render_annotated_replay


def _resolve_device(force_cpu: bool = False) -> object:
    if not force_cpu and torch.cuda.is_available():
        return 0
    return "cpu"


def _load_clip_frames(video_path: str, start_frame: int, end_frame: Optional[int]) -> tuple:
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video nao encontrado: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Nao foi possivel abrir o video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start = max(0, start_frame)
    end = total_frames - 1 if end_frame is None else min(total_frames - 1, end_frame)
    if end < start:
        cap.release()
        raise ValueError(f"Intervalo de quadros invalido: {start}..{end}")

    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    frames_by_idx: Dict[int, np.ndarray] = {}
    for f_idx in range(start, end + 1):
        ok, frame = cap.read()
        if not ok:
            break
        frames_by_idx[f_idx] = frame

    cap.release()
    return frames_by_idx, fps, width, height, total_frames


def _write_results_csv(csv_path: str, rows: List[Dict[str, object]]) -> None:
    columns = [
        "clipe",
        "id_passador",
        "id_recebedor",
        "quadro_saida",
        "quadro_recepcao",
        "duracao_segundos",
        "resultado",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow({col: row.get(col, "") for col in columns})


def process_clip(
    clip: ClipConfig,
    models: Dict[str, YOLO],
    output_dir: str,
    device: object,
    imgsz: int = DEFAULT_IMG_SIZE,
    conf_raw: float = DEFAULT_CONF_RAW,
    use_ball_roi: bool = True,
) -> Dict[str, object]:
    """Executa todo o pipeline de visao computacional em um trecho de video."""
    os.makedirs(output_dir, exist_ok=True)
    detector = models["detector"]
    pose_model = models["pose"]
    seg_model = models["seg"]
    depth_model = models["depth"]

    # Reinicia o estado do rastreador para que cada trecho seja independente
    detector.predictor = None

    print(f"\n[TRECHO: {clip.nome}] {clip.descricao}")
    frames_by_idx, fps, width, height, total_video_frames = _load_clip_frames(
        clip.video_path, clip.start_frame, clip.end_frame
    )
    ordered_frames = sorted(frames_by_idx)
    print(
        f"[VIDEO] {os.path.basename(clip.video_path)} | {width}x{height} @ {fps:.2f} FPS | "
        f"Quadros processados: {ordered_frames[0]}..{ordered_frames[-1]} ({len(ordered_frames)} quadros)"
    )

    tracker_cfg = TRACKER_CONFIG if os.path.exists(TRACKER_CONFIG) else "bytetrack.yaml"
    ball_tracker = BallTracker(
        frame_width=width,
        frame_height=height,
        conf_thresh=conf_raw,
        full_imgsz=imgsz,
        use_roi_zoom=use_ball_roi,
        device=device,
    )

    players_by_frame: Dict[int, Dict[int, List[float]]] = defaultdict(dict)
    raw_ball_states: List[BallFrameState] = []
    pitch_mask: Optional[np.ndarray] = None
    off_pitch_filtered = 0

    print("[1/4] Detectando e rastreando jogadores (ByteTrack persist=True) + bola...")
    for step_idx, frame_idx in enumerate(ordered_frames):
        frame_original = frames_by_idx[frame_idx]

        if pitch_mask is None or step_idx % 15 == 0:
            pitch_mask = build_pitch_mask(frame_original)

        # Rastreamento de jogadores com modo track e persist=True
        track_res = detector.track(
            frame_original,
            persist=True,
            tracker=tracker_cfg,
            classes=[PERSON_CLASS],
            conf=PLAYER_CONF_MIN,
            imgsz=imgsz,
            device=device,
            verbose=False,
        )[0]

        if track_res.boxes is not None and track_res.boxes.id is not None:
            boxes = track_res.boxes.xyxy.cpu().numpy()
            ids = track_res.boxes.id.cpu().numpy().astype(int)
            for box, tid in zip(boxes, ids):
                foot = bbox_foot_point(box)
                if is_inside_pitch(foot, pitch_mask, margin_px=4):
                    players_by_frame[frame_idx][int(tid)] = box.tolist()
                else:
                    off_pitch_filtered += 1

        ball_state = ball_tracker.detect_frame(
            detector=detector,
            frame_original=frame_original,
            frame_idx=frame_idx,
            pitch_mask=pitch_mask,
        )
        raw_ball_states.append(ball_state)

        if (step_idx + 1) % 25 == 0 or step_idx == len(ordered_frames) - 1:
            print(f"  [PROGRESSO] {step_idx + 1}/{len(ordered_frames)} quadros")

    ball_by_frame = interpolate_ball_trajectory(raw_ball_states)

    # Passagem preliminar para localizar janela do chute e candidatos ao passe
    prelim_pass = detect_pass_event(ball_by_frame, players_by_frame, fps)

    print("[2/4] Estimando pose do passador (recorte ampliado) e refinando o passe...")
    poses_nested: Dict[int, Dict[int, object]] = defaultdict(dict)
    gesture_summary: Optional[KickGestureSummary] = None

    if prelim_pass.passer_id is not None and prelim_pass.release_frame is not None:
        win_start = max(ordered_frames[0], prelim_pass.release_frame - POSE_KICK_WINDOW)
        win_end = min(ordered_frames[-1], prelim_pass.release_frame + POSE_KICK_WINDOW)
        for f in range(win_start, win_end + 1):
            pbox = players_by_frame.get(f, {}).get(prelim_pass.passer_id)
            if pbox is not None:
                pose = estimate_player_pose_in_crop(
                    pose_model=pose_model,
                    frame_original=frames_by_idx[f],
                    frame_idx=f,
                    player_id=prelim_pass.passer_id,
                    player_box=pbox,
                    device=device,
                )
                if pose is not None:
                    poses_nested[f][prelim_pass.passer_id] = pose

    pass_result = detect_pass_event(
        ball_by_frame,
        players_by_frame,
        fps,
        poses_by_frame=poses_nested,
    )

    if pass_result.passer_id is not None and pass_result.release_frame is not None:
        passer_poses = {
            f: poses_nested[f][pass_result.passer_id]
            for f in sorted(poses_nested)
            if pass_result.passer_id in poses_nested[f]
        }
        # Se a janela refinada deslocou ou mudou o passador, garante pose ao redor do chute
        win_start = max(ordered_frames[0], pass_result.release_frame - POSE_KICK_WINDOW)
        win_end = min(ordered_frames[-1], pass_result.release_frame + POSE_KICK_WINDOW)
        for f in range(win_start, win_end + 1):
            if f not in passer_poses:
                pbox = players_by_frame.get(f, {}).get(pass_result.passer_id)
                if pbox is not None:
                    pose = estimate_player_pose_in_crop(
                        pose_model=pose_model,
                        frame_original=frames_by_idx[f],
                        frame_idx=f,
                        player_id=pass_result.passer_id,
                        player_box=pbox,
                        device=device,
                    )
                    if pose is not None:
                        passer_poses[f] = pose

        if passer_poses:
            gesture_summary = analyze_kick_gesture(
                passer_id=pass_result.passer_id,
                poses_by_frame=passer_poses,
                ball_by_frame=ball_by_frame,
                release_frame=pass_result.release_frame,
                available_frames=ordered_frames,
            )

    print("[3/4] Executando segmentacao e profundidade monocular nos 3 quadros-chave...")
    key_frames = select_key_frames(
        ordered_frames, pass_result.release_frame, pass_result.reception_frame
    )
    depth_rows, masks_per_keyframe, seg_stats = analyze_keyframe_depth_and_seg(
        seg_model=seg_model,
        depth_model=depth_model,
        frames_by_idx=frames_by_idx,
        key_frames=key_frames,
        players_by_frame=players_by_frame,
        passer_id=pass_result.passer_id,
        receiver_id=pass_result.receiver_id,
        output_dir=output_dir,
        device=device,
    )

    print("[4/4] Renderizando replay anotado e salvando tabelas...")
    output_video_path = os.path.join(output_dir, "replay_anotado.mp4")
    render_annotated_replay(
        frames_by_idx=frames_by_idx,
        players_by_frame=players_by_frame,
        ball_by_frame=ball_by_frame,
        pass_result=pass_result,
        gesture_summary=gesture_summary,
        masks_per_keyframe=masks_per_keyframe,
        clip_name=clip.nome,
        fps=fps,
        output_video_path=output_video_path,
        output_dir=output_dir,
    )

    clip_label = f"{os.path.basename(clip.video_path)} ({clip.nome}: {ordered_frames[0]}-{ordered_frames[-1]})"
    csv_row = {
        "clipe": clip_label,
        "id_passador": pass_result.passer_id if pass_result.passer_id is not None else "",
        "id_recebedor": pass_result.receiver_id if pass_result.receiver_id is not None else "",
        "quadro_saida": pass_result.release_frame if pass_result.release_frame is not None else "",
        "quadro_recepcao": pass_result.reception_frame if pass_result.reception_frame is not None else "",
        "duracao_segundos": pass_result.duration_seconds if pass_result.duration_seconds is not None else "",
        "resultado": pass_result.status if pass_result.status == "CONCLUIDO" else f"INCONCLUSIVO: {pass_result.reason}",
    }

    _write_results_csv(os.path.join(output_dir, "resultados.csv"), [csv_row])
    pd.DataFrame(depth_rows).to_csv(
        os.path.join(output_dir, "profundidade.csv"),
        index=False,
        encoding="utf-8-sig",
    )

    # Estatisticas estruturadas para diagnostico e relatorio
    detected_frames = [s.frame for s in ball_by_frame.values() if s.status == "detectada"]
    interp_frames = [s.frame for s in ball_by_frame.values() if s.status == "interpolada"]
    lost_frames = [s.frame for s in ball_by_frame.values() if s.status == "perdida"]
    roi_hits = sum(1 for s in ball_by_frame.values() if s.source == "roi")
    full_hits = sum(1 for s in ball_by_frame.values() if s.source == "full")
    outliers_filtered = sum(s.filtered_outliers for s in raw_ball_states)

    pose_hidden_summary = {}
    if gesture_summary is not None:
        for f, p in gesture_summary.poses_by_frame.items():
            if p.hidden_joints:
                pose_hidden_summary[str(f)] = p.hidden_joints

    summary = {
        "trecho": clip.nome,
        "video": clip.video_path,
        "intervalo": [ordered_frames[0], ordered_frames[-1]],
        "fps": fps,
        "total_quadros_video": total_video_frames,
        "ultralytics_version": ultralytics.__version__,
        "tracker": tracker_cfg,
        "parametros": {"imgsz": imgsz, "conf_raw": conf_raw, "use_ball_roi": use_ball_roi},
        "bola": {
            "detectadas": len(detected_frames),
            "detectadas_via_roi": roi_hits,
            "detectadas_via_full": full_hits,
            "interpoladas": len(interp_frames),
            "quadros_interpolados": interp_frames,
            "perdidas": len(lost_frames),
            "quadros_perdidos": lost_frames,
            "falsos_positivos_filtrados": outliers_filtered,
        },
        "pessoas_fora_gramado_filtradas": off_pitch_filtered,
        "passe": csv_row,
        "justificativa_passe": pass_result.reason,
        "pose": {
            "perna_chute": gesture_summary.kicking_leg if gesture_summary else None,
            "quadro_preparacao": gesture_summary.prep_frame if gesture_summary else None,
            "quadro_chute": gesture_summary.kick_frame if gesture_summary else None,
            "quadro_finalizacao": gesture_summary.follow_frame if gesture_summary else None,
            "quadros_com_pontos_ocultos": pose_hidden_summary,
            "distancia_tornozelo_bola": gesture_summary.ankle_ball_distances if gesture_summary else {},
            "angulo_joelho": gesture_summary.knee_angles if gesture_summary else {},
        },
        "segmentacao_comparacao": seg_stats,
        "quadros_profundidade": key_frames,
        "profundidade": depth_rows,
    }
    with open(os.path.join(output_dir, "resumo_analise.json"), "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2, ensure_ascii=False)

    print(f"  [OK] Replay salvo em: {output_video_path}")
    print(f"  [PASSE] {csv_row}")
    print(
        f"  [BOLA] Detectadas: {len(detected_frames)} (ROI={roi_hits}, Full={full_hits}) | "
        f"Interpoladas: {len(interp_frames)} | Perdidas: {len(lost_frames)} | Outliers filtrados: {outliers_filtered}"
    )

    return {"csv_row": csv_row, "summary": summary, "output_dir": output_dir}


def _sync_root_outputs(eval_dir: str, root_dir: str, combined_rows: List[Dict[str, object]]) -> None:
    """Mantem os entregaveis do trecho de avaliacao acessiveis diretamente em resultados/."""
    _write_results_csv(os.path.join(root_dir, "resultados.csv"), combined_rows)
    for filename in ("replay_anotado.mp4", "profundidade.csv", "resumo_analise.json"):
        src = os.path.join(eval_dir, filename)
        if os.path.exists(src):
            shutil.copy2(src, os.path.join(root_dir, filename))
    for subdir in ("rgb_frames", "depth_maps", "comparacoes", "momentos_pose"):
        src_sub = os.path.join(eval_dir, subdir)
        dst_sub = os.path.join(root_dir, subdir)
        if os.path.exists(src_sub):
            if os.path.exists(dst_sub):
                shutil.rmtree(dst_sub)
            shutil.copytree(src_sub, dst_sub)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="TP2 - Analise de Passe no Futebol com OpenCV e YOLO26")
    parser.add_argument(
        "--trecho",
        choices=["ajuste", "avaliacao", "todos"],
        default="todos",
        help="Qual trecho predefinido processar (padrao: todos).",
    )
    parser.add_argument("--video", type=str, default=None, help="Caminho customizado para video MP4.")
    parser.add_argument("--inicio", type=int, default=None, help="Quadro inicial customizado.")
    parser.add_argument("--fim", type=int, default=None, help="Quadro final customizado.")
    parser.add_argument("--output-dir", type=str, default="resultados", help="Diretorio de saida.")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMG_SIZE, help="Resolucao de entrada do detector.")
    parser.add_argument("--conf", type=float, default=DEFAULT_CONF_RAW, help="Limiar de confianca bruto da bola.")
    parser.add_argument("--sem-roi-bola", action="store_true", help="Desativa o recorte ROI ampliado da bola.")
    parser.add_argument("--cpu", action="store_true", help="Forca execucao em CPU.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = _resolve_device(force_cpu=args.cpu)

    print("=" * 62)
    print("        TP2 - REPLAY DE FUTEBOL COM OPENCV E YOLO26")
    print("=" * 62)
    print(f"[INFO] Ultralytics: {ultralytics.__version__} | Dispositivo: {device}")
    if torch.cuda.is_available() and not args.cpu:
        print(f"[GPU] {torch.cuda.get_device_name(0)}")

    print("\n[CARREGAMENTO] Carregando modelos YOLO26...")
    models = {
        "detector": YOLO(MODEL_DETECTION),
        "pose": YOLO(MODEL_POSE),
        "seg": YOLO(MODEL_SEGMENTATION),
        "depth": YOLO(MODEL_DEPTH),
    }
    print("[OK] Modelos carregados!")

    os.makedirs(args.output_dir, exist_ok=True)

    if args.video is not None or args.inicio is not None or args.fim is not None:
        base = TRECHOS_PADRAO["avaliacao"]
        custom_clip = ClipConfig(
            nome="customizado",
            video_path=args.video or base.video_path,
            start_frame=args.inicio if args.inicio is not None else 0,
            end_frame=args.fim if args.fim is not None else 999999,
            descricao="Trecho customizado via linha de comando.",
        )
        process_clip(
            clip=custom_clip,
            models=models,
            output_dir=args.output_dir,
            device=device,
            imgsz=args.imgsz,
            conf_raw=args.conf,
            use_ball_roi=not args.sem_roi_bola,
        )
        return

    if args.trecho == "todos":
        rows = []
        eval_out = os.path.join(args.output_dir, "avaliacao")
        for key in ("ajuste", "avaliacao"):
            res = process_clip(
                clip=TRECHOS_PADRAO[key],
                models=models,
                output_dir=os.path.join(args.output_dir, key),
                device=device,
                imgsz=args.imgsz,
                conf_raw=args.conf,
                use_ball_roi=not args.sem_roi_bola,
            )
            rows.append(res["csv_row"])
        _sync_root_outputs(eval_out, args.output_dir, rows)
    else:
        process_clip(
            clip=TRECHOS_PADRAO[args.trecho],
            models=models,
            output_dir=args.output_dir,
            device=device,
            imgsz=args.imgsz,
            conf_raw=args.conf,
            use_ball_roi=not args.sem_roi_bola,
        )

    print("\n[CONCLUIDO] Todos os entregaveis foram gerados com sucesso.")


if __name__ == "__main__":
    main()
