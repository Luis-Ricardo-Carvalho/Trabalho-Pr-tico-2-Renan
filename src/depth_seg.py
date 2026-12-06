"""Segmentacao de instancias e estimativa de profundidade monocular nos quadros-chave."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import os
import cv2
import numpy as np

from .config import (
    COLOR_CYAN,
    COLOR_GREEN,
    COLOR_MAGENTA,
    COLOR_ORANGE,
    COLOR_WHITE,
    COLOR_YELLOW,
    PERSON_CLASS,
)
from .geometry import bbox_center, bbox_iou, distance, draw_label


@dataclass
class KeyframeMaskInfo:
    """Mascara associada a um jogador em um quadro-chave."""

    player_id: int
    mask: np.ndarray
    box: List[float]
    iou: float


def colorize_depth_map(depth_map: np.ndarray) -> np.ndarray:
    """Normaliza e aplica mapa de cores TURBO ao mapa de profundidade monocular."""
    depth = np.squeeze(depth_map).astype(np.float32)
    norm = cv2.normalize(depth, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.applyColorMap(norm, cv2.COLORMAP_TURBO)


def select_key_frames(
    available_frames: List[int],
    release_frame: Optional[int],
    reception_frame: Optional[int],
) -> List[Tuple[str, int]]:
    """
    Seleciona tres quadros-chave do trecho: proximo a saida, durante o trajeto e na recepcao.
    Caso o passe seja inconclusivo, utiliza 20%, 50% e 80% do trecho.
    """
    ordered = sorted(available_frames)
    if not ordered:
        return []

    if release_frame is not None and reception_frame is not None and reception_frame > release_frame:
        mid_frame = (release_frame + reception_frame) // 2
        raw_targets = [("saida", release_frame), ("trajeto", mid_frame), ("recepcao", reception_frame)]
    else:
        n = len(ordered)
        raw_targets = [
            ("inicio_20pct", ordered[int(n * 0.20)]),
            ("meio_50pct", ordered[int(n * 0.50)]),
            ("fim_80pct", ordered[int(n * 0.80)]),
        ]

    # Garante quadros existentes e unicos
    selected: List[Tuple[str, int]] = []
    used = set()
    for label, target in raw_targets:
        nearest = min(ordered, key=lambda f: (abs(f - target), f in used))
        if nearest in used:
            alternatives = [f for f in ordered if f not in used]
            if alternatives:
                nearest = min(alternatives, key=lambda f: abs(f - target))
        used.add(nearest)
        selected.append((label, nearest))

    return selected


def _match_masks_to_players(
    seg_result: object,
    tracked_players: Dict[int, List[float]],
    width: int,
    height: int,
) -> Dict[int, KeyframeMaskInfo]:
    """Associa mascaras de segmentacao aos IDs rastreados por IoU e proximidade."""
    matched: Dict[int, KeyframeMaskInfo] = {}
    if seg_result.masks is None or seg_result.boxes is None or not tracked_players:
        return matched

    masks = seg_result.masks.data.cpu().numpy()
    seg_boxes = seg_result.boxes.xyxy.cpu().numpy()
    seg_classes = seg_result.boxes.cls.cpu().numpy()

    candidates: List[Tuple[float, int, np.ndarray, List[float]]] = []
    for mask, sbox, cls in zip(masks, seg_boxes, seg_classes):
        if int(cls) != PERSON_CLASS:
            continue
        for pid, pbox in tracked_players.items():
            iou = bbox_iou(sbox, pbox)
            dist = distance(bbox_center(sbox), bbox_center(pbox))
            if iou >= 0.25 or dist <= 22.0:
                score = iou - 0.002 * dist
                candidates.append((score, pid, mask, sbox.tolist()))

    candidates.sort(key=lambda item: item[0], reverse=True)
    used_pids = set()
    for _, pid, mask, sbox in candidates:
        if pid in used_pids:
            continue
        used_pids.add(pid)
        resized = cv2.resize(mask.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST) > 0
        iou = bbox_iou(sbox, tracked_players[pid])
        matched[pid] = KeyframeMaskInfo(player_id=pid, mask=resized, box=tracked_players[pid], iou=iou)

    return matched


def _save_segmentation_comparison(
    frame_original: np.ndarray,
    frame_idx: int,
    player_id: int,
    role_label: str,
    mask_info: KeyframeMaskInfo,
    out_path: str,
) -> Dict[str, float]:
    """
    Gera figura comparando Caixa Delimitadora (BBox) vs Mascara de Segmentacao
    no mesmo quadro (com zoom do atleta e calculo de pixels de fundo na BBox).
    """
    h, w = frame_original.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in mask_info.box]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w - 1, x2), min(h - 1, y2)

    box_area = max(1, (x2 - x1) * (y2 - y1))
    mask_in_box = int(np.sum(mask_info.mask[y1:y2, x1:x2]))
    fg_pct = round(100.0 * mask_in_box / box_area, 1)
    bg_pct = round(100.0 - fg_pct, 1)

    pad = 85
    zx1, zy1 = max(0, x1 - pad), max(0, y1 - pad)
    zx2, zy2 = min(w, x2 + pad), min(h, y2 + pad)

    img_bbox = frame_original.copy()
    cv2.rectangle(img_bbox, (x1, y1), (x2, y2), COLOR_GREEN, 2)

    img_mask = frame_original.copy()
    overlay = img_mask.copy()
    overlay[mask_info.mask] = COLOR_MAGENTA
    img_mask = cv2.addWeighted(overlay, 0.50, img_mask, 0.50, 0)
    contours, _ = cv2.findContours(mask_info.mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img_mask, contours, -1, COLOR_YELLOW, 2)

    crop_bbox = cv2.resize(img_bbox[zy1:zy2, zx1:zx2], (480, 480), interpolation=cv2.INTER_CUBIC)
    crop_mask = cv2.resize(img_mask[zy1:zy2, zx1:zx2], (480, 480), interpolation=cv2.INTER_CUBIC)
    draw_label(crop_bbox, f"{role_label} ID {player_id} - BBox", (12, 28), COLOR_GREEN)
    draw_label(crop_mask, f"{role_label} ID {player_id} - Mascara", (12, 28), COLOR_YELLOW)

    canvas = np.zeros((560, 980, 3), dtype=np.uint8)
    canvas[:, :] = (22, 22, 26)
    canvas[45:525, 10:490] = crop_bbox
    canvas[45:525, 500:980] = crop_mask

    draw_label(canvas, f"Quadro {frame_idx} | Caixa Delimitadora (inclui gramado)", (14, 30), COLOR_WHITE, None, 0.54, 1)
    draw_label(canvas, f"Quadro {frame_idx} | Mascara Segmentada (contorno)", (504, 30), COLOR_WHITE, None, 0.54, 1)
    summary_text = (
        f"Area BBox: {box_area} px | Jogador (mascara): {mask_in_box} px ({fg_pct}%) | "
        f"Fundo/gramado incluido na BBox: {bg_pct}%"
    )
    draw_label(canvas, summary_text, (16, 548), COLOR_CYAN, None, 0.52, 1)

    cv2.imwrite(out_path, canvas)
    return {
        "quadro": frame_idx,
        "id_jogador": player_id,
        "area_bbox_px": box_area,
        "pixels_mascara_px": mask_in_box,
        "percentual_jogador_na_bbox": fg_pct,
        "percentual_fundo_na_bbox": bg_pct,
    }


def _annotate_depth_comparison(
    frame_original: np.ndarray,
    depth_color: np.ndarray,
    frame_idx: int,
    moment_label: str,
    player_entries: List[Dict[str, object]],
    masks_by_id: Dict[int, KeyframeMaskInfo],
    players_in_frame: Dict[int, List[float]],
    out_depth_path: str,
    out_side_by_side_path: str,
) -> None:
    """Salva o mapa de profundidade anotado e a comparacao lado a lado RGB vs Profundidade."""
    rgb_vis = frame_original.copy()
    dep_vis = depth_color.copy()

    for entry in player_entries:
        pid = int(entry["id_jogador"])
        papel = str(entry["papel"])
        med = entry["profundidade_mediana"]
        color = COLOR_CYAN if papel == "passador" else COLOR_ORANGE

        if pid in masks_by_id:
            m = masks_by_id[pid].mask
            contours, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(rgb_vis, contours, -1, color, 2)
            cv2.drawContours(dep_vis, contours, -1, COLOR_WHITE, 2)

        if pid in players_in_frame:
            x1, y1, x2, y2 = [int(round(v)) for v in players_in_frame[pid]]
            cv2.rectangle(rgb_vis, (x1, y1), (x2, y2), color, 2)
            cv2.rectangle(dep_vis, (x1, y1), (x2, y2), COLOR_WHITE, 2)
            tag = f"{papel.upper()} ID {pid}: {med:.2f}"
            draw_label(rgb_vis, tag, (x1, max(24, y1 - 8)), color)
            draw_label(dep_vis, tag, (x1, max(24, y1 - 8)), COLOR_WHITE)

    cv2.imwrite(out_depth_path, dep_vis)

    # Montagem lado a lado redimensionada para facil visualizacao no relatorio/slides
    panel_w, panel_h = 640, 360
    left = cv2.resize(rgb_vis, (panel_w, panel_h))
    right = cv2.resize(dep_vis, (panel_w, panel_h))
    combined = np.zeros((panel_h + 70, panel_w * 2, 3), dtype=np.uint8)
    combined[:, :] = (20, 20, 24)
    combined[35:35 + panel_h, 0:panel_w] = left
    combined[35:35 + panel_h, panel_w:panel_w * 2] = right

    draw_label(combined, f"Quadro {frame_idx} ({moment_label}) - RGB", (15, 24), COLOR_WHITE, None, 0.58, 1)
    draw_label(combined, f"Quadro {frame_idx} ({moment_label}) - Mapa de Profundidade (TURBO)", (panel_w + 15, 24), COLOR_WHITE, None, 0.58, 1)

    footer_parts = []
    for entry in player_entries:
        prox = " [MAIS PROXIMO]" if entry.get("mais_proximo_camera") == "Sim" else ""
        footer_parts.append(
            f"{entry['papel'].capitalize()} ID {entry['id_jogador']}: {entry['profundidade_mediana']:.3f} ({entry['metodo_regiao']}){prox}"
        )
    footer = "  |  ".join(footer_parts) if footer_parts else "Sem estimativas de passador/recebedor."
    draw_label(combined, footer, (15, panel_h + 58), COLOR_YELLOW, None, 0.52, 1)
    cv2.imwrite(out_side_by_side_path, combined)


def analyze_keyframe_depth_and_seg(
    seg_model: object,
    depth_model: object,
    frames_by_idx: Dict[int, np.ndarray],
    key_frames: List[Tuple[str, int]],
    players_by_frame: Dict[int, Dict[int, List[float]]],
    passer_id: Optional[int],
    receiver_id: Optional[int],
    output_dir: str,
    device: object = "cpu",
) -> Tuple[List[Dict[str, object]], Dict[int, Dict[int, KeyframeMaskInfo]], Optional[Dict[str, float]]]:
    """
    Executa segmentacao e profundidade monocular nos tres quadros-chave do trecho,
    gerando mapas RGB/Depth, comparacoes visuais e tabela de profundidade do passador e recebedor.
    """
    import shutil

    for sub in ("rgb_frames", "depth_maps", "comparacoes"):
        sub_path = os.path.join(output_dir, sub)
        if os.path.exists(sub_path):
            shutil.rmtree(sub_path)
        os.makedirs(sub_path, exist_ok=True)

    depth_rows: List[Dict[str, object]] = []
    masks_per_keyframe: Dict[int, Dict[int, KeyframeMaskInfo]] = {}
    seg_comparison_stats: Optional[Dict[str, float]] = None

    for moment_label, frame_idx in key_frames:
        frame_original = frames_by_idx.get(frame_idx)
        if frame_original is None:
            continue
        h, w = frame_original.shape[:2]

        seg_res = seg_model.predict(
            frame_original,
            imgsz=960,
            conf=0.25,
            retina_masks=True,
            device=device,
            verbose=False,
        )[0]

        depth_res = depth_model.predict(
            frame_original,
            imgsz=768,
            device=device,
            verbose=False,
        )[0]

        depth_map = np.squeeze(depth_res.depth.data.cpu().numpy()).astype(np.float32)
        if depth_map.shape != (h, w):
            depth_map = cv2.resize(depth_map, (w, h), interpolation=cv2.INTER_LINEAR)

        rgb_path = os.path.join(output_dir, "rgb_frames", f"rgb_{frame_idx:04d}.png")
        depth_path = os.path.join(output_dir, "depth_maps", f"depth_{frame_idx:04d}.png")
        side_path = os.path.join(output_dir, "comparacoes", f"profundidade_{frame_idx:04d}.png")
        cv2.imwrite(rgb_path, frame_original)

        tracked_here = players_by_frame.get(frame_idx, {})
        matched_masks = _match_masks_to_players(seg_res, tracked_here, w, h)
        masks_per_keyframe[frame_idx] = matched_masks

        # Gera comparacao BBox vs Mascara para o passador (ou recebedor) no primeiro quadro valido
        if seg_comparison_stats is None:
            for target_id, role in ((passer_id, "Passador"), (receiver_id, "Recebedor")):
                if target_id is not None and target_id in matched_masks:
                    seg_comp_path = os.path.join(output_dir, "comparacoes", "segmentacao_comparacao.png")
                    seg_comparison_stats = _save_segmentation_comparison(
                        frame_original, frame_idx, target_id, role, matched_masks[target_id], seg_comp_path
                    )
                    break

        # Mede profundidade especificamente para passador e recebedor (e compara proximidade)
        target_roles = []
        if passer_id is not None:
            target_roles.append((passer_id, "passador"))
        if receiver_id is not None and receiver_id != passer_id:
            target_roles.append((receiver_id, "recebedor"))

        frame_entries: List[Dict[str, object]] = []
        for pid, papel in target_roles:
            med_val = None
            method = ""
            iou_val = 0.0

            if pid in matched_masks:
                mask = matched_masks[pid].mask
                vals = depth_map[mask]
                valid = vals[np.isfinite(vals) & (vals > 0)]
                if len(valid) > 0:
                    med_val = float(np.median(valid))
                    method = "mascara"
                    iou_val = round(matched_masks[pid].iou, 3)

            if med_val is None and pid in tracked_here:
                x1, y1, x2, y2 = [int(round(v)) for v in tracked_here[pid]]
                bw, bh = max(1, x2 - x1), max(1, y2 - y1)
                ix1, iy1 = max(0, x1 + int(0.25 * bw)), max(0, y1 + int(0.20 * bh))
                ix2, iy2 = min(w, x2 - int(0.25 * bw)), min(h, y2 - int(0.20 * bh))
                if ix2 > ix1 and iy2 > iy1:
                    vals = depth_map[iy1:iy2, ix1:ix2]
                    valid = vals[np.isfinite(vals) & (vals > 0)]
                    if len(valid) > 0:
                        med_val = float(np.median(valid))
                        method = "caixa_interna"

            if med_val is not None:
                frame_entries.append({
                    "quadro": frame_idx,
                    "momento": moment_label,
                    "id_jogador": pid,
                    "papel": papel,
                    "metodo_regiao": method,
                    "iou_mascara": iou_val,
                    "profundidade_mediana": round(med_val, 3),
                    "mais_proximo_camera": "N/A",
                })

        if len(frame_entries) == 2:
            d0 = float(frame_entries[0]["profundidade_mediana"])
            d1 = float(frame_entries[1]["profundidade_mediana"])
            if d0 < d1:
                frame_entries[0]["mais_proximo_camera"] = "Sim"
                frame_entries[1]["mais_proximo_camera"] = "Nao"
            elif d1 < d0:
                frame_entries[0]["mais_proximo_camera"] = "Nao"
                frame_entries[1]["mais_proximo_camera"] = "Sim"
            else:
                frame_entries[0]["mais_proximo_camera"] = "Empate"
                frame_entries[1]["mais_proximo_camera"] = "Empate"

        depth_rows.extend(frame_entries)
        depth_color = colorize_depth_map(depth_map)
        _annotate_depth_comparison(
            frame_original,
            depth_color,
            frame_idx,
            moment_label,
            frame_entries,
            matched_masks,
            tracked_here,
            depth_path,
            side_path,
        )

    return depth_rows, masks_per_keyframe, seg_comparison_stats
