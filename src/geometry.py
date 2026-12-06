"""Utilitarios geometricos, mascara de gramado e primitivas de desenho OpenCV."""

from typing import Iterable, Optional, Tuple
import cv2
import numpy as np


Point = Tuple[int, int]
PointF = Tuple[float, float]


def bbox_center(box: Iterable[float]) -> PointF:
    """Retorna o centro (cx, cy) de uma caixa delimitadora [x1, y1, x2, y2]."""
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, (y1 + y2) / 2.0)


def bbox_foot_point(box: Iterable[float]) -> PointF:
    """Retorna o ponto de apoio (centro inferior) da caixa do jogador."""
    x1, y1, x2, y2 = box
    return ((x1 + x2) / 2.0, float(y2))


def bbox_iou(box_a: Iterable[float], box_b: Iterable[float]) -> float:
    """Calcula a intersecao sobre uniao (IoU) entre duas caixas [x1, y1, x2, y2]."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b

    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0

    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def distance(p1: Tuple[float, float], p2: Tuple[float, float]) -> float:
    """Calcula a distancia euclidiana 2D entre dois pontos."""
    return float(np.hypot(p1[0] - p2[0], p1[1] - p2[1]))


def compute_angle(a: Tuple[float, float], b: Tuple[float, float], c: Tuple[float, float]) -> float:
    """Calcula o angulo interno (em graus) no vertice b formado por a-b-c."""
    ba = np.array([a[0] - b[0], a[1] - b[1]], dtype=np.float64)
    bc = np.array([c[0] - b[0], c[1] - b[1]], dtype=np.float64)
    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba < 1e-6 or norm_bc < 1e-6:
        return 0.0
    cos_val = np.clip(np.dot(ba, bc) / (norm_ba * norm_bc), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_val)))


def build_pitch_mask(frame: np.ndarray) -> np.ndarray:
    """
    Gera uma mascara binaria da regiao do gramado a partir do tom verde em HSV.
    Preenche linhas internas e buracos para incluir jogadores e marcacoes do campo,
    excluindo area tecnica e arquibancada.
    """
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    lower_green = np.array([30, 42, 40], dtype=np.uint8)
    upper_green = np.array([90, 255, 255], dtype=np.uint8)
    mask = cv2.inRange(hsv, lower_green, upper_green)

    kernel_open = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (29, 29))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

    # Mantem apenas o maior componente conexo (o gramado principal) e aplica leve erosao nas bordas
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return np.ones(frame.shape[:2], dtype=np.uint8) * 255

    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    pitch_only = np.where(labels == largest_label, 255, 0).astype(np.uint8)

    contours, _ = cv2.findContours(pitch_only, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return pitch_only
    filled = np.zeros_like(pitch_only)
    cv2.drawContours(filled, [max(contours, key=cv2.contourArea)], -1, 255, thickness=-1)
    erode_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    return cv2.erode(filled, erode_kernel, iterations=1)


def is_inside_pitch(point: Tuple[float, float], pitch_mask: Optional[np.ndarray], margin_px: int = 8) -> bool:
    """Verifica se um ponto (x, y) pertence a mascara do gramado."""
    if pitch_mask is None:
        return True
    h, w = pitch_mask.shape[:2]
    px = int(np.clip(round(point[0]), 0, w - 1))
    py = int(np.clip(round(point[1]), 0, h - 1))
    if pitch_mask[py, px] > 0:
        return True
    if margin_px <= 0:
        return False
    y1, y2 = max(0, py - margin_px), min(h, py + margin_px + 1)
    x1, x2 = max(0, px - margin_px), min(w, px + margin_px + 1)
    return bool(np.any(pitch_mask[y1:y2, x1:x2] > 0))


def draw_dashed_line(
    img: np.ndarray,
    p1: Point,
    p2: Point,
    color: Tuple[int, int, int],
    thickness: int = 2,
    dash_len: int = 8,
) -> None:
    """Desenha uma linha tracejada entre p1 e p2 para diferenciar estimativas."""
    dist = distance(p1, p2)
    if dist < 1.0:
        return
    steps = max(1, int(dist / dash_len))
    for i in range(0, steps, 2):
        t0 = i / steps
        t1 = min(1.0, (i + 1) / steps)
        q0 = (int(p1[0] + (p2[0] - p1[0]) * t0), int(p1[1] + (p2[1] - p1[1]) * t0))
        q1 = (int(p1[0] + (p2[0] - p1[0]) * t1), int(p1[1] + (p2[1] - p1[1]) * t1))
        cv2.line(img, q0, q1, color, thickness, cv2.LINE_AA)


def draw_label(
    img: np.ndarray,
    text: str,
    pos: Point,
    text_color: Tuple[int, int, int] = (245, 245, 245),
    bg_color: Optional[Tuple[int, int, int]] = (20, 20, 20),
    scale: float = 0.55,
    thickness: int = 1,
) -> None:
    """Desenha texto com fundo legivel para sobreposicao em video e figuras."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
    x, y = pos
    if bg_color is not None:
        cv2.rectangle(img, (x - 4, y - th - 5), (x + tw + 4, y + baseline + 3), bg_color, -1)
    cv2.putText(img, text, (x, y), font, scale, text_color, thickness, cv2.LINE_AA)
