"""Deteccao aprimorada e rastreamento da bola com Filtro de Kalman, ROI dinamica e interpolacao."""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np

from .config import (
    BALL_CLASS,
    BALL_CONF_MIN,
    BALL_MAX_INTERP_GAP,
    BALL_MAX_JUMP_PX,
    BALL_MAX_SIZE_PX,
    BALL_MIN_SIZE_PX,
    BALL_ROI_CROP_SIZE,
    BALL_ROI_IMG_SIZE,
)
from .geometry import bbox_center, distance, is_inside_pitch


@dataclass
class BallFrameState:
    """Estado da bola em um quadro especifico."""

    frame: int
    x: Optional[float]
    y: Optional[float]
    box: Optional[List[float]]
    conf: float
    status: str  # "detectada", "interpolada", "perdida"
    source: str  # "roi", "full", "interpolacao", "nenhuma"
    raw_candidates: int = 0
    filtered_outliers: int = 0


class BallTracker:
    """
    Rastreador dedicado para bola pequena em campo aberto.
    Combina deteccao em recorte ampliado (ROI) guiada por Filtro de Kalman 2D,
    filtragem geometrica/cinematica de falsos positivos e interpolacao de lacunas.
    """

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        conf_thresh: float = BALL_CONF_MIN,
        full_imgsz: int = 1280,
        use_roi_zoom: bool = True,
        device: object = "cpu",
    ) -> None:
        self.width = frame_width
        self.height = frame_height
        self.conf_thresh = conf_thresh
        self.full_imgsz = full_imgsz
        self.use_roi_zoom = use_roi_zoom
        self.device = device

        self.kf = self._create_kalman()
        self.initialized = False
        self.missed_streak = 0
        self.last_pos: Optional[Tuple[float, float]] = None

    @staticmethod
    def _create_kalman() -> cv2.KalmanFilter:
        kf = cv2.KalmanFilter(4, 2)
        kf.transitionMatrix = np.array(
            [[1, 0, 1, 0], [0, 1, 0, 1], [0, 0, 1, 0], [0, 0, 0, 1]],
            dtype=np.float32,
        )
        kf.measurementMatrix = np.array(
            [[1, 0, 0, 0], [0, 1, 0, 0]],
            dtype=np.float32,
        )
        kf.processNoiseCov = np.diag([4.0, 4.0, 12.0, 12.0]).astype(np.float32)
        kf.measurementNoiseCov = np.diag([6.0, 6.0]).astype(np.float32)
        kf.errorCovPost = np.eye(4, dtype=np.float32) * 50.0
        return kf

    def _predict_position(self) -> Optional[Tuple[float, float]]:
        if not self.initialized:
            return None
        pred = self.kf.predict()
        return (float(pred[0, 0]), float(pred[1, 0]))

    def _update_kalman(self, x: float, y: float) -> None:
        meas = np.array([[np.float32(x)], [np.float32(y)]])
        if not self.initialized:
            self.kf.statePre = np.array([[x], [y], [0.0], [0.0]], dtype=np.float32)
            self.kf.statePost = np.array([[x], [y], [0.0], [0.0]], dtype=np.float32)
            self.initialized = True
        else:
            self.kf.correct(meas)
        self.last_pos = (x, y)
        self.missed_streak = 0

    def _extract_valid_candidates(
        self,
        result: object,
        pitch_mask: Optional[np.ndarray],
        offset_xy: Tuple[int, int] = (0, 0),
    ) -> Tuple[List[Tuple[float, float, List[float], float]], int, int]:
        if result.boxes is None or len(result.boxes) == 0:
            return [], 0, 0

        boxes = result.boxes.xyxy.cpu().numpy()
        classes = result.boxes.cls.cpu().numpy()
        confs = result.boxes.conf.cpu().numpy()

        ox, oy = offset_xy
        valid = []
        raw_count = 0
        outlier_count = 0

        for box, cls, conf in zip(boxes, classes, confs):
            if int(cls) != BALL_CLASS:
                continue
            raw_count += 1
            x1, y1, x2, y2 = float(box[0] + ox), float(box[1] + oy), float(box[2] + ox), float(box[3] + oy)
            w, h = x2 - x1, y2 - y1
            if w < BALL_MIN_SIZE_PX or h < BALL_MIN_SIZE_PX or w > BALL_MAX_SIZE_PX or h > BALL_MAX_SIZE_PX:
                outlier_count += 1
                continue
            aspect = w / max(h, 1e-5)
            if aspect < 0.45 or aspect > 2.2:
                outlier_count += 1
                continue
            cx, cy = bbox_center((x1, y1, x2, y2))
            if not is_inside_pitch((cx, cy), pitch_mask, margin_px=10):
                outlier_count += 1
                continue
            valid.append((cx, cy, [x1, y1, x2, y2], float(conf)))

        return valid, raw_count, outlier_count

    def _select_best_candidate(
        self,
        candidates: List[Tuple[float, float, List[float], float]],
        predicted_pos: Optional[Tuple[float, float]],
    ) -> Tuple[Optional[Tuple[float, float, List[float], float]], int]:
        if not candidates:
            return None, 0

        if predicted_pos is None or self.missed_streak > 10:
            best = max(candidates, key=lambda c: c[3])
            return best, 0

        max_gate = BALL_MAX_JUMP_PX * (1.0 + 0.35 * min(self.missed_streak, 4))
        in_gate = []
        rejected = 0
        for cand in candidates:
            d = distance((cand[0], cand[1]), predicted_pos)
            if d <= max_gate:
                score = cand[3] - 0.004 * d
                in_gate.append((score, cand))
            else:
                rejected += 1

        if not in_gate:
            return None, rejected

        in_gate.sort(key=lambda item: item[0], reverse=True)
        return in_gate[0][1], rejected

    def detect_frame(
        self,
        detector: object,
        frame_original: np.ndarray,
        frame_idx: int,
        pitch_mask: Optional[np.ndarray],
        fallback_anchor: Optional[Tuple[float, float]] = None,
    ) -> BallFrameState:
        """Detecta a bola em um quadro usando ROI dinamica guiada por Kalman e fallback global."""
        predicted = self._predict_position()
        anchor = predicted or self.last_pos or fallback_anchor

        raw_total = 0
        outliers_total = 0
        chosen = None
        source = "nenhuma"

        # 1. Tentativa focada por ROI ampliada (maior resolucao efetiva para bola pequena)
        if self.use_roi_zoom and anchor is not None and self.missed_streak < 8:
            half = BALL_ROI_CROP_SIZE // 2
            cx_a, cy_a = int(round(anchor[0])), int(round(anchor[1]))
            x1 = max(0, cx_a - half)
            y1 = max(0, cy_a - half)
            x2 = min(self.width, x1 + BALL_ROI_CROP_SIZE)
            y2 = min(self.height, y1 + BALL_ROI_CROP_SIZE)
            x1 = max(0, x2 - BALL_ROI_CROP_SIZE)
            y1 = max(0, y2 - BALL_ROI_CROP_SIZE)

            crop = frame_original[y1:y2, x1:x2]
            roi_res = detector.predict(
                crop,
                imgsz=BALL_ROI_IMG_SIZE,
                conf=max(0.10, self.conf_thresh - 0.03),
                classes=[BALL_CLASS],
                device=self.device,
                verbose=False,
            )[0]
            cands, raw_c, out_c = self._extract_valid_candidates(roi_res, pitch_mask, (x1, y1))
            raw_total += raw_c
            outliers_total += out_c
            chosen, gate_rej = self._select_best_candidate(cands, predicted)
            outliers_total += gate_rej
            if chosen is not None:
                source = "roi"

        # 2. Fallback para o quadro completo se a ROI nao encontrou ou perdeu a trilha
        if chosen is None:
            full_res = detector.predict(
                frame_original,
                imgsz=self.full_imgsz,
                conf=self.conf_thresh,
                classes=[BALL_CLASS],
                device=self.device,
                verbose=False,
            )[0]
            cands, raw_c, out_c = self._extract_valid_candidates(full_res, pitch_mask, (0, 0))
            raw_total += raw_c
            outliers_total += out_c
            chosen, gate_rej = self._select_best_candidate(cands, predicted)
            outliers_total += gate_rej
            if chosen is not None:
                source = "full"

        if chosen is not None:
            bx, by, bbox, bconf = chosen
            self._update_kalman(bx, by)
            return BallFrameState(
                frame=frame_idx,
                x=bx,
                y=by,
                box=bbox,
                conf=bconf,
                status="detectada",
                source=source,
                raw_candidates=raw_total,
                filtered_outliers=outliers_total,
            )

        self.missed_streak += 1
        return BallFrameState(
            frame=frame_idx,
            x=None,
            y=None,
            box=None,
            conf=0.0,
            status="perdida",
            source="nenhuma",
            raw_candidates=raw_total,
            filtered_outliers=outliers_total,
        )


def interpolate_ball_trajectory(
    states: List[BallFrameState],
    max_gap: int = BALL_MAX_INTERP_GAP,
) -> Dict[int, BallFrameState]:
    """
    Preenche lacunas internas curtas (<= max_gap quadros) na trajetoria da bola
    por interpolacao linear, mantendo marcacao explicita entre detectada e interpolada.
    """
    ordered = sorted(states, key=lambda s: s.frame)
    by_frame: Dict[int, BallFrameState] = {s.frame: s for s in ordered}
    detected = [s for s in ordered if s.status == "detectada" and s.x is not None and s.y is not None]

    for i in range(len(detected) - 1):
        s0 = detected[i]
        s1 = detected[i + 1]
        gap = s1.frame - s0.frame - 1
        if 0 < gap <= max_gap:
            for f in range(s0.frame + 1, s1.frame):
                alpha = (f - s0.frame) / float(s1.frame - s0.frame)
                ix = float(s0.x + alpha * (s1.x - s0.x))
                iy = float(s0.y + alpha * (s1.y - s0.y))
                prev = by_frame[f]
                by_frame[f] = BallFrameState(
                    frame=f,
                    x=ix,
                    y=iy,
                    box=None,
                    conf=0.0,
                    status="interpolada",
                    source="interpolacao",
                    raw_candidates=prev.raw_candidates,
                    filtered_outliers=prev.filtered_outliers,
                )
    return by_frame
