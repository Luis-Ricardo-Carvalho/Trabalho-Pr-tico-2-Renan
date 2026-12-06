"""Testes unitarios da logica geometrica, interpolacao da bola e deteccao de passe."""

import unittest

from src.ball_tracker import BallFrameState, interpolate_ball_trajectory
from src.geometry import bbox_iou, compute_angle
from src.pass_detector import detect_pass_event


class PipelineLogicTests(unittest.TestCase):
    def test_bbox_iou_and_knee_angle(self):
        self.assertAlmostEqual(bbox_iou([0, 0, 10, 10], [0, 0, 10, 10]), 1.0)
        self.assertAlmostEqual(bbox_iou([0, 0, 10, 10], [20, 20, 30, 30]), 0.0)
        self.assertAlmostEqual(compute_angle((0, 0), (0, 10), (10, 10)), 90.0, places=3)

    def test_ball_interpolation_marks_estimated_frames(self):
        states = [
            BallFrameState(frame=10, x=100.0, y=200.0, box=[95, 195, 105, 205], conf=0.6, status="detectada", source="roi"),
            BallFrameState(frame=11, x=None, y=None, box=None, conf=0.0, status="perdida", source="nenhuma"),
            BallFrameState(frame=12, x=None, y=None, box=None, conf=0.0, status="perdida", source="nenhuma"),
            BallFrameState(frame=13, x=130.0, y=230.0, box=[125, 225, 135, 235], conf=0.7, status="detectada", source="roi"),
        ]
        by_frame = interpolate_ball_trajectory(states, max_gap=5)
        self.assertEqual(by_frame[11].status, "interpolada")
        self.assertEqual(by_frame[12].status, "interpolada")
        self.assertAlmostEqual(by_frame[11].x, 110.0)
        self.assertAlmostEqual(by_frame[12].y, 220.0)

    def test_pass_detection_synthetic_pass_and_inconclusive(self):
        # Passe sintetico do jogador ID 1 (em x=100, y=200) para ID 2 (em x=320, y=200)
        players = {}
        ball_states = []
        for f in range(0, 25):
            players[f] = {
                1: [85.0, 120.0, 115.0, 205.0],
                2: [305.0, 120.0, 335.0, 205.0],
            }
            if f <= 5:
                bx, by = 100.0 + f * 2.0, 195.0
            elif f <= 18:
                t = (f - 5) / 13.0
                bx, by = 110.0 + t * 210.0, 195.0
            else:
                bx, by = 320.0, 195.0
            ball_states.append(
                BallFrameState(frame=f, x=bx, y=by, box=[bx - 5, by - 5, bx + 5, by + 5], conf=0.8, status="detectada", source="roi")
            )

        res = detect_pass_event({s.frame: s for s in ball_states}, players, fps=25.0)
        self.assertEqual(res.status, "CONCLUIDO")
        self.assertEqual(res.passer_id, 1)
        self.assertEqual(res.receiver_id, 2)
        self.assertIsNotNone(res.release_frame)
        self.assertIsNotNone(res.reception_frame)
        self.assertGreater(res.duration_seconds, 0.0)

        # Caso inconclusivo com poucas deteccoes
        res_inc = detect_pass_event({s.frame: s for s in ball_states[:3]}, players, fps=25.0)
        self.assertEqual(res_inc.status, "INCONCLUSIVO")


if __name__ == "__main__":
    unittest.main()
