"""Configuracoes, constantes e definicao dos trechos do TP2."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ClipConfig:
    """Define um trecho de video para ajuste ou avaliacao."""

    nome: str
    video_path: str
    start_frame: int
    end_frame: int
    descricao: str


# Trechos curtos selecionados em videos/original/0bfacc_0.mp4 (25 FPS, 750 quadros):
# - ajuste: passe horizontal na faixa intermediaria, com oclusao parcial no chute
#   e recepcao (util para calibrar ROI zoom da bola, Kalman e interpolacao).
# - avaliacao: passe diagonal nitido no terco direito, com perna do passador
#   bem visivel e variacao clara de profundidade entre passador e recebedor.
TRECHOS_PADRAO = {
    "ajuste": ClipConfig(
        nome="ajuste",
        video_path="videos/original/0bfacc_0.mp4",
        start_frame=158,
        end_frame=235,
        descricao="Trecho de ajuste (quadros 158-235): passe no meio-campo para direita.",
    ),
    "avaliacao": ClipConfig(
        nome="avaliacao",
        video_path="videos/original/0bfacc_0.mp4",
        start_frame=678,
        end_frame=749,
        descricao="Trecho de avaliacao (quadros 678-749): passe diagonal para recebedor mais proximo.",
    ),
}


# Modelos Ultralytics YOLO26 (pesos nano)
MODEL_DETECTION = "yolo26n.pt"
MODEL_POSE = "yolo26n-pose.pt"
MODEL_SEGMENTATION = "yolo26n-seg.pt"
MODEL_DEPTH = "yolo26n-depth.pt"
TRACKER_CONFIG = "configs/bytetrack_futebol.yaml"

# Classes COCO
PERSON_CLASS = 0
BALL_CLASS = 32

# Parametros de deteccao e rastreamento
DEFAULT_IMG_SIZE = 1280
DEFAULT_CONF_RAW = 0.12
PLAYER_CONF_MIN = 0.28
BALL_CONF_MIN = 0.14
BALL_MAX_SIZE_PX = 30.0
BALL_MIN_SIZE_PX = 4.0
BALL_ROI_CROP_SIZE = 448
BALL_ROI_IMG_SIZE = 640
BALL_MAX_JUMP_PX = 75.0
BALL_MAX_INTERP_GAP = 14

# Parametros de pose (COCO keypoints da parte inferior)
POSE_CONF_THRESH = 0.30
POSE_CROP_PAD = 65
POSE_IMG_SIZE = 320
LOWER_BODY_KEYPOINTS = {
    11: "Quadril Esq.",
    12: "Quadril Dir.",
    13: "Joelho Esq.",
    14: "Joelho Dir.",
    15: "Tornozelo Esq.",
    16: "Tornozelo Dir.",
}
POSE_CONNECTIONS = [
    (11, 13),
    (13, 15),
    (12, 14),
    (14, 16),
    (11, 12),
]

# Parametros de identificacao do passe
PASS_MIN_BALL_SPEED = 4.0       # px/quadro para caracterizar bola em trajeto de passe
PASS_MIN_FLIGHT_FRAMES = 5      # duracao minima em quadros entre saida e recepcao
PASS_MIN_DISTANCE_PX = 70.0     # deslocamento minimo da bola no passe
POSE_KICK_WINDOW = 10           # janela (+/- quadros) ao redor do chute para pose detalhada

# Cores BGR
COLOR_GREEN = (60, 210, 60)
COLOR_RED = (40, 40, 240)
COLOR_BLUE = (240, 140, 30)
COLOR_YELLOW = (0, 235, 255)
COLOR_CYAN = (255, 220, 40)
COLOR_ORANGE = (0, 145, 255)
COLOR_MAGENTA = (230, 50, 230)
COLOR_WHITE = (245, 245, 245)
COLOR_GRAY = (150, 150, 150)
COLOR_DARK = (25, 25, 25)
