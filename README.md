# TP2 — Replay de Futebol com OpenCV e Ultralytics YOLO26

Programa em Python desenvolvido com OpenCV e Ultralytics YOLO26 para análise automatizada de passes no futebol, integrando:
- **Detecção de jogadores e bola** com filtragem de gramado em HSV e **ROI dinâmica guiada por Filtro de Kalman 2D** para objetos pequenos;
- **Rastreamento multi-objeto** dos atletas com ByteTrack (`persist=True`) e interpolação de lacunas curtas da trajetória da bola;
- **Estimação de pose** dos membros inferiores do passador em recorte ampliado (quadril, joelho e tornozelo), com identificação de **preparação, chute e finalização** e sinalização de pontos ocultos/baixa confiança;
- **Segmentação de instâncias** associada ao ID do passador e do recebedor;
- **Estimativa de profundidade monocular** em três quadros-chave (saída, trajeto e recepção) utilizando a mediana dentro da máscara de cada atleta.

---

## Ambiente e Versões Utilizadas

- **Python**: 3.12
- **Ultralytics**: `8.4.227`
- **PyTorch**: `2.9.1+cpu`
- **OpenCV**: `4.12.0`
- **Pesos YOLO26 (nano)**:
  - Detecção e rastreamento: `yolo26n.pt`
  - Estimação de pose: `yolo26n-pose.pt`
  - Segmentação de instâncias: `yolo26n-seg.pt`
  - Profundidade monocular: `yolo26n-depth.pt`
- **Rastreador**: ByteTrack configurado em [`configs/bytetrack_futebol.yaml`](configs/bytetrack_futebol.yaml):
  - `tracker_type: bytetrack`
  - `track_high_thresh: 0.25`
  - `track_low_thresh: 0.10`
  - `new_track_thresh: 0.25`
  - `track_buffer: 45`
  - `match_thresh: 0.85`
  - `fuse_score: True`

---

## Instalação

```bash
pip install -r requirements.txt
```

---

## Execução

Executar o pipeline completo nos dois trechos padrão (`ajuste` e `avaliacao`) de `videos/original/0bfacc_0.mp4`:

```bash
python main.py --trecho todos
```

Executar apenas um trecho específico:

```bash
python main.py --trecho ajuste
python main.py --trecho avaliacao
```

Executar em um intervalo customizado ou testar ablações de parâmetros (como resolução e ROI da bola):

```bash
python main.py --video videos/original/0bfacc_0.mp4 --inicio 678 --fim 749 --imgsz 1280 --conf 0.12
python main.py --trecho ajuste --sem-roi-bola --imgsz 640 --output-dir resultados/teste_640
```

---

## Estrutura de Arquivos e Saídas

- `main.py`: Orquestrador CLI do pipeline.
- `src/config.py`: Parâmetros, classes COCO e definição dos trechos padrão.
- `src/geometry.py`: Máscara do gramado em HSV, IoU, distâncias, ângulos e desenho auxiliar.
- `src/ball_tracker.py`: Detecção da bola com ROI dinâmica, Kalman 2D, filtragem de outliers e interpolação.
- `src/pose_analyzer.py`: Estimação de pose por recorte ampliado e cinemática dos três momentos do chute.
- `src/pass_detector.py`: Identificação de passador, saída, recebedor, recepção, duração e casos inconclusivos.
- `src/depth_seg.py`: Segmentação, comparação Caixa vs Máscara e mapas de profundidade monocular.
- `src/renderer.py`: Geração do vídeo MP4 anotado e cartões dos três momentos da pose.
- `resultados/`:
  - `replay_anotado.mp4`: Replay anotado do trecho de avaliação (com numeração original de quadros).
  - `resultados.csv`: Tabela consolidada com colunas `clipe,id_passador,id_recebedor,quadro_saida,quadro_recepcao,duracao_segundos,resultado`.
  - `profundidade.csv`: Estimativas medianas de profundidade do passador e recebedor nos 3 quadros-chave.
  - `rgb_frames/` e `depth_maps/`: Quadros RGB e mapas de profundidade coloridos (`COLORMAP_TURBO`).
  - `comparacoes/`: Comparações lado a lado (RGB vs Profundidade e Caixa Delimitadora vs Máscara).
  - `momentos_pose/`: Registros visuais de Preparação, Chute e Finalização.
  - `ajuste/` e `avaliacao/`: Saídas separadas para cada trecho.
