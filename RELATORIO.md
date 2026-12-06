# Relatório Técnico — TP2: Replay de Futebol com OpenCV e YOLO26

## 1. Trechos Selecionados

Ambos os trechos foram extraídos do vídeo `videos/original/0bfacc_0.mp4` (`1920x1080`, `25.00 FPS`, `750` quadros no total), sem cortes de câmera durante a jogada:

| Finalidade | Arquivo de origem | Intervalo (quadros) | Duração | Descrição da jogada |
| :--- | :--- | :---: | :---: | :--- |
| **Trecho de Ajuste** | `videos/original/0bfacc_0.mp4` | `158` a `235` | `3.12 s` | Condução e passe horizontal no meio-campo para a direita, com oclusão parcial perto do chute e da recepção. |
| **Trecho de Avaliação** | `videos/original/0bfacc_0.mp4` | `678` a `749` | `2.88 s` | Passe diagonal limpo no terço direito do campo, com perna do passador visível e diferença nítida de distância até a câmera entre passador e recebedor. |

---

## 2. Melhorias Aplicadas à IA e Efeito no Trecho de Ajuste (Seção 5.1 e 5.2)

Durante os testes iniciais, foram observados três gargalos ao aplicar o detector genérico diretamente:
1. **Supressão da bola pelo ByteTrack**: como a bola mede cerca de `9` a `15 px` e desloca-se rápido entre quadros consecutivos, a sobreposição (IoU) entre quadros cai para `0`, fazendo o `mode=track` padrão descartar a maior parte das detecções da bola.
2. **Falsos positivos fora do campo**: pessoas na área técnica e detalhes na arquibancada/placas geravam caixas de `pessoa` e falsos positivos de `bola`.
3. **Baixa resolução relativa da bola e dos membros inferiores**: na imagem inteira `1920x1080`, a bola e a perna do passador ocupam poucos pixels.

**Soluções implementadas**:
- Separação entre **rastreamento ByteTrack (`persist=True`) apenas para jogadores dentro da máscara do gramado em HSV** (eliminando `1157` detecções fora de campo no trecho de ajuste e `950` no de avaliação) e **detecção dedicada da bola** com validação geométrica (tamanho máximo `30 px`, razão de aspecto) + **Filtro de Kalman 2D** + **recorte ROI dinâmico (`448x448` inferido em `imgsz=640`)**.
- **Interpolação linear** de lacunas internas curtas (`<= 14` quadros), diferenciada visualmente no replay por linha **tracejada ciano** e marcador **vazado (`BOLA (ESTIMADA)`)**, contra linha **amarela sólida** nas detecções reais.

**Comparação experimental no trecho de ajuste (`158–235`)**:

| Configuração no trecho de ajuste | Detecções reais da bola | Quadros interpolados | Quadros perdidos | Resultado do passe |
| :--- | :---: | :---: | :---: | :--- |
| `imgsz=640`, sem ROI dinâmica | `21 / 78` (`26.9%`) | `0` | `57` | `INCONCLUSIVO` (falha ao detectar saída) |
| `imgsz=1280` + ROI dinâmica + Kalman + interpolação | `66 / 78` (`84.6%`, `65` via ROI) | `12` | `0` | `CONCLUIDO` (`Q180 -> Q210`, `1.20 s`) |

---

## 3. Estimação de Pose e Reconhecimento do Gesto do Passe (Seção 5.3)

A estimação de pose (`yolo26n-pose.pt`) passou a rodar em **recorte ampliado limpo** ao redor do passador (`imgsz=320` com padding de `65 px`), evitando interferência visual das anotações desenhadas no replay e elevando a nitidez de quadril (`11, 12`), joelho (`13, 14`) e tornozelo (`15, 16`).

- No **trecho de avaliação (`678–749`)**, todas as `6` articulações inferiores mantiveram confiança `>= 0.30` na janela do chute (`0` pontos ocultos):
  - **1. Preparação (`Quadro 679`)**: joelho esquerdo flexionado em `167.1°` antes da extensão do chute (`momentos_pose/momento_1_preparacao.png`).
  - **2. Chute / Saída (`Quadro 683`)**: perna estendida (`176.9°`) com tornozelo esquerdo a `23.0 px` da bola logo no início do afastamento (`momentos_pose/momento_2_chute.png`).
  - **3. Finalização (`Quadro 686`)**: acompanhamento do movimento (`179.7°`) enquanto a bola já se afastou para `35.1 px` (`momentos_pose/momento_3_finalizacao.png`).

---

## 4. Segmentação de Instância: Caixa vs. Máscara (Seção 5.4)

Em `resultados/comparacoes/segmentacao_comparacao.png`, o mesmo quadro (`683` na avaliação e `180` no ajuste) é exibido com a caixa delimitadora e com a máscara do passador associada ao seu ID:
- No **Quadro `683` (Avaliação, Passador ID `4`)**: a caixa possui `1197 px`, enquanto a máscara exata do atleta ocupa `973 px` (`81.3%`). Os **`18.7%` restantes** dentro da caixa correspondem a pixels de **gramado ao redor das pernas, tronco e ombros**.
- No **Quadro `180` (Ajuste, Passador ID `2`)**: com as pernas mais abertas no gesto do chute, a caixa de `2135 px` inclui **`53.7%` de pixels de fundo/gramado** (`989 px` do jogador contra `1146 px` de gramado).

---

## 5. Profundidade Monocular nos Três Quadros-Chave (Seção 5.5)

O `yolo26n-depth.pt` foi executado nos três quadros-chave do trecho de avaliação (`683` saída, `713` trajeto e `744` recepção), calculando a mediana dentro da **máscara segmentada** de cada atleta:

| Quadro | Momento | ID Jogador | Papel | Método | IoU Máscara | Profundidade Mediana | Mais Próximo da Câmera |
| :---: | :--- | :---: | :--- | :--- | :---: | :---: | :---: |
| `683` | `saida` | `4` | `passador` | `mascara` | `0.814` | `9.239` | Não |
| `683` | `saida` | `10` | `recebedor` | `mascara` | `0.823` | `7.103` | **Sim** |
| `713` | `trajeto` | `4` | `passador` | `mascara` | `0.776` | `8.755` | Não |
| `713` | `trajeto` | `10` | `recebedor` | `mascara` | `0.739` | `6.352` | **Sim** |
| `744` | `recepcao` | `4` | `passador` | `mascara` | `0.852` | `8.213` | Não |
| `744` | `recepcao` | `10` | `recebedor` | `mascara` | `0.910` | `5.793` | **Sim** |

**Análise**: Em todos os três momentos, o **recebedor (ID `10`)** apresentou valores menores (mais próximo da câmera, na parte inferior-direita do gramado) do que o **passador (ID `4`)**, coerente com a geometria da câmera elevada. Como limitação observada nos mapas `depth_maps/depth_*.png`, por ser uma tomada aberta de estádio em que os atletas ocupam poucos pixels de altura, o modelo monocular suaviza o contorno dos jogadores junto ao gradiente de profundidade do gramado ao redor; além disso, sem calibração métrica da cena, os valores representam apenas profundidade relativa estimada.

---

## 6. Lógica de Identificação do Passe e Avaliação (Seção 5.6 e Seção 6)

O algoritmo combina a trajetória validada/interpolada da bola, os IDs persistentes dentro do campo e a distância aos pés (tornozelo da pose quando confiável, ou âncora inferior da caixa):
1. **Saída e Passador**: identifica o jogador dentro do raio de posse cuja distância à bola cresce monotonicamente nos quadros seguintes acompanhada de velocidade `>= 4.0 px/quadro`, refinando para o quadro de inflexão junto ao pé.
2. **Recepção e Recebedor**: após deslocamento mínimo (`70 px` e `>= 5` quadros), detecta o primeiro contato dentro do raio de recepção de outro atleta rastreado.
3. **Caso inconclusivo**: se a bola permanecer perdida ou sem contato válido nas janelas críticas, registra `INCONCLUSIVO` com o motivo explícito.

### Resultados no CSV (`resultados/resultados.csv`)

| Clipe | ID Passador | ID Recebedor | Quadro Saída | Quadro Recepção | Duração (s) | Resultado |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| `0bfacc_0.mp4 (ajuste: 158-235)` | `2` | `7` | `180` | `210` | `1.20` | `CONCLUIDO` |
| `0bfacc_0.mp4 (avaliacao: 678-749)` | `4` | `10` | `683` | `744` | `2.44` | `CONCLUIDO` |

*(Observação para a apresentação: antes de apresentar, conferir os quadros anotados manualmente quadro a quadro pelo grupo no trecho de avaliação e preencher a diferença exata em quadros para saída, recepção e duração na tabela de comparação manual.)*

---

## 7. Dificuldade Observada

Nos quadros iniciais do trecho de avaliação (`678` a `681`), a bola ficou **oculta** pelo corpo/perna do próprio passador antes da abertura do movimento do passe (`4` quadros perdidos registrados em `resumo_analise.json`). Como a bola reapareceu no quadro `682` ainda a `21.26 px` do tornozelo esquerdo antes da aceleração no quadro `683`, o sistema conseguiu recuperar a saída corretamente. Já em situações em que a oclusão ocorre no meio do trajeto ou perto da recepção (como nos quadros `169–172` e `206–212` do trecho de ajuste), a combinação de **ROI dinâmica** e **interpolação linear** evitou que o passe fosse perdido, diferenciando visualmente as estimativas no vídeo final.
