
import cv2
import os

# Caminho do vídeo
VIDEO_PATH = "videos/original/0bfacc_0.mp4"

print("=" * 45)
print("     TP2 - ANALISE DE FUTEBOL")
print("=" * 45)

# Verifica se o arquivo existe
if not os.path.exists(VIDEO_PATH):
    print("[ERRO] Video nao encontrado!")
    print("Verifique o caminho:", VIDEO_PATH)
    exit()

# Abre o vídeo
cv2.namedWindow("TP2 - Video Original", cv2.WINDOW_NORMAL)

video = cv2.VideoCapture(VIDEO_PATH)

if not video.isOpened():
    print("[ERRO] Nao foi possivel abrir o video.")
    exit()

# Obtém informações do vídeo
fps = video.get(cv2.CAP_PROP_FPS)
largura = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
altura = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
total_quadros = int(video.get(cv2.CAP_PROP_FRAME_COUNT))

duracao = total_quadros / fps if fps > 0 else 0

print("\n[VIDEO CARREGADO COM SUCESSO]")
print(f"Resolucao: {largura}x{altura}")
print(f"FPS: {fps:.2f}")
print(f"Total de quadros: {total_quadros}")
print(f"Duracao: {duracao:.2f} segundos")

print("\nPressione ESC para fechar o video.")

# Exibe o vídeo
while True:
    sucesso, quadro = video.read()

    if not sucesso:
        break

    cv2.imshow("TP2 - Video Original", quadro)

    if cv2.waitKey(1) & 0xFF == 27:
        break

video.release()
cv2.destroyAllWindows()

print("\n[FINALIZADO]")
