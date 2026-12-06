from ultralytics import YOLO

# Carregar modelo nano
model = YOLO("yolo26n.pt")

print("YOLO carregado com sucesso!")