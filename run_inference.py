import torch
import cv2
import time
import numpy as np
from config import DEVICE, CLASSES, RESIZE_TO
from model import create_model


# Caminho para o vídeo de entrada e onde salvar a saída
INPUT_VIDEO = "video_teste.mp4"
OUTPUT_VIDEO = "resultado_video.mp4"

# Caminho para os pesos do modelo treinado
MODEL_WEIGHTS = "outputs/best_model.pth" 

# Limite de confiança (Score). O modelo só desenhará caixas com confiança maior que esse valor
CONFIDENCE_THRESHOLD = 0.50 

# Cores aleatórias para cada classe (para desenhar as caixas)
COLORS = np.random.uniform(0, 255, size=(len(CLASSES), 3))

def main():
    print(f"Carregando modelo no dispositivo: {DEVICE}...")
    
    # Instanciar o modelo e carregar os pesos treinados
    model = create_model(num_classes=len(CLASSES))
    
    # Carregando o estado do modelo
    checkpoint = torch.load(MODEL_WEIGHTS, map_location=DEVICE)
    if "model_state_dict" in checkpoint:
        model.load_state_dict(checkpoint["model_state_dict"])
    else:
        model.load_state_dict(checkpoint)
        
    model.to(DEVICE)
    model.eval() # Modo de avaliação

    # Configurar o OpenCV para ler o vídeo
    cap = cv2.VideoCapture(INPUT_VIDEO)
    if not cap.isOpened():
        print(f"Erro ao abrir o vídeo: {INPUT_VIDEO}")
        return

    # Pegando as propriedades do vídeo original
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))

    # Configurando o OpenCV para salvar o novo vídeo
    # O codec mp4v é padrão para arquivos .mp4
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (frame_width, frame_height))

    print(f"Iniciando inferência no vídeo ({frame_width}x{frame_height} @ {fps} FPS)...")
    
    frames_processados = 0
    start_time = time.time()

    # Loop passando por cada frame do vídeo
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break # Fim do vídeo

        # Guarda o frame original para desenhar nele depois
        orig_frame = frame.copy()

        # Pre processamento do frame
        # Converte BGR (OpenCV) para RGB e redimensiona para o tamanho que o modelo espera
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (RESIZE_TO, RESIZE_TO))
        
        # Normaliza (0 a 1) e converte para Tensor PyTorch
        image = image.astype(np.float32) / 255.0

        # PyTorch espera o formato [Canais, Altura, Largura]
        image = np.transpose(image, (2, 0, 1))
        
        # Adiciona a dimensão do Batch (Lote) e manda pra GPU
        # Formato final: [1, 3, RESIZE_TO, RESIZE_TO]
        image_tensor = torch.tensor(image, dtype=torch.float32).unsqueeze(0).to(DEVICE)

        # Fazendo a inferência com o modelo
        with torch.no_grad():
            outputs = model(image_tensor)
        
        # Pegando as saídas do primeiro (e único) item do batch
        outputs = outputs[0]
        boxes = outputs['boxes'].cpu().numpy()
        scores = outputs['scores'].cpu().numpy()
        labels = outputs['labels'].cpu().numpy()

        # Fazendo o pos processamento e desenho
        # Filtra as predições pela confiança mínima estipulada
        valid_indices = np.where(scores >= CONFIDENCE_THRESHOLD)[0]

        for i in valid_indices:
            box = boxes[i]
            score = scores[i]
            label = labels[i]
            class_name = CLASSES[label]
            color = COLORS[label]

            # As caixas saem nas coordenadas do tamanho redimensionado (ex: 512x512).
            # Precisamos redimensionar essas caixas de volta para o tamanho original do vídeo (ex: 1920x1080)
            xmin = int(box[0] * (frame_width / RESIZE_TO))
            ymin = int(box[1] * (frame_height / RESIZE_TO))
            xmax = int(box[2] * (frame_width / RESIZE_TO))
            ymax = int(box[3] * (frame_height / RESIZE_TO))

            # Desenhando o retângulo da caixa
            cv2.rectangle(orig_frame, (xmin, ymin), (xmax, ymax), color, 2)
            
            # Preparando o texto com a classe e a porcentagem de confiança
            text = f"{class_name}: {score*100:.1f}%"
            
            # Desenhando o fundo escuro para o texto ficar legível
            (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(orig_frame, (xmin, ymin - 25), (xmin + tw, ymin), color, -1)
            
            # Desenhando o texto
            cv2.putText(orig_frame, text, (xmin, ymin - 5), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        # Escreve o frame processado no arquivo de vídeo de saída
        out.write(orig_frame)
        
        frames_processados += 1
        if frames_processados % 30 == 0:
            print(f"Processados {frames_processados} frames...")


    # Finalizando e liberando recursos
    end_time = time.time()
    cap.release()
    out.release()
    
    fps_medio = frames_processados / (end_time - start_time)
    print(f"\nVídeo finalizado e salvo em: {OUTPUT_VIDEO}")
    print(f"Total de frames processados: {frames_processados}")
    print(f"Velocidade média de inferência: {fps_medio:.2f} FPS")


# Ponto de entrada do script
if __name__ == "__main__":
    main()