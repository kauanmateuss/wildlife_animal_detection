import torch

# definindo as constantes de configuracao
BATCH_SIZE = 8      # Aumentar ou diminuir de acordo com a capacidade da GPU
RESIZE_TO = 640     # Redimensionar as imagens para 640x640
NUM_EPOCHS = 60     # Quantidade de iterações no treinamento
NUM_WORKERS = 4     # Número de subprocessos para carregar os dados (ajuste conforme a CPU)

DEVICE = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu") # Definindo o dispositivo de processamento

# Definindo os Caminhos (path)
TRAIN_DIR = "data/train"
VAL_DIR = "data/val"

CLASSES = ["__background__", "buffalo", "elephant", "rhino", "zebra"] # Lista de classes do dataset (incluindo a classe de fundo)
NUM_CLASSES = len(CLASSES) 

# Flag para visualizar as imagens transformadas durante o treinamento (ajuda a verificar se as transformações estão corretas)
VISUALIZE_TRANSFORMED_IMAGES = True

# Local para salvar o modelo e visualizacoes
OUTPUT_DIR = "outputs"
