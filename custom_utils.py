# Contem classes e Funções auxiliares para manter nosso código de treinamento mais organizado
import torch
import cv2
import numpy as np
import albumentations as A      # Lib para aumentacao dos dados, como rotacao, flip, blur
# import matplotlib.pyplot as plt

from albumentations.pytorch import ToTensorV2
from config import CLASSES, DEVICE, BATCH_SIZE

# Configurando o estilo dos graficos do matplotlib
#plt.style.use("ggplot")

class Averager:

    """
    Classe para calcular a media de um conjunto de valores

    """

    # definindo o construtor da classe
    def __init__(self):
        self.current_total = 0.0
        self.iterations = 0.0

    # metodo para atualizar a media com um novo valor
    def send(self, value):
        self.current_total += value
        self.iterations += 1

    # metodo para retornar o valor atual da media
    # property é um decorador que permite acessar o método como se fosse um atributo
    @property
    def value(self):
        if self.iterations == 0:
            return 0
        else:
            return self.current_total / self.iterations
        
    # metodo para resetar os valores da media
    def reset(self):
        self.current_total = 0.0
        self.iterations = 0.0


class SaveBestModel:
    """
    Classe para salvar o melhor modelo durante o treinamento com base na metrica mAP
    """

    def __init__(self, best_valid_map=float(0)):
        self.best_valid_map = best_valid_map

    # metodo para verificar se o modelo atual é melhor que o melhor modelo salvo e, se for, salva o modelo
    def __call__(self, model, current_valid_map, epoch, OUT_DIR):
        # verifico se o map atual é melhor que o melhor map salvo
        if current_valid_map > self.best_valid_map:
            self.best_valid_map = current_valid_map # atualizo o melhor map salvo

            print(f"\nBest validation mAP: {self.best_valid_map}")
            print(f"SAVING BEST MODEL FOR EPOCH: {epoch+1}\n") # epoch+1 porque o epoch começa do 0

            # Salvando o modelo usando torch.save, salvamos o estado do modelo e a época atual para poder retomar o treinamento se necessário
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                },

                f"{OUT_DIR}/best_model.pth",
            )


def collate_fn(batch):
    """
    Funcao para processar os dados do batch durante o treinamento, para lidar com imagens de tamanhos diferentes
    e outras diferenças

    """

    # Retornando os dados do batch como tuplas de imagens e alvos, usando zip para separar as imagens e os alvos em listas distintas
    return tuple(zip(*batch))



# Funcao de Data Augmentation para o treinamento
def get_train_transform():

    """
    Funcao para definir as transformações de dados a serem aplicadas durante o treinamento, como redimensionamento, normalização e outros
    """

    # retornar as transformações usando a biblioteca albumentations, que é uma biblioteca popular para aumentação de dados em visão computacional
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),            # Aplicar flip horizontal com prob de 50%
            A.VerticalFlip(p=0.5),              # Aplicar flip vertical com prob de 50%
            A.Rotate(limit=45),                 # Aplicar rotacao aleatoria entre -45 e 45 graus
            A.Blur(blur_limit=3, p=0.2),        # Aplicar blur com prob de 20% e limite de kernel de 3
            A.MotionBlur(blur_limit=3, p=0.1),  # motion_blur é um tipo de blur que simula o movimento da camera
            A.MedianBlur(blur_limit=3, p=0.1),  # median blur e um tipo de blur que substitui cada pixel pelo valor mediano dos pixels vizinhos
            
            # atributo de brightness_limit e contrast_limit define o limite de aumento ou diminuição do brilho e contraste
            A.RandomBrightnessContrast(
                brightness_limit=0.2,
                contrast_limit=0.2,
                p=0.3
            ),
            
            # transformacao de cor que altera o brilho, contraste, saturacao e matiz da imagem
            A.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.2,
                p=0.3
            ),

            A.RandomScale(scale_limit=0.2, p=0.3), # Aplicar escala aleatoria com limite de 20% e prob de 30%
            ToTensorV2(p=1.0),      # Converter a imagem para tensor
        ],

        bbox_params={"format": "pascal_voc", "label_fields": ["labels"]},
    )


# Funcao de data augmentation para a validacao, que geralmente é mais simples do que a de treinamento
def get_valid_transform():
    """
    Funcao para definir as transformações de dados aplicadas durante a validação, que geralmente são mais simples do que as transformações de treinamento

    """

    return A.Compose(
        [
            ToTensorV2(p=1.0),
        ],

        bbox_params={"format": "pascal_voc", "label_fields": ["labels"]},
    )


# Funcao para salvar o modelo durante o treinamento, salvando o estado do modelo e do otimizador
def save_model(epoch, model, optimizer):

    """
    Funcao para salvar o modelo durante o treinamento, salvando o estado do modelo e do otimizador

    """
    
    torch.save(
        {
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),     # salvando o estado do modelo, que inclui os pesos e as biases
            "optimizer_state_dict": optimizer.state_dict(),  # Salvando o estado do otimizador
        },

        # 
        "outputs/model.pth",
    )



# def show_tranformed_image(train_loader):
#     """
#     Visualize transformed images from the `train_loader` for debugging.
#     Only runs if `VISUALIZE_TRANSFORMED_IMAGES = True` in config.py.
#     """
#     if len(train_loader) > 0:
#         for i in range(2):
#             images, targets = next(iter(train_loader))
#             images = list(image.to(DEVICE) for image in images)

#             targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]
#             for i in range(len(images)):
#                 if len(targets[i]["boxes"]) == 0:
#                     continue
#                 boxes = targets[i]["boxes"].cpu().numpy().astype(np.int32)
#                 labels = targets[i]["labels"].cpu().numpy().astype(np.int32)
#                 sample = images[i].permute(1, 2, 0).cpu().numpy()
#                 sample = cv2.cvtColor(sample, cv2.COLOR_RGB2BGR)

#                 for box_num, box in enumerate(boxes):
#                     cv2.rectangle(sample, (box[0], box[1]), (box[2], box[3]), (0, 0, 255), 2)
#                     cv2.putText(
#                         sample,
#                         CLASSES[labels[box_num]],
#                         (box[0], box[1] - 10),
#                         cv2.FONT_HERSHEY_SIMPLEX,
#                         1.0,
#                         (0, 0, 255),
#                         2,
#                     )
#                 cv2.imshow("Transformed image", sample)
#                 cv2.waitKey(0)
#                 cv2.destroyAllWindows()





# Funcao para salvar o gráfico de perda de treinamento e mAP durante o treinamento, para monitorar o desempenho do modelo
# def save_loss_plot(OUT_DIR, train_loss_list, x_label="iterations", y_label="train loss", save_name="train_loss"):
#     """
#     Saves the training loss curve.
#     """
#     plt.figure(figsize=(10, 7))
#     plt.plot(train_loss_list, color="tab:blue")
#     plt.xlabel(x_label)
#     plt.ylabel(y_label)
#     plt.savefig(f"{OUT_DIR}/{save_name}.png")
#     # plt.close()
#     print("SAVING PLOTS COMPLETE...")


# def save_mAP(OUT_DIR, map_05, map):
#     """
#     Saves the mAP@0.5 and mAP@0.5:0.95 curves per epoch.
#     """
#     plt.figure(figsize=(10, 7))
#     plt.plot(map_05, color="tab:orange", linestyle="-", label="mAP@0.5")
#     plt.plot(map, color="tab:red", linestyle="-", label="mAP@0.5:0.95")
#     plt.xlabel("Epochs")
#     plt.ylabel("mAP")
#     plt.legend()
#     plt.savefig(f"{OUT_DIR}/map.png")
#     # plt.close()
#     print("SAVING mAP PLOTS COMPLETE...")

