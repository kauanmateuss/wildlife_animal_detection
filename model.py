import torchvision
import torch

from functools import partial   # Para criar funções parciais
from torchvision.models.detection import RetinaNet_ResNet50_FPN_V2_Weights  # para importar os pesos pré-treinados do modelo RetinaNet com backbone ResNet50 e FPN
from torchvision.models.detection.retinanet import RetinaNetClassificationHead    # para importar a cabeça de classificação do modelo RetinaNet
from config import NUM_CLASSES


# Funcao para criar o modelo RetinaNet com Backbone ResNet50 e FPN, usando pesos pré-treinados do COCO dataset, e ajustando a cabeça de classificação para o número de classes do nosso dataset
def create_model(num_classes=91):
    model = torchvision.models.detection.retinanet_resnet50_fpn_v2(weights=RetinaNet_ResNet50_FPN_V2_Weights.COCO_V1)

    # Substituindo a cabeça de classificação do modelo para o número de classes do nosso dataset
    num_anchors = model.head.classification_head.num_anchors

    model.head.classification_head = RetinaNetClassificationHead(in_channels=256, num_anchors=num_anchors, num_classes=num_classes, norm_layer=partial(torch.nn.GroupNorm, 32))

    return model
