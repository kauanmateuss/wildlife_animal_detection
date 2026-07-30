import torch
import time
import os

from config import (
    DEVICE,
    NUM_EPOCHS,
    NUM_CLASSES,
    TRAIN_DIR,
    VAL_DIR,
    OUTPUT_DIR,
    NUM_WORKERS,
)

from torch.utils.tensorboard import SummaryWriter

from model import create_model
from custom_utils import Averager, SaveBestModel, save_model
from tqdm.auto import tqdm
from dataset import create_train_dataset, create_train_loader, create_valid_dataset, create_valid_loader
from torch.optim.lr_scheduler import StepLR, ReduceLROnPlateau # Para ajustar a taxa de aprendizado durante o treinamento
from torchmetrics.detection.mean_ap import MeanAveragePrecision # Para calcular o mAP durante o treinamento


# definindo o estilo das plotagens do matplotlib
# plt.style.use("ggplot") 


seed = 42   # Definindo a semente para reprodutibilidade
torch.manual_seed(seed) 
torch.cuda.manual_seed(seed)
torch.cuda.manual_seed_all(seed)

# Funcao para treinar o modelo
def train(train_loader, model):
    print("Training")
    model.train()

    # Barra de progresso para mostrar o andamento do treinamento
    prog_bar = tqdm(train_loader, total=len(train_loader))

    # Loop de treino
    for images, data in enumerate(prog_bar):
        # zerando os gradientes do otimizador
        optimizer.zero_grad()

        images, targets = data    # Pegando imagem e labels do data loader

        # Colocando imagem e labels no dispositivo de processamento
        images = list(image.to(DEVICE) for image in images)
        targets = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]
        loss_dict = model(images, targets)

        losses = sum(loss for loss in loss_dict.values())
        loss_value = losses.item()

        train_loss_hist.send(loss_value)

        losses.backward()   # Calculando os gradientes
        optimizer.step()    # Atualizando os pesos do modelo com base nos gradientes calculados

        # Atualizando a barra de progresso com a perda atual
        prog_bar.set_description(desc=f"Loss: {loss_value:.4f}")

    return loss_value


# Funcao para validar o modelo sem calcular gradientes
def validate(valid_loader, model, metric):
    print("Validating")
    model.eval()

    prog_bar = tqdm(valid_loader, total=len(valid_loader))
    target = []
    preds = []

    metric.reset() # Resetando a métrica de avaliação antes de calcular o mAP

    for i, data in enumerate(prog_bar):
        images, targets = data

        images = list(image.to(DEVICE) for image in images)
        labels = [{k: v.to(DEVICE) for k, v in t.items()} for t in targets]

        # Calculando as predicoes do modelo sem calcular gradientes
        with torch.no_grad():
            outputs = model(images)

        # atualizando a métrica de avaliação com as predicoes e os labels reais
        metric.update(outputs, labels) 

    # Calculando o mAP com base nas predicoes e nos labels reais
    metric_summary = metric.compute()

    return metric_summary        



# funcao main para treinar e validar o modelo
if __name__ == "__main__":
    # Instanciando o logger do tensorBoard para monitorar o treinamento
    writer = SummaryWriter(log_dir="runs/retinanet_experiment_1")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    train_dataset = create_train_dataset(TRAIN_DIR)
    train_data_loader = create_train_loader(train_dataset, NUM_WORKERS)

    valid_dataset = create_valid_dataset(VAL_DIR)
    valid_data_loader = create_valid_loader(valid_dataset, NUM_WORKERS)

    print(f"Numero de imagens de treino: {len(train_dataset)}")
    print(f"Numero de imagens de validacao: {len(valid_dataset)}")

    # Carregando o modelo
    model = create_model(num_classes=NUM_CLASSES)

    # colocando o modelo no dispositivo
    model.to(DEVICE)
    print(model)    # Mostrando a arquitetura do modelo

    total_params = sum(p.numel() for p in model.parameters())
    print(f"Numero total de parametros do modelo: {total_params}")

    total_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Numero total de parametros treinaveis do modelo: {total_trainable_params}")

    params = [p for p in model.parameters() if p.requires_grad]

    # Definindo o otimizador
    optimizer = torch.optim.SGD(params, lr=0.01, momentum=0.9, nesterov=True, weight_decay=0.0005)

    # escalonador para reduzir a taxa de aprendizado quando a métrica de validação não melhorar
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.1,
        patience=8,
        threshold=0.005,
        cooldown=1,
    )

    # Monitoramento da perda e do mAP
    train_loss_hist = Averager()

    # Listas para armazenar a perda de treinamento e o mAP durante o treinamento
    train_loss_list = []
    map_50_list = []
    map_list = []

    MODEL_NAME = "model"

    # Visualizar imagens transformadas do data loader
    # if VISUALIZE_TRANSFORMED_IMAGES:
    #     from custom_utils import show_tranformed_image

    #     show_tranformed_image(train_data_loader)


    # Salvando o melhor modelo durante o treinamento
    save_best_model = SaveBestModel()

    # Definindo a métrica de avaliação do modelo
    metric = MeanAveragePrecision()
    metric.warn_on_many_detections = False


    # LAÇO DE TREINAMENTO DO MODELO
    for epoch in range(NUM_EPOCHS):
        print(f"\nEpoca {epoch+1} de {NUM_EPOCHS}")

        # resetando a perda a cada epoca
        train_loss_hist.reset()

        start = time.time()  # para medir o tempo de treinamento de cada epoca

        # fazendo o treinamento
        train_loss = train(train_data_loader, model)
        metric_summary = validate(valid_data_loader, model, metric)

        current_map_05_95 = float(metric_summary["map"])
        current_map_05 = float(metric_summary["map_50"])

        print(f"Epoch #{epoch+1} train loss: {train_loss_hist.value:.3f}")
        print(f"Epoch #{epoch+1} mAP: {metric_summary['map']:.3f}")

        end = time.time()

        print(f"levou {((end - start) / 60):.3f} minutos para a epoca {epoch+1}")


        train_loss_list.append(train_loss)
        map_50_list.append(current_map_05)
        map_list.append(current_map_05_95)

        # save the best model till now.
        save_best_model(model, float(metric_summary["map"]), epoch, "outputs")

        # Save the current epoch model.
        save_model(epoch, model, optimizer)


        # Registrando as métricas de Validação
        writer.add_scalar("Metricas_Validacao/mAP_05_95", current_map_05_95, epoch)
        writer.add_scalar("Metricas_Validacao/mAP_50", current_map_05, epoch)
        writer.add_scalar("Loss/Train", train_loss_hist.value, epoch)

        writer.add_scalar("Learning_Rate", optimizer.param_groups[0]["lr"], epoch)

        # Save loss plot.
        # save_loss_plot(OUTPUT_DIR, train_loss_list)

        # Save mAP plot.
        # save_mAP(OUTPUT_DIR, map_50_list, map_list)
        scheduler.step(current_map_05_95)
        print("Current LR:", scheduler.get_last_lr())

    # Fechando o logger do tensorBoard
    writer.close()