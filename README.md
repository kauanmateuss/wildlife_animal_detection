# Fine-tuning RetinaNet para detecção de animais selvagens

Esse projeto é um exemplo de como realizar fine-tuning do modelo RetinaNet para detecção de animais selvagens em imagens. Foi desenvolvido para fins de aprendizado e demonstração de técnicas de visão computacional usando PyTorch e monitoramento de treinamento com TensorBoard. Utilizei como Base o blog [FineTuning RetinaNet for Wildlife Detection with PyTorch: A Step-by-Step Tutorial](https://learnopencv.com/finetuning-retinanet/)

## Conteúdo
- `config.py` — configurações do treinamento e caminhos
- `dataset.py` — carregamento e pré-processamento dos dados
- `model.py` — definição / carregamento do modelo RetinaNet
- `train.py` — script de treinamento
- `run_inference.py` — script para rodar inferência em imagens
- `outputs/` — modelos treinados (`best_model.pth`, `model.pth`)

