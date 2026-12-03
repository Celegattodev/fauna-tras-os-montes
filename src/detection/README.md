## Deteção

O treino local aceita um dataset YOLO com `data.yaml` e imagens/labels nos
splits `train` e `val`, ou anotações COCO em `train/` e `val/`/`valid/`.
`src/training.py` prepara COCO automaticamente e usa
`dataset.detection_model` em `configs/config.yaml`.

Imagens sem caixas por objeto não treinam um detector de espécies. A integração
com MegaDetector continua por implementar.