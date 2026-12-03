## Classificação

O treino usa imagens já recortadas e rotuladas em pastas `train/<classe>/` e
`val/<classe>/` (ou `valid/`). A entrada é encaminhada por `src/training.py` e
usa `dataset.classification_model` em `configs/config.yaml`.

Uma entrada COCO também gera recortes por caixa/categoria com os mesmos splits.
Classificação não substitui deteção em imagens completas; para esta última são
necessárias caixas e classes por objeto.
