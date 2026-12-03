# Dataset de entrada

Coloque aqui uma pasta por dataset final. Não misture originais ainda sem rótulos com datasets prontos para treino.

Estruturas aceites:

```text
<nova-pasta>/
  train/_annotations.coco.json
  train/<imagens>
  valid/_annotations.coco.json
  valid/<imagens>
```

```text
<nova-pasta>/
  data.yaml
  images/train/...
  images/val/...
  labels/train/...
  labels/val/...
```

```text
<nova-pasta>/
  train/<classe>/<imagens>
  val/<classe>/<imagens>
```

Para treino automático de tarefas separadas, use `<nova-pasta>/detect/data.yaml` e `<nova-pasta>/classify/{train,val}/<classe>/`. Mantenha teste separado e faça splits por câmara, local ou sequência antes de copiar o dataset. A validação falha se faltar treino ou validação; nenhuma divisão aleatória é criada.
