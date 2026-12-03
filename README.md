# Fotoarmadilhas Trás-os-Montes: detecção e classificação de fauna

Pipeline em duas etapas para imagens de fotoarmadilha: **MegaDetector V6** (há animal, pessoa ou veículo?) → **YOLO26-cls** (qual espécie?) → **human-in-the-loop** para as previsões de baixa confiança.

Espécies-alvo: **lobo-ibérico, javali e corço**. Saídas possíveis: `lobo`, `javali`, `corco`, `outras_especies` (inclui cão), `outros` (pessoas, veículos), `vazia` e `revisao_humana`.

## Onde está cada coisa

- **Código**: este repositório (VS Code + GitHub).
- **Dados e resultados**: Google Drive, `MyDrive/fotoarmadilhas/`.
- **Execução**: Google Colab com GPU T4. Os notebooks são autossuficientes: abra no Colab a partir do GitHub (*Arquivo → Abrir notebook → GitHub*).

```
MyDrive/fotoarmadilhas/
  imagens_brutas/<classe>/<fonte>/*.jpg   entrada (uma subpasta por dataset/fonte)
                                          classes: lobo, javali, corco, outras_especies, outros, vazia
                                          fontes que começam com "camtrap" vão sempre para test_camtrap
  saida_etapa1/                           notebook 01: anotadas/, crops/, imagens.csv, deteccoes.csv, ...
  runs_etapa2/                            notebook 02: pesos, matrizes de confusão, curva_hitl.png, limiar.txt
  saida_pipeline/                         notebook 03: imagens separadas por destino, resultados.csv
```

## Notebooks (rodar em ordem)

| Notebook | O que faz |
|---|---|
| [01_megadetector_recortes](notebooks/01_megadetector_recortes.ipynb) | MegaDetector em todas as imagens (retomável), remoção de duplicatas (nome original do Roboflow + hash perceptual), divisão 70/15/15 por grupo e estratificada por espécie, recortes por animal. Opcional: dataset de detecção YOLO com pseudo-rótulos. |
| [02_treino_classificador](notebooks/02_treino_classificador.ipynb) | Treina `yolo26s-cls` e `yolo11s-cls` nos recortes, avalia no teste, gera a matriz de confusão, a curva % automático × acurácia e o limiar. |
| [03_pipeline_hitl](notebooks/03_pipeline_hitl.ipynb) | Pipeline completo em imagens inteiras do teste, com separação em pastas e métricas com revisão humana simulada. |

## Dados do iNaturalist

[scripts/baixar_inaturalist.py](scripts/baixar_inaturalist.py) baixa fotos para `imagens_brutas/<classe>/inat_<regiao>/` e grava a autoria e a licença de cada foto em `atribuicoes.csv`, na mesma pasta. Usa só a biblioteca padrão do Python e roda no seu computador, gravando direto no Google Drive para Desktop (`G:/My Drive`).

```
python scripts/baixar_inaturalist.py corco --max 300                    # Península Ibérica
python scripts/baixar_inaturalist.py lobo --max 300                     # Península Ibérica
python scripts/baixar_inaturalist.py lobo --max 300 --regiao europa     # completa com a Europa
```

Filtros: grau de pesquisa, fora de cativeiro, licença CC (a maioria é CC BY-NC: uso não comercial, com atribuição), anotada como organismo (exclui fezes e pegadas, a maioria das observações de lobo na Península), no máximo 15 fotos por observador.

O dataset Roboflow "Deer", usado antes como corço, foi retirado em 03/12/2026 e está em `fotoarmadilhas/descartados/`, porque a maioria das imagens era de outras espécies de veado. O dataset Roboflow de lobo, que misturava cães e lobos-árticos, também foi retirado (`descartados/lobo_roboflow_misturado/`).

Para caber no prazo, `imagens_brutas` tem só **50 imagens por espécie** (lobo: 35 da Península + 15 da Europa). As outras estão em `descartados/excedente_reducao_50/`, com a mesma estrutura de pastas, e podem voltar quando houver tempo de processar.

## Decisões de método

- **Divisão sem vazamento**: datasets do Roboflow têm cópias `_aug` e duplicatas com nomes diferentes. Imagens duplicadas ou quase iguais ficam no mesmo grupo e um grupo nunca é dividido entre splits. As pastas train/valid/test do Roboflow são ignoradas.
- **Teste**: o split `test` vem dos mesmos datasets públicos (mesmo domínio). O desempenho em fotoarmadilhas reais da região ainda não foi medido; quando houver, essas imagens entram como `<classe>/camtrap_<origem>/`.
- **Rótulo pela pasta**: cada recorte herda a classe da pasta da imagem. Imagens com vários animais precisam de conferência visual (notebook 01, seção 8).
- **Licenças**: registre a URL, o autor e a licença de cada fonte (em geral CC BY 4.0, que exige atribuição).

## Código legado

`src/`, `tests/` e `configs/` são de uma versão anterior que treinava detectores YOLO a partir de anotações COCO em `data/incoming/`. Não fazem parte do fluxo atual. O mesmo vale para `data/dataset_unificado/`, que tem vazamento entre splits e não deve ser usado.
