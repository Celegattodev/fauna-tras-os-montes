# Fotoarmadilhas Trás-os-Montes: detecção e classificação de fauna

Pipeline em duas etapas para imagens de fotoarmadilha: **MegaDetector V6** (há animal, pessoa ou veículo?) → **YOLO26-cls** (qual espécie?) → **human-in-the-loop** para as previsões incertas.

Espécies-alvo: **lobo-ibérico, javali e corço**. Saídas possíveis: `lobo`, `javali`, `corco`, `outras_especies` (inclui cão), `outros` (pessoas, veículos), `vazia` e `revisao_humana`.

## Como reproduzir

1. **Configuração**: os parâmetros estão todos em [config.yaml](config.yaml). No Colab, os notebooks clonam este repositório do GitHub; **uma mudança no `config.yaml` ou em `fauna/` só vale depois do push**.
2. **Dados**: as imagens ficam no Google Drive em `MyDrive/fotoarmadilhas/imagens_brutas/<classe>/<fonte>/`. Para recriar a partir do zero, use os scripts de [scripts/](scripts/) (seção *Dados*).
3. **Rodar sempre do começo ao fim, em ordem** (Colab como kernel remoto do VS Code ou no navegador):

| Notebook | O que faz | GPU |
|---|---|---|
| [01_megadetector_recortes](notebooks/01_megadetector_recortes.ipynb) | MegaDetector em todas as imagens (retomável; só processa as novas), remoção de duplicatas, divisão 70/15/15 sem vazamento, recortes por animal. | não |
| [02_treino_classificador](notebooks/02_treino_classificador.ipynb) | Treina os classificadores num **run novo**, avalia em `val`, `test` e `test_camtrap`, escolhe o limiar **na validação** e grava uma linha no registro. | sim (ou CPU, ~10-20 min por modelo) |
| [03_pipeline_hitl](notebooks/03_pipeline_hitl.ipynb) | Pipeline completo em imagens inteiras, com o run mais recente (ou o de `pipeline.run`), métricas separadas por teste público e fotos reais. | não |

4. **Experimentos** ficam à parte, em [notebooks/experimentos/](notebooks/experimentos/). Cada um responde a uma pergunta, é autossuficiente e compara com o run de referência:

| Experimento | Pergunta | Resultado |
|---|---|---|
| [exp01_treino_cinza](notebooks/experimentos/exp01_treino_cinza.ipynb) | O modelo usa a cor como atalho? | Em parte: a cor pesa, mas treinar em cinza não resolveu (2% nas fotos reais). |
| [exp02_sem_noturnas](notebooks/experimentos/exp02_sem_noturnas.ipynb) | O modelo diz "lobo" para toda foto noturna porque só o lobo aparecia à noite no treino? | A rodar. |

## Onde fica cada coisa

- **Código**: este repositório. `fauna/` tem o código compartilhado (configuração, avaliação e registro); `scripts/` baixa e documenta os dados.
- **Dados e resultados**: Google Drive.

```
MyDrive/fotoarmadilhas/
  imagens_brutas/<classe>/<fonte>/      entrada; fontes "camtrap_*" (fotoarmadilhas reais) vão sempre para test_camtrap
  descartados/                          imagens retiradas, com LEIA-ME do motivo
  manifesto_dados.csv                   uma linha por imagem: origem, licença, situação e split (scripts/gerar_manifesto.py)
  saida_etapa1/                         notebook 01: anotadas/, crops/, imagens.csv, deteccoes.csv, recortes.csv
  runs_etapa2/
    <data>_<hora>[_sufixo]/             um run por execução do notebook 02 (nada é sobrescrito):
                                        pesos, config_usada.yaml, metadados.json, previsões, matrizes, limiar.txt
    experimentos/<data>_<nome>/         um diretório por execução de experimento
    registro_experimentos.csv           uma linha por run, modelo e split: o histórico de todos os resultados
  saida_pipeline/<run>/                 notebook 03: imagens separadas por destino, resultados.csv, resumo_pipeline.csv
```

`metadados.json` guarda as versões das bibliotecas e uma **impressão digital dos dados** (`dados` no registro): dois runs com a mesma impressão digital foram treinados exatamente nos mesmos recortes.

## Dados

Resumo atual (fonte: `manifesto_dados.csv`):

| Classe | iNaturalist | Roboflow | LILA (noturnas) | Outras | Fotoarmadilhas reais (só teste) |
|---|---|---|---|---|---|
| corço | 50 | | 18 | | |
| javali | | 50 | 25 | | 13 |
| lobo | 50 (35 Península + 15 Europa) | | 27 | | |
| outras espécies | | 50 | 23 | | 3 |
| vazia | | | 30 | 30 (Wikimedia Commons) | |

- **iNaturalist** — [scripts/baixar_inaturalist.py](scripts/baixar_inaturalist.py): grau de pesquisa, fora de cativeiro, licença CC (a maioria CC BY-NC), anotada como organismo (exclui fezes e pegadas), no máximo 15 fotos por observador.
  ```
  python scripts/baixar_inaturalist.py corco --max 300
  python scripts/baixar_inaturalist.py lobo --max 300 --regiao europa
  ```
- **LILA BC** — [scripts/baixar_lila.py](scripts/baixar_lila.py): fotoarmadilhas **noturnas** (infravermelho), uma por sequência, de vários locais, conferidas à mão. Adicionadas porque no treino quase só o lobo aparecia à noite e o classificador passou a dizer "lobo" para toda foto noturna real. Licença CDLA-Permissive-1.0, exceto Idaho Camera Traps (Idaho Department of Fish and Game: uso científico, venda proibida, citar o IDFG).
- **Wikimedia Commons** — [scripts/baixar_commons.py](scripts/baixar_commons.py): paisagens de Montesinho e arredores sem animais, como `vazia`, conferidas à mão.
- **Roboflow** — javali e outras espécies (arquivos soltos na pasta da classe).
- **Fotoarmadilhas reais** — 16 fotos noturnas (13 de javali, 3 de outras espécies) de uma câmera parceira, só para teste (`camtrap_fotoarmadilha`). Uso a confirmar com quem cedeu as fotos.

**Descartadas** (`descartados/`): Roboflow "Deer" (200; a maioria não é corço), Roboflow de lobo (149; misturava cães e lobos-árticos) e o excedente da redução para 50 por espécie (613; pode voltar).

## Decisões de método

- **Divisão sem vazamento**: duplicatas e imagens quase iguais (nome original do Roboflow + hash perceptual) ficam no mesmo grupo, e um grupo nunca é dividido entre splits. As pastas train/valid/test do Roboflow são ignoradas.
- **Dois testes**: `test` vem dos datasets públicos (mesmo domínio do treino); `test_camtrap` são fotoarmadilhas reais e nunca entram no treino. O segundo é o que mede se o sistema serve.
- **Limiar escolhido na validação** e só medido no teste. (No run `2026-12-03_base` o limiar 0,99 foi escolhido no teste; corrigido a partir dos runs seguintes.)
- **Lobo sempre vai para revisão humana** (`pipeline.sempre_revisar`): é raro, um falso registro custa caro, e o modelo já errou "lobo" com confiança alta em fotos noturnas.
- **Rótulo pela pasta**: cada recorte herda a classe da pasta da imagem. Imagens com vários animais precisam de conferência visual (notebook 01, seção 8).
