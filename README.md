# Fotoarmadilhas Trás-os-Montes: detecção e classificação de fauna

Pipeline em duas etapas para imagens de fotoarmadilha: **MegaDetector V6** (há animal, pessoa ou veículo?) → **DeepFaune 1.5 com uma cabeça treinada para o contexto ibérico** (qual espécie?) → **human-in-the-loop** para as previsões incertas.

O classificador começou como um **YOLO26-cls** treinado do zero neste projeto (notebook 02). No [experimento 3](notebooks/experimentos/exp03_deepfaune.ipynb) (17/12/2026), o DeepFaune, um classificador europeu de fotoarmadilhas, foi muito melhor nos mesmos recortes: acurácia no teste de 0,821 (YOLO26) → 0,959 (DeepFaune como está) → 0,985 (DeepFaune com uma cabeça nova treinada nos nossos dados). Desde então, a ferramenta usa o DeepFaune com a cabeça nova; o YOLO26 continua como **linha de base** do artigo e como alternativa mais rápida (`pipeline.classificador: yolo`).

Espécies-alvo: **lobo-ibérico, javali e corço**. Saídas possíveis: `lobo`, `javali`, `corco`, `outras_especies` (inclui cão), `outros` (pessoas, veículos), `vazia` e `revisao_humana`.

> Este README descreve **o que o projeto já faz**. O que ainda vai ser feito ou mudado (ferramenta para o usuário final, novos dados, métricas do artigo, cronograma até 24/01/2027) está em [PLANO.md](PLANO.md).

## Como reproduzir

1. **Configuração**: os parâmetros estão todos em [config.yaml](config.yaml). No Colab, os notebooks clonam este repositório do GitHub; **uma mudança no `config.yaml` ou em `fauna/` só vale depois do push**.
2. **Dados**: as imagens ficam no Google Drive em `MyDrive/fotoarmadilhas/imagens_brutas/<classe>/<fonte>/`. Para recriar a partir do zero, use os scripts de [scripts/](scripts/) (seção *Dados*).
3. **Rodar sempre do começo ao fim, em ordem** (Colab como kernel remoto do VS Code ou no navegador):

| Notebook | O que faz | GPU |
|---|---|---|
| [01_megadetector_recortes](notebooks/01_megadetector_recortes.ipynb) | MegaDetector em todas as imagens (retomável; só processa as novas; roda no Colab ou no PC), remoção de duplicatas, divisão 70/15/15 sem vazamento, recortes por animal. | não |
| [02_treino_classificador](notebooks/02_treino_classificador.ipynb) | Treina os classificadores YOLO (YOLO26 e yolo11, a **linha de base**) num **run novo**, avalia em `val`, `test` e `test_camtrap`, escolhe o limiar **na validação** e grava uma linha no registro. O classificador da ferramenta (DeepFaune + cabeça) vem do [exp03](notebooks/experimentos/exp03_deepfaune.ipynb). | sim (ou CPU, ~10-20 min por modelo) |
| [03_pipeline_hitl](notebooks/03_pipeline_hitl.ipynb) | Pipeline completo em imagens inteiras com o **mesmo código da ferramenta** ([fauna/pipeline.py](fauna/pipeline.py): mesmas regras, limiares e desenho), sem mover nada; métricas separadas por teste público e fotos reais (automação, acerto, animais perdidos em `vazia`). Roda no Colab ou no PC. | não |

4. **Conferência visual** (no PC): [scripts/conferir.py](scripts/conferir.py) abre uma janela com cada foto que gerou recortes, com as caixas do MegaDetector, e você decide pelo teclado: Enter certa, X descartar, V várias espécies, 1–5 outra classe, ← desfazer. As fotos são **movidas** (com a sua linha do `atribuicoes.csv`), nunca apagadas, e as decisões ficam em `conferencia.csv` no Drive (retomável). Depois, rode o notebook 01 de novo.
   ```
   .venv-md\Scripts\python scripts/conferir.py --split test val
   ```
   **Avaliação do detector** (escolha de `deteccao.conf_pipeline`): [scripts/avaliar_detector.py](scripts/avaliar_detector.py) mede, só em fontes de fotoarmadilha, o recall de animais e os falsos positivos em vazias para cada limiar (escolhido na validação, medido no teste, IC95% de Wilson) e compara o `-c`, o `-e` e uma cascata dos dois, a partir das detecções com limiar 0,01 de [scripts/detectar_baixo.py](scripts/detectar_baixo.py). **A ferramenta usa a cascata** (`deteccao.cascata` no config.yaml, desde 16/12/2026): o `-c` roda em todas as fotos e só as duvidosas (maior confiança entre 0,05 e 0,40) passam pelo `-e`. No teste, nenhum animal foi perdido em `vazia/` (183/183); o custo é tempo, porque ~70% das vazias são duvidosas (~1h10 de detector por 1000 fotos com metade vazias). Para voltar ao `-c` sozinho: `cascata.modelo: null` e `conf_pipeline: 0.20`. O gabarito "há animal visível?" vem de [fauna/gabarito.py](fauna/gabarito.py); as fotos que nunca geraram recorte (ninguém as viu) se conferem em [scripts/gabarito_detector.py](scripts/gabarito_detector.py) (A tem animal, V não tem, I incerto; não move nada, grava `gabarito_detector.csv`).
5. **No PC, sem Colab** (por enquanto, o notebook 01): o MegaDetector precisa de Python 3.12, porque o `onnxruntime` ainda não tem versão para o 3.15. Uma vez só:
   ```
   py -3.12 -m venv .venv-md
   .venv-md\Scripts\python -m pip install sparrow-engine imagehash pyyaml pandas tqdm matplotlib ipykernel nbconvert
   .venv-md\Scripts\python -m ipykernel install --user --name fauna-md --display-name "Python 3.12 (.venv-md, MegaDetector)"
   ```
   No VS Code, escolha o kernel *Python 3.12 (.venv-md, MegaDetector)*. Fora do Colab, os dados vêm de `drive.base_local` (`G:/My Drive/fotoarmadilhas`), e os modelos do MegaDetector, de `modelos/` no Drive. Na CPU, o `MDV6-yolov10-c` leva ~0,2 s por foto e o `-e` ~8 s (teste de 15/12/2026). Cada modelo tem o seu `progresso_<modelo>.jsonl`.
6. **Ferramenta de triagem** ([classificar.py](classificar.py), lógica em [fauna/pipeline.py](fauna/pipeline.py)): roda no PC, no `.venv-md`. **Instalação num PC novo**: Python 3.12 do python.org e dois cliques em `instalar.bat`, que cria o `.venv-md`, instala [requirements-ferramenta.txt](requirements-ferramenta.txt) (só a ferramenta, sem os notebooks) e roda [scripts/instalar_modelos.py](scripts/instalar_modelos.py). Este põe o MegaDetector em `~/.sparrow-engine/models` (do zip no Drive ou da internet) e copia o classificador do Drive para o PC, que a ferramenta usa quando o Drive não está nele: `deepfaune_cabeca.onnx` (~1,2 GB) e `limiar.txt` para `models/deepfaune/` (ou, com `pipeline.classificador: yolo`, o `best.onnx` do run para `models/classificador/`). Num PC sem o Drive, copie essa pasta de um que o tenha. Depois de um modelo novo, rode `instalar_modelos.py --atualizar`.

   Cada foto da entrada é **movida** para `vazia/`, `outros/`, `lobo/`, `javali/`, `corco/`, `outras_especies/` ou `revisao_humana/` (estrutura e regras no [PLANO.md](PLANO.md), seções 2 e 3). Teste sempre sobre uma cópia das fotos.
   ```
   .venv-md\Scripts\python classificar.py --entrada FOTOS --saida RESULTADO --simular   # só o CSV
   .venv-md\Scripts\python classificar.py --entrada FOTOS --saida RESULTADO             # move as fotos
   .venv-md\Scripts\python classificar.py --saida RESULTADO --desfazer                  # devolve tudo
   ```
   **Classificador** (`pipeline.classificador` no config.yaml). Desde 17/12/2026 é o **`deepfaune`**: DeepFaune 1.5 + a cabeça treinada no exp03 (acurácia no `test` 0,985 contra 0,821 do YOLO26), num único `deepfaune_cabeca.onnx` (~1,2 GB) em `modelos/deepfaune_cabeca/` no Drive, que roda só com onnxruntime. O recorte é quadrado, como no DeepFaune, e o limiar (0,52) foi escolhido na validação para 99% de acerto nas decisões automáticas. Custo: ~3,3 s por recorte no i3, contra ~0,04 s do YOLO26. Para recriá-lo depois de um exp03 novo: `.venv-md\Scripts\python scripts/exportar_deepfaune.py` (exporta, grava o `limiar.txt` e confere o ONNX contra o exp03). Licença dos pesos: CC BY-SA 4.0, com citação obrigatória do DeepFaune.
   Com `pipeline.classificador: yolo` (ou `--run`), volta a usar o run de `pipeline.run` e o `limiar.txt` dele (`--limiar` e `pipeline.limiar_por_classe` mudam isso), pelo `weights/best.onnx` do run, que roda sem torch. Para criá-lo depois de um treino novo, rode uma vez `classificar.py --exportar-onnx --run <run>`, o que precisa de `pip install ultralytics` (com torch CPU) no mesmo ambiente.
   **Interface gráfica** ([gui.py](gui.py)): dois cliques em `Triagem.bat`. A aba *Classificar* faz o mesmo que o comando acima, com botões de parar e desfazer. A aba *Revisão humana* mostra as fotos de `revisao_humana/` com a sugestão do modelo: teclas 1 a 6 marcam a classe e Enter confirma. Cada decisão vai para `revisoes.csv` (sugestão, decisão, se concordaram, segundos), e o "desfazer" do lote também desfaz as revisões. Lógica em [fauna/revisao.py](fauna/revisao.py).
   Na mesma aba, **Amostra das vazias** sorteia fotos de `vazia/` ainda não conferidas, para medir quantos animais o detector perdeu (o pior erro). Se houver animal, a foto sai de `vazia/` e vai para a pasta da classe.
   Nas duvidosas, as teclas D, C e F registram problemas na caixa do MegaDetector (duplicada, cortando o animal, animal sem caixa). Isso não muda os arquivos; vai só para a coluna `problema_caixa` do `revisoes.csv`, para a análise de erros.
   Os números para o artigo saem de `.venv-md\Scripts\python scripts\analisar_revisoes.py RESULTADO [--markdown resumo.md]`: fração decidida sem humano, acerto do modelo nas duvidosas (sugestão × decisão), tempo por foto, economia de esforço estimada e taxa de animais perdidos em `vazia/` com IC95% (Wilson).
7. **Experimentos** ficam à parte, em [notebooks/experimentos/](notebooks/experimentos/). Cada um responde a uma pergunta, é autossuficiente e compara com o run de referência:

| Experimento | Pergunta | Resultado |
|---|---|---|
| [exp01_treino_cinza](notebooks/experimentos/exp01_treino_cinza.ipynb) | O modelo usa a cor como atalho? | Em parte: a cor pesa, mas treinar em cinza não resolveu (2% nas fotos reais). |
| [exp02_sem_noturnas](notebooks/experimentos/exp02_sem_noturnas.ipynb) | O modelo diz "lobo" para toda foto noturna porque só o lobo aparecia à noite no treino? | A rodar. |
| [exp03_deepfaune](notebooks/experimentos/exp03_deepfaune.ipynb) | O DeepFaune 1.5 (pronto, sem retreino) classifica melhor que o YOLO26 nos mesmos recortes? E com uma cabeça nova treinada sobre ele? | Sim (17/12/2026, `2026-12-17_1231_deepfaune`): acurácia no `test` 0,821 (YOLO26) → 0,959 (DeepFaune como está) → 0,985 (DeepFaune + cabeça), McNemar p < 0,001 contra o YOLO26. No `test_camtrap` (37 recortes) os três empatam em 0,973. Custo: ~2,6 s por recorte na CPU do Colab, contra 0,04 s do YOLO26. |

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

| Classe | GBIF (fotoarmadilha) | LILA BC (fotoarmadilha) | iNaturalist | Roboflow | Outras | Fotoarmadilhas reais (só teste) |
|---|---|---|---|---|---|---|
| corço | 300 | 18 (noturnas) | 50 | | | |
| javali | 300 | 25 (noturnas) | | 50 | | 13 |
| lobo | 145 (139 Peneda-Gerês) | 177 (27 noturnas + 150 dia/noite) | 50 (35 Península + 15 Europa) | | | |
| outras espécies | 497 (19 espécies) | 23 (noturnas) | | 50 | | 3 |
| vazia | | 28 | | | 30 (Wikimedia Commons) | |

Contagens de 15/12/2026, **antes da conferência visual** das fotos do GBIF e das 150 novas do LILA (quadros sem o animal ainda não foram retirados).

- **iNaturalist** — [scripts/baixar_inaturalist.py](scripts/baixar_inaturalist.py): grau de pesquisa, fora de cativeiro, licença CC (a maioria CC BY-NC), anotada como organismo (exclui fezes e pegadas), no máximo 15 fotos por observador.
  ```
  python scripts/baixar_inaturalist.py corco --max 300
  python scripts/baixar_inaturalist.py lobo --max 300 --regiao europa
  ```
- **LILA BC** — [scripts/baixar_lila.py](scripts/baixar_lila.py): fotoarmadilhas **noturnas** (infravermelho), uma por sequência, de vários locais, conferidas à mão. Adicionadas porque no treino quase só o lobo aparecia à noite e o classificador passou a dizer "lobo" para toda foto noturna real. Licença CDLA-Permissive-1.0, exceto Idaho Camera Traps (Idaho Department of Fish and Game: uso científico, venda proibida, citar o IDFG).
- **LILA BC, outras fotos** — o mesmo script tem `--periodo dia|noite|todos` e `--classes`. É cumulativo (não repete fotos de nenhuma subpasta `lila*` da classe) e alterna entre bases e espécies. Em `outras_especies` entram cão, raposa, veado, texugo, geneta, gato, lebre, coelho, ouriço, gado, ovelha, cabra, cavalo e aves.
  ```
  python scripts/baixar_lila.py lila.csv.zip "G:/My Drive/fotoarmadilhas/imagens_brutas" --periodo dia --por-classe 100
  ```
- **GBIF** — [scripts/baixar_gbif.py](scripts/baixar_gbif.py) (adicionado e baixado em 15/12/2026): ocorrências de **fotoarmadilha** europeias (`MACHINE_OBSERVATION`) com foto e licença CC0, CC BY ou CC BY-NC. Inclui o monitoramento do **Parque Nacional da Peneda-Gerês** (CC BY 4.0), com lobos, javalis e corços fotografados no Norte de Portugal. Uma foto por ocorrência (o quadro do meio da sequência), no máximo 4 por câmera, alternando entre conjuntos de dados e espécies. **O GBIF põe cães (*Canis lupus familiaris*) dentro de "Canis lupus"**; o script os descarta do lobo (eram ~96% dos registros). A câmera de cada foto fica na coluna `local` do `atribuicoes.csv`.
  ```
  python scripts/baixar_gbif.py lobo --max 150
  python scripts/baixar_gbif.py outras_especies --max 500
  python scripts/baixar_gbif.py javali --max 300 --pais PT
  ```
- **Wikimedia Commons** — [scripts/baixar_commons.py](scripts/baixar_commons.py): paisagens de Montesinho e arredores sem animais, como `vazia`, conferidas à mão.
- **Roboflow** — javali e outras espécies (arquivos soltos na pasta da classe).
- **Fotoarmadilhas reais** — 16 fotos noturnas (13 de javali, 3 de outras espécies) de uma câmera parceira, só para teste (`camtrap_fotoarmadilha`). Uso a confirmar com quem cedeu as fotos.

**Descartadas** (`descartados/`): 3 "fotos" de aves do GBIF que eram espectrogramas de som (Xeno-canto; o script agora ignora registros com áudio), Roboflow "Deer" (200; a maioria não é corço), Roboflow de lobo (149; misturava cães e lobos-árticos), 2 "vazias" do LILA que tinham um animal (erro de rótulo da base) e o excedente da redução para 50 por espécie (613; pode voltar).

## Decisões de método

- **Divisão sem vazamento**: duplicatas e imagens quase iguais (nome original do Roboflow + hash perceptual) ficam no mesmo grupo, e um grupo nunca é dividido entre splits. As pastas train/valid/test do Roboflow são ignoradas.
- **Divisão por câmera** (desde 15/12/2026, [fauna/divisao.py](fauna/divisao.py)): todas as fotos de uma câmera ficam no mesmo split, para o modelo não acertar pelo cenário. A câmera vem do `atribuicoes.csv` (GBIF: `locationID`, e no Peneda-Gerês o sítio, juntando os anos; LILA: `location_id`; iNaturalist: o observador). A divisão busca 70/15/15 em cada **espécie + origem**, assim o Peneda-Gerês também tem câmeras no teste. Na primeira execução: 876 câmeras, nenhuma em mais de um split.
- **Divisão congelada** (desde 16/12/2026, [scripts/congelar_divisao.py](scripts/congelar_divisao.py)): o split de cada imagem e câmera está gravado em `divisao_congelada.csv` no Drive (1638 imagens: 1156 treino, 256 validação, 226 teste). O notebook 01 segue esse arquivo; só fotos de câmeras novas são sorteadas, e nunca puxam uma câmera congelada para outro split. Assim apagar ou baixar fotos não embaralha o teste (sem o congelamento, apagar 50 fotos mudava o split de 325). Para refazer de propósito: `python scripts/congelar_divisao.py --substituir` (guarda o arquivo anterior com a data).
- **Dois testes**: `test` vem dos datasets públicos (mesmo domínio do treino); `test_camtrap` são fotoarmadilhas reais e nunca entram no treino. O segundo é o que mede se o sistema serve.
- **Limiar escolhido na validação** e só medido no teste. (No run `2026-12-03_base` o limiar 0,99 foi escolhido no teste; corrigido a partir dos runs seguintes.)
- **Lobo segue a mesma regra das outras espécies** (`pipeline.sempre_revisar: []`, desde 15/12/2026): com confiança acima do limiar, vai direto para `lobo/`. Antes ia sempre para revisão humana, porque o modelo errava "lobo" com confiança alta em fotos noturnas; um limiar mais alto só para o lobo (`pipeline.limiar_por_classe`) continua possível.
- **Rótulo pela pasta**: cada recorte herda a classe da pasta da imagem. Imagens com vários animais precisam de conferência visual (notebook 01, seção 8).
