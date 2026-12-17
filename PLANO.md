# Plano de ação até a submissão do artigo (24/01/2027)

Este arquivo descreve **o que ainda vai ser feito ou mudado**. O que já funciona está no [README.md](README.md).
Escrito em 15/12/2026; atualizado em 17/12/2026 (o classificador passou a ser o DeepFaune + cabeça, ver Fase 3). Marque as caixas à medida que as tarefas forem feitas.

## 1. Objetivo final

Uma ferramenta que **roda no meu PC** (Windows, sem GPU NVIDIA; o Colab fica só para treinar). Eu escolho uma pasta com as fotos da fotoarmadilha, todas misturadas (animais, vazias, pessoas, outras espécies), e cada foto é **movida** para a pasta certa:

```
fotos misturadas (lote de até ~1000)
   │
   ▼  Etapa 1+2: MegaDetector V6 (uma passada só: caixas com categoria animal/pessoa/veículo + confiança)
   ├─ nenhuma caixa acima do limiar ─────────────────────────► vazia/
   ├─ só pessoa ou veículo ──────────────────────────────────► outros/          (com bbox)
   └─ há animal (mesmo com pessoa junto) → recorte quadrado de cada animal → DeepFaune + cabeça (YOLO26: linha de base)
                 ├─ confiança ≥ limiar em lobo/javali/corço ──► lobo/ javali/ corco/   (com bbox)
                 ├─ confiança ≥ limiar em outras_especies ────► outras_especies/       (com bbox)
                 └─ confiança < limiar ───────────────────────► revisao_humana/        (com bbox)
```

Para o artigo: a ferramenta tem de funcionar para **lobo, javali e corço**, e as **métricas** têm de mostrar que ela ajuda quem tria as fotos.

## 2. Requisitos decididos (15/12/2026)

| Tema | Decisão |
|---|---|
| Prazo | Artigo final submetido em **24/01/2027** |
| Usuários | Pessoas sem conhecimento técnico: interface gráfica desejável, se der tempo |
| Dados | Sem fotos reais próprias. Usar fotos públicas com licença aberta (CC0, CC BY, CC BY-NC, CDLA). Eu confiro as identificações |
| Mídia | Só fotos, a maioria não está em rajada |
| Duas espécies na mesma foto | **Copiar para as duas pastas** |
| Animal + pessoa | Segue para a classificação do animal |
| Lobo | Com confiança ≥ limiar vai **direto para `lobo/`** (deixa de ir sempre para revisão) |
| Limiar | **Escolhido pelos dados** (validação), não fixo em 60% |
| Erro mais grave | Perder um animal em `vazia`. O detector prioriza o recall |
| `outras_especies` | Cães, gatos, aves e todos os animais que não são as três espécies-alvo |
| Imagem de saída | Imagem inteira com o retângulo (bbox) desenhado |
| Original sem marcação | Vai para uma pasta de arquivo, **exceto** as que forem para revisão humana |
| Arquivos | **Movidos** (não copiados) para as pastas de destino |
| Onde roda | No PC, sem Colab se possível. Lotes de até ~1000 fotos |
| Revisão humana | A foto marcada e a original ficam em `revisao_humana/` até alguém decidir; depois da decisão, a marcada vai para a pasta da classe e a original para `originais/` |
| Vários animais na mesma foto | Cada animal é classificado; a foto vai para a pasta de cada espécie decidida com confiança e, se algum animal ficar abaixo do limiar, **também** para `revisao_humana/` |
| Vazia | A foto vai para `vazia/` sem marcação (não há bbox para desenhar) |

## 3. Estrutura de saída da ferramenta

```
<pasta de saída>/
  vazia/  outros/  lobo/  javali/  corco/  outras_especies/  revisao_humana/
  originais/              fotos sem marcação (exceto as que estão em revisão)
  resultados.csv          uma linha por foto e por animal: arquivo, categoria do detector, confiança,
                          classe, confiança do classificador, destino(s)
  log_movimentos.csv      origem → destino de cada arquivo, para desfazer
```

## 4. Dados: quanto e de onde

O que mais importa é que sejam **fotos de fotoarmadilha** (ângulo baixo, infravermelho noturno, animal pequeno ou cortado no quadro). Fotos de iNaturalist (close-ups de dia) ensinam pouco sobre esse domínio: foi por isso que o modelo disse "lobo" para 100% dos recortes reais.

| | Mínimo | Bom |
|---|---|---|
| Recortes de treino por espécie (lobo, javali, corço) | 200 | 400+ |
| `outras_especies` | 300 | 600+ |
| Fração de fotoarmadilha no treino | ≥ 50% | ≥ 70% |
| Fração noturna (IR) em **cada** classe | ~40% | igual à das câmeras reais |
| **Teste**, só fotoarmadilha, de câmeras que não entram no treino | 50 por espécie | 100 por espécie |
| Teste do detector: vazias + pessoas/veículos | 100 + 30 | 300 + 50 |

### Fontes

| Fonte | Script | O que tem | Licença |
|---|---|---|---|
| **GBIF, fotoarmadilhas europeias** | [scripts/baixar_gbif.py](scripts/baixar_gbif.py) | Corço ~79 mil, javali ~29 mil, **lobo ~145** ocorrências (após tirar os cães). Inclui **Peneda-Gerês** (PT): ~3.900 corços, ~3.100 javalis, ~139 lobos, ~90 câmeras | CC0, CC BY 4.0 (poucas CC BY-NC) |
| **LILA BC** | [scripts/baixar_lila.py](scripts/baixar_lila.py) | Lobo (Idaho, NACTI, WSU Lynx; EUA), javali (várias bases), corço (só Missouri Camera Traps), outras espécies e vazias | CDLA-Permissive; Idaho: uso científico, citar o IDFG |
| iNaturalist | [scripts/baixar_inaturalist.py](scripts/baixar_inaturalist.py) | Já em uso, 50 por espécie. Bom para variedade, mas não é fotoarmadilha | CC (maioria BY-NC) |
| Wikimedia Commons | [scripts/baixar_commons.py](scripts/baixar_commons.py) | Paisagens vazias da região | CC |

Contagens do GBIF consultadas na API em 15/12/2026, filtradas por `MACHINE_OBSERVATION` e com foto. **Lobo continua a ser o gargalo**: Peneda-Gerês + LILA devem render ~150–250 fotos de lobo com o animal visível, depois de descartar os quadros vazios.

Cuidados:
- O rótulo vem da **sequência**: no quadro baixado o animal pode não aparecer ou estar minúsculo. O MegaDetector (notebook 01) descarta os quadros sem detecção (`gbif` e `lila` estão em `fontes_sem_imagem_inteira`), e eu confiro o resto.
- As fotos têm uma **faixa de texto** (data, temperatura, marca da câmera). Se o modelo ver a faixa, pode aprender "faixa da câmera X = espécie Y". Os recortes do MegaDetector quase nunca a incluem, mas vale conferir nos exemplos de erro.
- `outras_especies` precisa dos **confundidores**: cão (lobo), veado e gamo (corço), porco doméstico (javali), além do que é comum nas câmeras do Nordeste: raposa, gado, ovelha, cabra, cavalo, texugo, geneta, lebre e aves. Os dois scripts já alternam entre essas espécies.
- Direitos: CC0 é domínio público. CC BY e CC BY-NC servem para um artigo acadêmico, citando a fonte. O `manifesto_dados.csv` guarda a licença de cada foto, e o artigo deve citar os conjuntos de dados.

## 5. Fases e tarefas

### Fase 1: Dados (semana 1)
- [x] Script do GBIF (fotoarmadilhas europeias, sem cães no lobo, uma foto por ocorrência, limite por câmera)
- [x] Script do LILA com `--periodo dia|noite|todos`, mais espécies em `outras_especies` e modo cumulativo
- [x] **Lobo**: GBIF 145 (139 Peneda-Gerês) + LILA 150 (Idaho e WSU Lynx, dia e noite), além das 27 noturnas que já existiam
- [x] GBIF: javali 300, corço 300, outras espécies 497 (19 espécies; 3 espectrogramas do Xeno-canto descartados)
- [ ] Talvez: LILA `--periodo dia` para javali, corço e vazias (equilibrar dia e noite por classe)
- [x] Rodar o notebook 01 no PC (MegaDetector compacto, 15/12): 1.759 imagens, ~1.400 recortes, 463 sem animal descartadas
- [x] Conferir as fotos com [scripts/conferir.py](scripts/conferir.py) (teste e validação primeiro), rodar o notebook 01 de novo e só então congelar o teste
- [x] **Separar e congelar o teste**: câmeras inteiras (coluna `local`) que nunca entram no treino, incluindo câmeras de Peneda-Gerês (congelado em 16/12: `divisao_congelada.csv`, teste com 226 imagens)
- [x] Divisão por **câmera** no notebook 01 ([fauna/divisao.py](fauna/divisao.py)), equilibrada por espécie + origem: Peneda-Gerês 203/39/37
- [x] `gerar_manifesto.py` e atualizar a tabela de dados do README (refazer depois da conferência)
- [x] **Decisão em ~20/12** (depois da conferência; antes dela há 372 de lobo): se houver menos de 100 fotos de lobo de fotoarmadilha, manter o lobo com a limitação declarada no artigo e um limiar mais alto para ele
  - **Decidido em 16/12: o lobo fica como as outras espécies** (sem limiar próprio a priori). Depois da conferência (322 ok, 33 descartadas) e do notebook 01, há **296 fotos de lobo de fotoarmadilha com recorte** (206 treino / 45 validação / 45 teste): GBIF 73 (Peneda-Gerês), LILA 199, LILA noturnas 24. Mais 37 do iNaturalist.
  - Limitações a declarar no artigo: só **73 são de lobo-ibérico** em fotoarmadilha (6 câmeras do Peneda-Gerês no teste); o resto é lobo-cinzento dos EUA. O teste de lobo (45 fotos) fica **abaixo do mínimo de 50** por espécie, assim como javali (33 + 13 reais) e corço (38) de fotoarmadilha: reportar IC95%. Um limiar mais alto para o lobo só se a validação mostrar que ele precisa (Fase 4).

Não é preciso desenhar caixas no CVAT: o MegaDetector gera as caixas, e eu só confirmo a espécie. O CVAT só vale a pena para fotos com duas espécies.

### Fase 2: Detector, etapas 1 e 2 (semana 2)
- [x] Rodar o MegaDetector no teste (vazias, animais, pessoas e veículos) e escolher `deteccao.conf_pipeline` para **recall ≥ 99% em animais**
- [x] Medir quantas vazias viram falsos positivos (vão para classificação e acabam em revisão)
- [x] Comparar `MDV6-yolov10-e` e `MDV6-yolov10-c` em tempo na CPU e em recall
  - **Feito em 16/12** ([scripts/avaliar_detector.py](scripts/avaliar_detector.py)), só fontes de fotoarmadilha, gabarito completo em validação (195 com animal / 57 sem) e teste (183 / 57). O `-c` sozinho não chega a 99% no teste (97,3% a 0,20); o `-e` sim, mas leva ~10,8 s/foto.
  - **Adotada a cascata com recall 100% na validação** (critério endurecido de 99% para 100% depois de ver o teste: declarar no artigo e mostrar os dois). `-c` < 0,05 → vazia; ≥ 0,40 → segue; no meio o `-e` decide com limiar 0,20. Teste: recall 100% (183/183), 42% das vazias saem de vazia/. Com 99%: recall 97,3%, FP 14%.
  - Custo: ~70% das vazias e ~3,5% das fotos com animal caem na zona cinzenta e vão ao `-e`. Tempo do detector por 1000 fotos: ~47 min com 30% de vazias, ~1h10 com 50%, ~1h50 com 80%.
  - Não avaliado: fotos só com pessoas/veículos (não há no teste).

### Fase 3: Classificador, etapa 3 (semana 2, semana leve por causa do Natal)
- [x] **Comparar com o DeepFaune** ([exp03](notebooks/experimentos/exp03_deepfaune.ipynb), 17/12): nos mesmos recortes, acurácia no `test` de 0,821 (YOLO26) → 0,959 (DeepFaune 1.5 como está) → **0,985 (DeepFaune + cabeça** treinada no `train`, regressão logística sobre o DeepFaune congelado). McNemar p < 0,001 contra o YOLO26; lobo 0,80 → 0,96; noturnas 0,86 → 0,98. No `test_camtrap` (37 recortes, sem lobo nem corço) os três empatam em 0,973.
  - **Adotado na ferramenta** (`pipeline.classificador: deepfaune`): um único ONNX ([scripts/exportar_deepfaune.py](scripts/exportar_deepfaune.py)), conferido contra o exp03 (diferença 0,0000). Custo: **3,25 s por recorte no i3**, contra ~0,04 s do YOLO26.
  - **O YOLO26 vira linha de base** do artigo (o degrau "modelo treinado do zero") e alternativa rápida (`pipeline.classificador: yolo`).
  - Para o artigo: citar o DeepFaune (pesos CC BY-SA 4.0); declarar que não dá para excluir que o treino dele tenha visto fotos do GBIF/LILA do nosso teste; erros restantes: lobos negros norte-americanos (LILA) e um recorte escuro do GBIF.
- [ ] Retreinar YOLO26 e yolo11 com os dados novos (notebook 02), só como linha de base
- [ ] Velocidade do DeepFaune na CPU: ONNX **int8** (conferir a acurácia no teste de novo) e/ou **cascata** (YOLO26 decide os recortes muito confiantes, o DeepFaune o resto)
- [ ] Mais fotos reais de fotoarmadilha **com lobo e corço** no `test_camtrap`: hoje ele não separa os modelos
- [ ] Comparação para o artigo: **só dados públicos antigos** vs **com fotoarmadilha** (mostra o efeito do domínio)

### Fase 4: Regras de decisão e limiares (semana 2)
- [x] `pipeline.sempre_revisar: []` no `config.yaml` (lobo passa a ir direto)
- [x] Limiar escolhido na validação: **0,52** para o DeepFaune + cabeça (menor limiar com 99% de acerto nas decisões automáticas da validação; com o alvo 0,95 dava 0, ou seja, tudo automático)
- [x] Medir no teste a taxa de automação e a precisão das decisões automáticas, nos recortes (exp03, alvo 0,99): DeepFaune + cabeça 99,5% automático com 0,990 de acerto; YOLO26 54% com 0,905
- [ ] Repetir a medida nas **fotos inteiras**, com o detector (notebook 03 com o DeepFaune)
- [ ] Limiar mais alto só para o lobo? Hoje há 1 "lobo" falso automático no teste (recorte escuro do GBIF, confiança 0,97)

### Fase 5: Ferramenta final (semana 3)
- [x] `fauna/pipeline.py` com a lógica da ferramenta (detector, classificador, regras, desenho, arquivos, log, desfazer), para o script, a interface e o notebook usarem o mesmo código
- [x] Notebook 03 passar a usar `fauna/pipeline.py` (16/12: mesmas regras, limiares e desenho de `classificar.py`; não move nada; métricas novas: cópias automáticas erradas, animais perdidos em `vazia`, vazias que vão para revisão)
- [x] `classificar.py --entrada PASTA --saida PASTA`, com a estrutura da seção 3 (testado em 15/12 com 26 fotos copiadas):
  - bbox desenhada na imagem inteira (verde = decidida, amarelo = vai para revisão, vermelho = pessoa/veículo)
  - original para `originais/` (exceto revisão, que guarda a original em `revisao_humana/originais/`)
  - cópia para cada espécie quando houver duas espécies
  - `resultados.csv` (uma linha por detecção) e `log_movimentos.csv`
  - retomável: as fotos processadas saem da entrada; uma foto interrompida no meio não deixa cópias duplicadas
  - `--desfazer` (lê o log e devolve as fotos; `--lote` desfaz só um lote). No teste, as 26 fotos voltaram idênticas (md5)
  - `--simular` (só gera `resultados_simulacao.csv`, sem mover nada)
  - nomes: subpastas viram prefixo (`cam1__IMG_0001.jpg`); nome repetido ganha `__dup1`
- [x] Classificador em ONNX (`python classificar.py --exportar-onnx`): roda só com onnxruntime, sem torch, com as mesmas probabilidades do `best.pt` (diferença 0,0 em 25 recortes)
- [x] Medir o tempo de um lote de 1000 fotos (16/12, cópias de 1000 fotos de `imagens_brutas` sorteadas por classe, 655 MB, PC Core i3-8130U de 2 núcleos, MegaDetector `-c` **sem cascata** com limiar 0,30 + YOLO26s ONNX):
  - **9,8 min por 1000 fotos (0,59 s/foto**; mediana 0,51, p90 0,97, máx 2,7 s), com a CPU livre. Destinos: 421 revisão, 234 vazia, 127 javali, 120 lobo, 68 corço, 57 outras, 16 outros; nenhum erro
  - Com outro processo pesado na CPU ao mesmo tempo, 19 min (1,13 s/foto): na hora de triar, fechar o resto
  - Por etapa (40 fotos de ~3,5 MP): o detector é ~70% do tempo; ler a foto ~12%, classificar ~9%, gravar a cópia marcada ~7%. Reduzir a foto para 1280 px antes do detector quase não ajuda (-11%)
  - `--desfazer` das 1000: 1809 operações em 14 s, as 1000 voltaram idênticas (md5)
  - **Falta medir com a cascata** (`deteccao.cascata`): as fotos duvidosas passam pelo `-e` (~10 s/foto), o que deve somar bem mais tempo que o `-c`
  - **Falta medir com o DeepFaune** (3,25 s por recorte): estimativa de ~+27 min por 1000 fotos com ~500 animais. Teste de 17/12 com 10 fotos (cascata + DeepFaune): 9,75 s/foto, todas no destino certo
- [ ] Testar sempre sobre uma **cópia** das fotos até confiar no `--desfazer`
- [x] Instalação simples: [requirements-ferramenta.txt](requirements-ferramenta.txt) (testado num ambiente novo em 16/12) e `Triagem.bat`, que abre a interface com dois cliques
- [ ] Começar a escrever os **Métodos** do artigo

### Fase 6: Interface e ciclo de revisão (semana 4)
- [x] **Tela de revisão** (prioridade, é onde a pessoa não técnica mais precisa de ajuda): mostra cada foto de `revisao_humana/` com a bbox e botões Lobo / Javali / Corço / Outras / Vazia. O clique move a foto e grava o rótulo em `revisoes.csv`
- [x] **Tela principal**: escolher a pasta, botão "Classificar", barra de progresso e resumo no fim
- [ ] Tecnologia: Gradio (abre no navegador) ou Tkinter (janela nativa). Evitar `.exe` com PyInstaller: com PyTorch fica pesado e frágil
- [ ] As revisões (`revisoes.csv`) viram dados de treino na próxima rodada (**aprendizado ativo**; vale uma frase no artigo como trabalho futuro ou resultado)

### Fase 7: Avaliação final e artigo (semanas 4 e 5)
- [ ] Avaliação completa no teste congelado (seção 6)
- [ ] **Cronometragem**: eu triando 200 fotos à mão vs com a ferramenta (revisando só `revisao_humana/`)
- [ ] **Congelar o código em 14/01**
- [ ] Resultados, figuras (matriz de confusão, curva limiar × automação × precisão, exemplos de erro), discussão e limitações
- [ ] README de uso para o usuário final

## 6. Métricas do artigo ("provar que ajudou")

| Métrica | O que mostra |
|---|---|
| **Recall de animais do detector** | Quantos animais foram perdidos em `vazia` (o erro mais grave) |
| **Taxa de automação** | % das fotos decididas sem humano |
| **Precisão das decisões automáticas**, por classe | De tudo que foi para `lobo/`, quanto é lobo mesmo, e assim por diante |
| **Carga de revisão** | % das fotos que vão para `revisao_humana/` |
| **Tempo economizado** | Triagem manual vs com a ferramenta (ex.: "de 40 min para 8 min em 200 fotos") |
| Comparações | **YOLO26 do zero vs DeepFaune como está vs DeepFaune + cabeça** (exp03, McNemar); YOLO26 vs yolo11; só dados públicos vs com fotoarmadilha; dia vs noite |
| Custo | Tempo por foto e por lote de 1000 na CPU do PC, para cada classificador |

Com o teste pequeno, reportar **intervalos de confiança** (bootstrap ou Wilson). O teste vem de **câmeras que não estão no treino**; senão a métrica fica otimista.

## 7. Cronograma

| Semana | Datas | Foco | Entrega |
|---|---|---|---|
| 1 | 15–21/12 | Dados | Lobo primeiro; GBIF + LILA; MegaDetector; conferência; **teste congelado** |
| 2 | 22–28/12 (Natal, semana leve) | Detector + treino + limiares | Limiar do detector, modelos retreinados, limiares do classificador |
| 3 | 29/12–04/01 | Ferramenta | `classificar.py` rodando na CPU, com log/desfazer; tempo medido; Métodos do artigo |
| 4 | 05–11/01 | Interface + avaliação | Tela de revisão e principal; avaliação final; cronometragem |
| 5 | 12–18/01 | Artigo | **Código congelado em 14/01**; Resultados, figuras, discussão |
| 6 | 19–24/01 | Folga | Revisão do texto, README de uso, **submissão em 24/01** |

## 8. Riscos

| Risco | Plano B |
|---|---|
| Poucas fotos de lobo em fotoarmadilha | Decidir em ~20/12: lobo com limiar mais alto e limitação declarada no artigo |
| Atalhos do modelo (noite = lobo, faixa da câmera) | Equilibrar dia/noite por classe; conferir os exemplos de erro; experimentos 01 e 02 |
| CPU lenta demais para 1000 fotos | Versão compacta do MegaDetector; DeepFaune em int8 ou em cascata com o YOLO26; voltar ao YOLO26 (`pipeline.classificador: yolo`); lotes menores |
| Mover arquivos e perder fotos | `log_movimentos.csv`, `--desfazer`, `--simular` e testar sobre cópias |
| Sem tempo para a interface | Entregar só a tela de revisão; a tela principal pode ser um `.bat` |
