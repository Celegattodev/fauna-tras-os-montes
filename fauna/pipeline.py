"""Ferramenta de triagem: MegaDetector -> classificador -> regras -> pastas de saída.

Usado por classificar.py (linha de comando), pela interface (gui.py) e pelo notebook 03 (avaliação no teste).

Regras (PLANO.md, seções 1 a 3):
  - nenhuma detecção acima do limiar do detector     -> vazia/ (original, sem marcação)
  - só pessoa ou veículo                             -> outros/ (marcada)
  - há animal: cada animal é recortado e classificado
      - espécie com confiança >= limiar               -> <espécie>/ (marcada; uma cópia por espécie)
      - algum animal abaixo do limiar, ou espécie
        em `sempre_revisar`                           -> revisao_humana/ (marcada) também
  - a original vai para originais/; se a foto foi para revisão, para revisao_humana/originais/.

Os arquivos são MOVIDOS. Cada operação fica em log_movimentos.csv, e `desfazer` a reverte.
"""
import ast
import csv
import os
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from .config import IMG_EXTS

VAZIA, OUTROS, REVISAO, ORIGINAIS = 'vazia', 'outros', 'revisao_humana', 'originais'
LOG, RESULTADOS, SIMULACAO = 'log_movimentos.csv', 'resultados.csv', 'resultados_simulacao.csv'
CAMPOS_LOG = ['lote', 'quando', 'operacao', 'origem', 'destino']
CAMPOS_RESULTADOS = ['lote', 'arquivo', 'n_deteccoes', 'deteccao', 'categoria_detector', 'conf_detector',
                     'x1', 'y1', 'x2', 'y2', 'classe', 'conf_classe', 'automatica', 'destinos',
                     'original_em', 'segundos', 'erro']

COR_CONFIANTE, COR_REVISAR, COR_OUTROS = (0, 200, 0), (255, 190, 0), (230, 40, 40)


# ---------------------------------------------------------------- modelos

@dataclass
class Deteccao:
    categoria: str                 # animal, person, vehicle
    confianca: float
    caixa: tuple                   # (x1, y1, x2, y2) em pixels
    classe: str = None             # só para animais
    conf_classe: float = None


class Detector:
    """MegaDetector V6 via sparrow-engine (os modelos ficam em ~/.sparrow-engine/models).

    Sem cascata: as caixas com confiança >= `limiar`.
    Com cascata (dict com modelo, conf_baixo, conf_modelo), escolhida em scripts/avaliar_detector.py:
      - maior confiança do modelo principal >= limiar      -> as caixas dele acima do limiar;
      - maior confiança < conf_baixo                         -> nenhuma caixa (vazia);
      - no meio (zona cinzenta): o modelo da cascata (maior e mais lento) decide, com as caixas >= conf_modelo.
    `n_fotos` e `n_cascata` contam quantas fotos passaram e quantas foram ao segundo modelo."""

    def __init__(self, modelo, limiar, cascata=None):
        import sparrow_engine
        self._se, self.modelo, self.limiar = sparrow_engine, modelo, limiar
        self.cascata = cascata if cascata and cascata.get('modelo') else None
        self.n_fotos = self.n_cascata = 0

    def descricao(self):
        if not self.cascata:
            return f'{self.modelo} (limiar {self.limiar})'
        c = self.cascata
        return (f'{self.modelo} (< {c["conf_baixo"]} vazia, >= {self.limiar} segue) + {c["modelo"]} '
                f'na zona cinzenta (limiar {c["conf_modelo"]})')

    def _detectar(self, img, modelo, limiar):
        res = self._se.detect(np.asarray(img), model=modelo, threshold=limiar, channel_order='rgb')[0]
        w, h = img.size
        dets = []
        for d in res.detections:
            if float(d.confidence) < limiar:
                continue
            b = d.bbox
            x2 = b.x_max if hasattr(b, 'x_max') else b.x_min + b.width
            y2 = b.y_max if hasattr(b, 'y_max') else b.y_min + b.height
            cat = str(d.label).lower()
            dets.append(Deteccao({'car': 'vehicle'}.get(cat, cat), float(d.confidence),
                                 (int(b.x_min * w), int(b.y_min * h), int(x2 * w), int(y2 * h))))
        return dets

    def __call__(self, img):
        self.n_fotos += 1
        if not self.cascata:
            return self._detectar(img, self.modelo, self.limiar)
        c = self.cascata
        dets = self._detectar(img, self.modelo, min(c['conf_baixo'], self.limiar))
        maior = max((d.confianca for d in dets), default=0.0)
        if maior >= self.limiar:
            return [d for d in dets if d.confianca >= self.limiar]
        if maior < c['conf_baixo']:
            return []
        self.n_cascata += 1
        return self._detectar(img, c['modelo'], c['conf_modelo'])


def detector_do_config(det):
    """Detector a partir da seção `deteccao` do config.yaml."""
    return Detector(det['modelo'], det['conf_pipeline'], det.get('cascata'))


class Classificador:
    """Classificador de recortes. `.onnx` roda só com onnxruntime (sem torch); `.pt` (YOLO) precisa do ultralytics.

    Dois tipos de ONNX, conforme os metadados do arquivo:
      - YOLO-cls (ultralytics): recorte com margem, lado menor = imgsz + corte central, lote de 1;
      - DeepFaune + cabeça (scripts/exportar_deepfaune.py, `preprocessamento: deepfaune`): recorte QUADRADO como o
        do DeepFaune, redimensionado para imgsz x imgsz (bicúbico); a normalização está dentro do ONNX."""

    def __init__(self, peso, imgsz=224):
        self.peso, self.imgsz = Path(peso), imgsz
        self.tipo, self.recorte = 'yolo', 'margem'
        if self.peso.suffix == '.onnx':
            import onnxruntime as ort
            self._sessao = ort.InferenceSession(str(self.peso), providers=['CPUExecutionProvider'])
            meta = self._sessao.get_modelmeta().custom_metadata_map
            self.nomes = {int(k): v for k, v in ast.literal_eval(meta['names']).items()}
            if 'imgsz' in meta:
                self.imgsz = ast.literal_eval(meta['imgsz'])[0]
            if meta.get('preprocessamento') == 'deepfaune':
                self.tipo, self.recorte = 'deepfaune', meta.get('recorte', 'quadrado')
            self._entrada = self._sessao.get_inputs()[0].name
        else:
            from ultralytics import YOLO
            self._yolo = YOLO(str(self.peso))
            self.nomes = dict(self._yolo.names)

    def recortar(self, img, caixa, margem):
        """O recorte que este classificador espera: quadrado (DeepFaune) ou a caixa com margem (YOLO)."""
        return recortar_quadrado(img, caixa) if self.recorte == 'quadrado' else recortar(img, caixa, margem)

    def _preparar(self, img):
        n = self.imgsz
        if self.tipo == 'deepfaune':
            # = transforms.Resize((n, n), BICUBIC) + ToTensor do DeepFaune (classifTools.py); Normalize está no ONNX
            img = img.resize((n, n), Image.BICUBIC)
            return np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        # Igual aos transforms do ultralytics (torchvision Resize(imgsz) + CenterCrop): lado menor = imgsz
        # (o maior é truncado, como no torchvision), corte central arredondado, 0-1, CHW.
        w, h = img.size
        img = img.resize((n, int(n * h / w)) if w <= h else (int(n * w / h), n), Image.BILINEAR)
        w, h = img.size
        x, y = int(round((w - n) / 2.0)), int(round((h - n) / 2.0))
        img = img.crop((x, y, x + n, y + n))
        return np.asarray(img, dtype=np.float32).transpose(2, 0, 1) / 255.0

    def prever(self, recortes):
        """Lista de (classe, confiança) para cada recorte (PIL RGB)."""
        if not recortes:
            return []
        if hasattr(self, '_yolo'):
            return [(self.nomes[int(r.probs.top1)], float(r.probs.top1conf))
                    for r in self._yolo.predict(recortes, imgsz=self.imgsz, verbose=False)]
        lote = np.stack([self._preparar(r) for r in recortes])
        if self.tipo == 'deepfaune':   # lote de tamanho livre: todos os animais da foto de uma vez
            probs = self._sessao.run(None, {self._entrada: lote})[0]
        else:   # o YOLO exportado tem lote fixo de 1: roda um por vez
            probs = np.concatenate([self._sessao.run(None, {self._entrada: x[None]})[0] for x in lote])
        return [(self.nomes[int(p.argmax())], float(p.max())) for p in probs]


def exportar_onnx(peso_pt, imgsz=224):
    """Exporta best.pt para best.onnx ao lado (precisa de ultralytics + torch; só uma vez por run)."""
    from ultralytics import YOLO
    return Path(YOLO(str(peso_pt)).export(format='onnx', imgsz=imgsz, simplify=True))


# ---------------------------------------------------------------- imagem

def abrir(caminho):
    """Imagem RGB já girada pelo EXIF, e o EXIF (sem a orientação) para gravar na cópia marcada."""
    raw = Image.open(caminho)
    img = ImageOps.exif_transpose(raw)
    exif = img.getexif()
    return img.convert('RGB'), exif


def recortar(img, caixa, margem):
    x1, y1, x2, y2 = caixa
    bw, bh = x2 - x1, y2 - y1
    w, h = img.size
    return img.crop((int(max(0, x1 - margem * bw)), int(max(0, y1 - margem * bh)),
                     int(min(w, x2 + margem * bw)), int(min(h, y2 + margem * bh))))


def recortar_quadrado(img, caixa):
    """Recorte do DeepFaune (cropSquareCVtoPIL em detectTools.py): o lado menor da caixa cresce até igualar o
    maior, centrado, sem margem; o que passa da borda da foto é cortado (perto da borda fica retangular)."""
    x1, y1, x2, y2 = caixa
    xs, ys = x2 - x1, y2 - y1
    if xs > ys:
        y1, y2 = y1 - int((xs - ys) / 2), y2 + int((xs - ys) / 2)
    if ys > xs:
        x1, x2 = x1 - int((ys - xs) / 2), x2 + int((ys - xs) / 2)
    w, h = img.size
    return img.crop((max(0, int(x1)), max(0, int(y1)), min(int(x2), w), min(int(y2), h)))


def _fonte(tamanho):
    for nome in ('arialbd.ttf', 'arial.ttf', 'DejaVuSans-Bold.ttf', '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'):
        try:
            return ImageFont.truetype(nome, tamanho)
        except OSError:
            pass
    return ImageFont.load_default(size=tamanho)


def desenhar(img, dets, limiares):
    """Imagem inteira com as caixas: verde = decidida, amarelo = vai para revisão, vermelho = pessoa/veículo."""
    out = img.copy()
    draw = ImageDraw.Draw(out)
    fonte = _fonte(max(14, out.width // 60))
    espessura = max(2, out.width // 300)
    for d in dets:
        if d.categoria == 'animal':
            texto = f'{d.classe} {d.conf_classe:.2f}'
            cor = COR_CONFIANTE if d.conf_classe >= limiares.get(d.classe) else COR_REVISAR
        else:
            texto, cor = f'{"pessoa" if d.categoria == "person" else "veículo"} {d.confianca:.2f}', COR_OUTROS
        x1, y1, x2, y2 = d.caixa
        draw.rectangle([x1, y1, x2, y2], outline=cor, width=espessura)
        l, t, r, b = draw.textbbox((0, 0), texto, font=fonte)
        ty = y1 - (b - t) - 8 if y1 - (b - t) - 8 >= 0 else y1
        draw.rectangle([x1, ty, x1 + r - l + 8, ty + b - t + 8], fill=cor)
        draw.text((x1 + 4 - l, ty + 4 - t), texto, fill=(0, 0, 0), font=fonte)
    return out


# ---------------------------------------------------------------- regras

class Limiares(dict):
    """Limiar do classificador por classe, com um valor padrão para as classes não listadas."""

    def __init__(self, padrao, por_classe=None):
        super().__init__(por_classe or {})
        self.padrao = float(padrao)

    def get(self, classe, _=None):
        return float(super().get(classe, self.padrao))


def decidir(dets, limiares, sempre_revisar=()):
    """Devolve (destinos, automatica). `dets` já vêm com a classe dos animais preenchida."""
    animais = [d for d in dets if d.categoria == 'animal']
    if not animais:
        return ([OUTROS] if dets else [VAZIA]), True
    destinos, revisar = [], False
    for d in sorted(animais, key=lambda d: -d.conf_classe):
        if d.conf_classe >= limiares.get(d.classe) and d.classe not in sempre_revisar:
            if d.classe not in destinos:
                destinos.append(d.classe)
        else:
            revisar = True
    if revisar:
        destinos.append(REVISAO)
    return destinos, not revisar


# ---------------------------------------------------------------- arquivos e log

def _livre(caminho):
    """O próprio caminho, ou nome__dup1, nome__dup2... se já existir."""
    caminho = Path(caminho)
    k = 1
    while caminho.exists():
        caminho = caminho.with_name(f'{caminho.stem.rsplit("__dup", 1)[0]}__dup{k}{caminho.suffix}')
        k += 1
    return caminho


class Registro:
    """log_movimentos.csv: uma linha por arquivo criado ou movido, gravada logo depois da operação."""

    def __init__(self, saida, lote):
        self.arq, self.lote = Path(saida) / LOG, lote
        novo = not self.arq.exists()
        # cópias de fotos cuja original não chegou a ser movida (processamento interrompido no meio).
        # Uma origem com "movido" depois das cópias está concluída e sai da lista: as câmeras reutilizam
        # nomes, e uma foto nova com o mesmo caminho não pode apagar as cópias da antiga.
        self.criadas = {}
        if not novo:
            with open(self.arq, newline='', encoding='utf-8') as f:
                for o in csv.DictReader(f):
                    if o['operacao'] == 'criado':
                        self.criadas.setdefault(o['origem'], []).append(o['destino'])
                    elif o['operacao'] == 'movido':
                        self.criadas.pop(o['origem'], None)
        self._f = open(self.arq, 'a', newline='', encoding='utf-8')
        self._w = csv.DictWriter(self._f, CAMPOS_LOG)
        if novo:
            self._w.writeheader()

    def anotar(self, operacao, origem, destino):
        self._w.writerow(dict(lote=self.lote, quando=time.strftime('%Y-%m-%d %H:%M:%S'), operacao=operacao,
                              origem=str(origem), destino=str(destino)))
        self._f.flush()

    def fechar(self):
        self._f.close()


def mover(origem, destino, registro):
    destino = _livre(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(origem), str(destino))
    registro.anotar('movido', origem, destino)
    return destino


def gravar_marcada(img, exif, destino, origem, registro):
    destino = _livre(Path(destino).with_suffix('.jpg'))
    destino.parent.mkdir(parents=True, exist_ok=True)
    tmp = destino.with_name(destino.name + '.tmp')
    img.save(tmp, format='JPEG', quality=92, exif=exif)
    os.replace(tmp, destino)
    registro.anotar('criado', origem, destino)
    return destino


def listar_entrada(entrada, saida):
    """Imagens da pasta de entrada (com subpastas), ignorando a pasta de saída se estiver dentro dela."""
    entrada, saida = Path(entrada).resolve(), Path(saida).resolve()
    return sorted(p for p in entrada.rglob('*')
                  if p.is_file() and p.suffix.lower() in IMG_EXTS and saida not in p.resolve().parents)


def nome_saida(caminho, entrada):
    """Nome plano e único: subpastas viram prefixo (camera1/IMG_0001.JPG -> camera1__IMG_0001.JPG)."""
    return '__'.join(Path(caminho).relative_to(entrada).parts)


# ---------------------------------------------------------------- pipeline

@dataclass
class Triagem:
    detector: Detector
    classificador: Classificador
    limiares: Limiares
    sempre_revisar: set = field(default_factory=set)
    margem: float = 0.05

    def analisar(self, img):
        """Detecções (com a classe dos animais) e a decisão, sem mexer em arquivo nenhum."""
        dets = self.detector(img)
        animais = [d for d in dets if d.categoria == 'animal']
        for d, (classe, conf) in zip(animais, self.classificador.prever(
                [self.classificador.recortar(img, d.caixa, self.margem) for d in animais])):
            d.classe, d.conf_classe = classe, conf
        destinos, automatica = decidir(dets, self.limiares, self.sempre_revisar)
        return dets, destinos, automatica

    def processar_pasta(self, entrada, saida, simular=False, progresso=None):
        """Classifica todas as imagens de `entrada`. Retomável: as já processadas saíram da pasta de entrada.
        `progresso(i, n, arquivo)` é chamado a cada imagem (para barra de progresso). Devolve as linhas."""
        entrada, saida = Path(entrada).resolve(), Path(saida).resolve()
        if entrada == saida:
            raise ValueError('A pasta de saída tem de ser diferente da de entrada.')
        if saida in entrada.parents:   # senão listar_entrada ignora todas as fotos (estariam "dentro" da saída)
            raise ValueError('A pasta de saída não pode conter a de entrada: escolha uma pasta separada.')
        saida.mkdir(parents=True, exist_ok=True)
        lote = time.strftime('%Y-%m-%d_%H%M%S')
        fotos = listar_entrada(entrada, saida)
        arq_res = saida / (SIMULACAO if simular else RESULTADOS)
        novo = simular or not arq_res.exists()
        f_res = open(arq_res, 'w' if simular else 'a', newline='', encoding='utf-8')
        w_res = csv.DictWriter(f_res, CAMPOS_RESULTADOS)
        if novo:
            w_res.writeheader()
        registro = None if simular else Registro(saida, lote)
        linhas = []
        try:
            for i, foto in enumerate(fotos):
                if progresso:
                    progresso(i, len(fotos), foto)
                novas = self._processar_foto(foto, entrada, saida, lote, registro)
                w_res.writerows(novas)
                f_res.flush()
                linhas += novas
            if progresso:
                progresso(len(fotos), len(fotos), None)
        finally:
            f_res.close()
            if registro:
                registro.fechar()
        return linhas

    def _processar_foto(self, foto, entrada, saida, lote, registro):
        t0 = time.time()
        rel = foto.relative_to(entrada).as_posix()
        base = dict(lote=lote, arquivo=rel)
        try:
            img, exif = abrir(foto)
            dets, destinos, automatica = self.analisar(img)
            original_em = ''
            if registro:
                for sobra in registro.criadas.pop(str(foto), []):   # restos de uma tentativa interrompida
                    Path(sobra).unlink(missing_ok=True)
                nome = nome_saida(foto, entrada)
                if destinos == [VAZIA]:
                    original_em = mover(foto, saida / VAZIA / nome, registro)
                else:
                    marcada = desenhar(img, dets, self.limiares)
                    for d in destinos:
                        gravar_marcada(marcada, exif, saida / d / nome, foto, registro)
                    pasta_orig = saida / REVISAO / ORIGINAIS if REVISAO in destinos else saida / ORIGINAIS
                    original_em = mover(foto, pasta_orig / nome, registro)
                original_em = Path(original_em).relative_to(saida).as_posix()
        except Exception as ex:  # imagem corrompida etc.: fica na entrada e é tentada de novo na próxima vez
            return [dict(base, erro=repr(ex), segundos=round(time.time() - t0, 2))]

        comum = dict(base, n_deteccoes=len(dets), automatica='sim' if automatica else 'nao',
                     destinos=';'.join(destinos), original_em=original_em, segundos=round(time.time() - t0, 2))
        if not dets:
            return [comum]
        w, h = img.size
        return [dict(comum, deteccao=k, categoria_detector=d.categoria, conf_detector=round(d.confianca, 3),
                     x1=round(d.caixa[0] / w, 4), y1=round(d.caixa[1] / h, 4),
                     x2=round(d.caixa[2] / w, 4), y2=round(d.caixa[3] / h, 4),
                     classe=d.classe or '', conf_classe='' if d.conf_classe is None else round(d.conf_classe, 4))
                for k, d in enumerate(dets, 1)]


# ---------------------------------------------------------------- desfazer

def desfazer(saida, lote=None):
    """Lê log_movimentos.csv de trás para frente: apaga as cópias marcadas e devolve as originais.
    Com `lote`, só esse lote. O que foi desfeito sai do log (o log antigo é guardado com a data);
    o que falhou fica no log para tentar de novo. Devolve (desfeitas, falhas)."""
    saida = Path(saida)
    arq = saida / LOG
    if not arq.exists():
        raise FileNotFoundError(f'Sem {LOG} em {saida}: nada a desfazer.')
    with open(arq, newline='', encoding='utf-8') as f:
        ops = list(csv.DictReader(f))
    alvo = [o for o in ops if lote is None or o['lote'] == lote]
    manter = [o for o in ops if not (lote is None or o['lote'] == lote)]
    feitas, falhas = 0, []
    for o in reversed(alvo):
        origem, destino = Path(o['origem']), Path(o['destino'])
        try:
            if o['operacao'] == 'criado':
                destino.unlink(missing_ok=True)
            elif o['operacao'] == 'movido':
                if not destino.exists():
                    if origem.exists():   # já devolvida antes
                        continue
                    raise FileNotFoundError(f'{destino} não existe')
                if origem.exists():
                    raise FileExistsError(f'{origem} já existe; não sobrescrevo')
                origem.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(destino), str(origem))
            feitas += 1
        except Exception as ex:
            falhas.append(dict(o, erro=repr(ex)))
    carimbo = time.strftime('%Y-%m-%d_%H%M%S')
    arq.rename(saida / f'log_movimentos_desfeito_{carimbo}.csv')
    restante = manter + [{k: f[k] for k in CAMPOS_LOG} for f in falhas]
    if restante:
        with open(arq, 'w', newline='', encoding='utf-8') as f:
            w = csv.DictWriter(f, CAMPOS_LOG)
            w.writeheader()
            w.writerows(sorted(restante, key=lambda o: o['quando']))
    res = saida / RESULTADOS
    if res.exists():   # as linhas dos lotes desfeitos saem do resultados.csv e vão para um arquivo à parte
        with open(res, newline='', encoding='utf-8') as f:
            linhas = list(csv.DictReader(f))
        sai = [r for r in linhas if lote is None or r['lote'] == lote]
        fica = [r for r in linhas if not (lote is None or r['lote'] == lote)]
        for nome, rs in ((f'resultados_desfeito_{carimbo}.csv', sai), (RESULTADOS, fica)):
            if rs:
                with open(saida / nome, 'w', newline='', encoding='utf-8') as f:
                    w = csv.DictWriter(f, CAMPOS_RESULTADOS)
                    w.writeheader()
                    w.writerows(rs)
        if not fica:
            res.unlink()
    # pastas que ficaram vazias
    for p in sorted((p for p in saida.rglob('*') if p.is_dir()), key=lambda p: -len(p.parts)):
        if not any(p.iterdir()):
            p.rmdir()
    return feitas, falhas
