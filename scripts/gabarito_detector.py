"""Gabarito para avaliar o detector: há um animal VISÍVEL nesta foto? Não move nada.

Mostra as fotos de espécie que ninguém conferiu (as que não geraram recorte no notebook 01): o rótulo delas vem
da sequência, e o animal pode não estar neste quadro. A resposta vai para <base>/gabarito_detector.csv e entra
em scripts/avaliar_detector.py. Teste primeiro; retomável.

    .venv-md\\Scripts\\python scripts/gabarito_detector.py [--split test test_camtrap] [--todas-fontes]

Teclas:
    A            tem animal visível (mesmo pequeno, escuro ou cortado na borda)
    V            não tem animal
    I            incerto (fica fora das contas)
    B            mostrar/esconder as caixas do detector (escondidas por padrão, para não induzir)
    Z            ampliar/voltar (amplia a região das caixas, ou o centro se não houver caixa)
    → / S        pular          ← / Backspace  desfazer a última resposta          Esc  sair
"""
import argparse
import sys
import time
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps, ImageTk

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fauna.config import carregar  # noqa: E402
from fauna.gabarito import GABARITO, deteccoes, gravar_gabarito, imagens, ler_csv, pendentes  # noqa: E402

ORDEM_SPLIT = {'test': 0, 'test_camtrap': 1, 'val': 2, 'train': 3}
FONTES_FOTOARMADILHA = ('gbif', 'lila', 'camtrap')
RESPOSTAS = {'a': 'sim', 'v': 'nao', 'i': 'incerto'}
NOMES = {'sim': 'TEM ANIMAL', 'nao': 'sem animal', 'incerto': 'incerto'}


class App:
    def __init__(self, base, fila, imgs, modelo):
        self.base, self.fila, self.imgs = base, fila, imgs
        self.det = deteccoes(base, modelo)
        self.linhas = ler_csv(base / GABARITO)
        self.k, self.caixas, self.zoom, self.cache = 0, False, False, {}
        self.root = tk.Tk()
        self.root.title('Gabarito do detector')
        self.root.configure(bg='#111')
        self.root.geometry('1400x900')
        self.topo = tk.Label(self.root, bg='#111', fg='#ddd', font=('Segoe UI', 12), anchor='w')
        self.topo.pack(fill='x', padx=10, pady=(8, 0))
        self.tela = tk.Label(self.root, bg='#111')
        self.tela.pack(fill='both', expand=True)
        self.rodape = tk.Label(self.root, bg='#111', fg='#999', font=('Segoe UI', 10),
                               text='A tem animal   V sem animal   I incerto   B caixas   Z ampliar   '
                                    '→ pular   ← desfazer   Esc sair')
        self.rodape.pack(fill='x', pady=(0, 8))
        for t, r in RESPOSTAS.items():
            self.root.bind(t, lambda e, r=r: self.responder(r))
            self.root.bind(t.upper(), lambda e, r=r: self.responder(r))
        for t in ('<Right>', 's', 'S'):
            self.root.bind(t, lambda e: self.ir(1))
        for t in ('<Left>', '<BackSpace>'):
            self.root.bind(t, lambda e: self.desfazer())
        for t in ('b', 'B'):
            self.root.bind(t, lambda e: self.alternar('caixas'))
        for t in ('z', 'Z'):
            self.root.bind(t, lambda e: self.alternar('zoom'))
        self.root.bind('<Escape>', lambda e: self.root.destroy())
        self.root.bind('<Configure>', lambda e: self.root.after_idle(self.mostrar) if e.widget is self.root else None)
        self.root.after(50, self.mostrar)

    def abrir(self, im):
        if im not in self.cache:
            self.cache = {im: ImageOps.exif_transpose(Image.open(self.base / 'imagens_brutas' / im)).convert('RGB')}
        return self.cache[im]

    def mostrar(self):
        if self.k >= len(self.fila):
            self.topo.config(text=f'Pronto: nenhuma foto pendente nesta seleção. Respostas em {GABARITO}.')
            self.tela.config(image='')
            return
        im = self.fila[self.k]
        img = self.abrir(im).copy()
        dets = self.det.get(im, [])
        if self.caixas:
            d = ImageDraw.Draw(img)
            for x in dets:
                d.rectangle([x['x1'], x['y1'], x['x2'], x['y2']], outline=(255, 60, 60), width=max(2, img.width // 400))
                d.text((x['x1'] + 4, x['y1'] + 4), f"{x['rotulo']} {x['conf']:.2f}", fill=(255, 255, 0))
        if self.zoom:
            if dets:
                x1, y1 = min(x['x1'] for x in dets), min(x['y1'] for x in dets)
                x2, y2 = max(x['x2'] for x in dets), max(x['y2'] for x in dets)
            else:
                x1, y1, x2, y2 = img.width / 4, img.height / 4, img.width * 3 / 4, img.height * 3 / 4
            lado = max(x2 - x1, y2 - y1, min(img.size) / 4) * 1.4
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            img = img.crop((int(max(0, cx - lado / 2)), int(max(0, cy - lado / 2)),
                            int(min(img.width, cx + lado / 2)), int(min(img.height, cy + lado / 2))))
        w = max(200, self.tela.winfo_width() - 10)
        h = max(200, self.tela.winfo_height() - 10)
        esc = min(w / img.width, h / img.height)
        img = img.resize((max(1, int(img.width * esc)), max(1, int(img.height * esc))), Image.LANCZOS)
        self.foto = ImageTk.PhotoImage(img)
        self.tela.config(image=self.foto)
        l = self.imgs[im]
        maior = max((x['conf'] for x in dets), default=0)
        self.topo.config(text=f'{self.k + 1}/{len(self.fila)}   {l["split"]}   pasta: {l["especie"]}   '
                              f'fonte: {l["fonte"]}   {Path(im).name}'
                              + (f'   maior caixa: {maior:.2f}' if self.caixas else '')
                              + ('   [ampliada]' if self.zoom else ''))

    def alternar(self, qual):
        setattr(self, qual, not getattr(self, qual))
        self.mostrar()

    def ir(self, passo):
        self.k = max(0, min(len(self.fila), self.k + passo))
        self.zoom = False
        self.mostrar()

    def responder(self, resp):
        if self.k >= len(self.fila):
            return
        im = self.fila[self.k]
        self.linhas = [l for l in self.linhas if l['imagem'] != im]
        self.linhas.append({'data': time.strftime('%Y-%m-%d %H:%M:%S'), 'imagem': im, 'tem_animal': resp})
        gravar_gabarito(self.base, self.linhas)
        self.root.title(f'Gabarito do detector: {NOMES[resp]}')
        self.ir(1)

    def desfazer(self):
        if self.k == 0:
            return
        anterior = self.fila[self.k - 1]
        self.linhas = [l for l in self.linhas if l['imagem'] != anterior]
        gravar_gabarito(self.base, self.linhas)
        self.root.title('Gabarito do detector: desfeito')
        self.ir(-1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--split', nargs='+', choices=list(ORDEM_SPLIT))
    ap.add_argument('--todas-fontes', action='store_true', help='inclui Roboflow e iNaturalist')
    ap.add_argument('--base', type=Path, help='pasta fotoarmadilhas (padrão: do config.yaml)')
    a = ap.parse_args()
    cfg = carregar(Path(__file__).resolve().parent.parent / 'config.yaml')
    base = a.base or cfg['caminhos']['base']
    imgs = imagens(base)
    fila = [im for im in pendentes(base, imgs)
            if (a.todas_fontes or imgs[im]['fonte'].startswith(FONTES_FOTOARMADILHA))
            and (not a.split or imgs[im]['split'] in a.split)]
    fila.sort(key=lambda im: (ORDEM_SPLIT.get(imgs[im]['split'], 9), imgs[im]['especie'], im))
    print(f'{len(fila)} fotos para conferir')
    if fila:
        App(base, fila, imgs, cfg['deteccao']['modelo']).root.mainloop()


if __name__ == '__main__':
    main()
