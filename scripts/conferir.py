"""Conferência visual das fotos de treino: uma janela mostra cada foto com as caixas do MegaDetector e
você decide com uma tecla. As decisões MOVEM a foto (com a sua linha do atribuicoes.csv), nada é apagado.

    python scripts/conferir.py                          todas as fotos que geraram recortes (teste primeiro)
    python scripts/conferir.py --classe lobo            só uma classe
    python scripts/conferir.py --split test val         só alguns splits
    python scripts/conferir.py --fonte gbif             só fontes que começam assim

Teclas:
    Enter / Espaço   certa: fica onde está
    X / Delete       descartar: sem o animal, animal irreconhecível, não é foto de verdade
                     -> descartados/conferencia_descartadas/
    V                várias espécies na mesma foto (os recortes herdariam um rótulo só)
                     -> descartados/conferencia_varias_especies/
    1 2 3 4 5        é OUTRA classe: 1 lobo, 2 javali, 3 corço, 4 outras_especies, 5 vazia
                     -> imagens_brutas/<classe nova>/<mesma fonte>/
    → / S            pular (decide depois)
    ← / Backspace    desfazer a última decisão (devolve a foto)
    Esc              sair (o progresso fica salvo)

Usa saida_etapa1/recortes.csv e as imagens anotadas do notebook 01: rode o notebook 01 antes. Retomável: as
decisões ficam em <base>/conferencia.csv e fotos já decididas não aparecem de novo. Depois de conferir,
rode o notebook 01 outra vez para refazer a divisão e os recortes.
"""
import argparse
import csv
import shutil
import sys
import threading
import time
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageTk

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from fauna.config import carregar  # noqa: E402

CLASSES = {'1': 'lobo', '2': 'javali', '3': 'corco', '4': 'outras_especies', '5': 'vazia'}
DESCARTE = {'descartar': 'conferencia_descartadas', 'varias': 'conferencia_varias_especies'}
ORDEM_SPLIT = {'test': 0, 'test_camtrap': 1, 'val': 2, 'train': 3}
CAMPOS_LOG = ['data', 'imagem', 'decisao', 'destino']


# ------------------------------------------------------------------ arquivos

def ler_csv(caminho):
    if not caminho.exists():
        return [], None
    with open(caminho, encoding='utf-8', newline='') as f:
        r = csv.DictReader(f)
        return list(r), r.fieldnames


def gravar_csv(caminho, linhas, campos):
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with open(caminho, 'w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=campos)
        w.writeheader()
        w.writerows(linhas)


def mover_foto(origem, destino):
    """Move a foto e transfere a sua linha do atribuicoes.csv da pasta de origem para a de destino."""
    if destino.exists():
        raise FileExistsError(destino)
    destino.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(str(origem), str(destino))
    linhas, campos = ler_csv(origem.parent / 'atribuicoes.csv')
    minha = [l for l in linhas if l.get('arquivo') == origem.name]
    if minha:
        gravar_csv(origem.parent / 'atribuicoes.csv', [l for l in linhas if l.get('arquivo') != origem.name], campos)
        destino_linhas, destino_campos = ler_csv(destino.parent / 'atribuicoes.csv')
        gravar_csv(destino.parent / 'atribuicoes.csv', destino_linhas + minha, destino_campos or campos)


class Conferencia:
    def __init__(self, base, filtros):
        self.base = base
        self.brutas = base / 'imagens_brutas'
        self.etapa1 = base / 'saida_etapa1'
        self.log_path = base / 'conferencia.csv'
        self.log, _ = ler_csv(self.log_path)
        ja = {l['imagem'] for l in self.log} | {l['destino'] for l in self.log}

        recortes, _ = ler_csv(self.etapa1 / 'recortes.csv')
        imagens = {l['imagem']: l for l in ler_csv(self.etapa1 / 'imagens.csv')[0]}
        if not recortes:
            raise SystemExit('Não achei saida_etapa1/recortes.csv: rode o notebook 01 antes.')
        fila = {}
        for r in recortes:
            img = r['imagem']
            if img in ja or img in fila or not (self.brutas / img).exists():
                continue
            if filtros.classe and r['especie'] not in filtros.classe:
                continue
            if filtros.split and r['split'] not in filtros.split:
                continue
            if filtros.fonte and not r['fonte'].startswith(tuple(filtros.fonte)):
                continue
            fila[img] = dict(r, anotada=imagens.get(img, {}).get('anotada', ''),
                             n_animais=imagens.get(img, {}).get('n_animais', r['n_animais_imagem']))
        self.fila = sorted(fila.values(), key=lambda r: (ORDEM_SPLIT.get(r['split'], 9), r['especie'], r['imagem']))
        self.atrib = {}   # cache: pasta -> {arquivo: linha}

    def info(self, item):
        """Texto extra do atribuicoes.csv: espécie original, conjunto de dados e licença."""
        pasta = (self.brutas / item['imagem']).parent
        if pasta not in self.atrib:
            self.atrib[pasta] = {l['arquivo']: l for l in ler_csv(pasta / 'atribuicoes.csv')[0]}
        l = self.atrib[pasta].get(Path(item['imagem']).name, {})
        partes = [l.get('nome_gbif') or l.get('cientifico') or l.get('taxon') or l.get('rotulo') or '',
                  l.get('dataset') or l.get('observador') or '', l.get('local') or '']
        return '  |  '.join(p for p in partes if p)

    def caminho_exibicao(self, item):
        anot = self.etapa1 / item['anotada'] if item.get('anotada') else None
        return anot if anot and anot.exists() else self.brutas / item['imagem']

    def decidir(self, item, decisao):
        rel = item['imagem']
        origem = self.brutas / rel
        partes = Path(rel).parts   # classe/fonte/arquivo ou classe/arquivo (Roboflow)
        if decisao == 'ok':
            destino_rel = rel
        elif decisao in DESCARTE:
            destino = self.base / 'descartados' / DESCARTE[decisao] / rel
            destino_rel = destino.relative_to(self.base).as_posix()
            mover_foto(origem, destino)
            self.atrib.pop(origem.parent, None)
        else:   # outra classe
            destino_rel = Path(decisao, *partes[1:]).as_posix()
            mover_foto(origem, self.brutas / destino_rel)
            self.atrib.pop(origem.parent, None)
            destino_rel = 'imagens_brutas/' + destino_rel
        linha = dict(data=time.strftime('%Y-%m-%d %H:%M:%S'), imagem=rel, decisao=decisao,
                     destino='' if decisao == 'ok' else destino_rel)
        self.log.append(linha)
        gravar_csv(self.log_path, self.log, CAMPOS_LOG)

    def desfazer(self):
        if not self.log:
            return None
        ultima = self.log.pop()
        if ultima['decisao'] != 'ok':
            mover_foto(self.base / ultima['destino'], self.brutas / ultima['imagem'])
            self.atrib.clear()
        gravar_csv(self.log_path, self.log, CAMPOS_LOG)
        return ultima['imagem']


# ------------------------------------------------------------------ janela

class Janela:
    def __init__(self, conf):
        self.conf, self.i, self.cache = conf, 0, {}
        self.historico = []   # posições decididas nesta sessão, para o desfazer voltar a elas
        self.root = tk.Tk()
        self.root.title('Conferência das fotos de treino')
        self.root.configure(bg='#202020')
        self.root.state('zoomed') if sys.platform == 'win32' else self.root.geometry('1400x900')
        self.topo = tk.Label(self.root, font=('Segoe UI', 14, 'bold'), fg='white', bg='#202020', anchor='w')
        self.topo.pack(fill='x', padx=10, pady=(8, 0))
        self.sub = tk.Label(self.root, font=('Segoe UI', 10), fg='#bbbbbb', bg='#202020', anchor='w')
        self.sub.pack(fill='x', padx=10)
        self.tela = tk.Label(self.root, bg='#202020')
        self.tela.pack(fill='both', expand=True)
        barra = tk.Frame(self.root, bg='#202020')
        barra.pack(fill='x', pady=8)
        botoes = [('✓ Certa (Enter)', 'ok', '#2e7d32'), ('✗ Descartar (X)', 'descartar', '#c62828'),
                  ('Várias espécies (V)', 'varias', '#6a1b9a')]
        botoes += [(f'{k} {c}', c, '#1565c0') for k, c in CLASSES.items()]
        botoes += [('Pular (→)', 'pular', '#555555'), ('Desfazer (←)', 'desfazer', '#555555')]
        for texto, acao, cor in botoes:
            tk.Button(barra, text=texto, bg=cor, fg='white', font=('Segoe UI', 10, 'bold'), relief='flat',
                      padx=10, pady=4, command=lambda a=acao: self.acao(a)).pack(side='left', padx=4)
        self.status = tk.Label(self.root, font=('Segoe UI', 10), fg='#ffcc80', bg='#202020', anchor='w')
        self.status.pack(fill='x', padx=10, pady=(0, 6))
        teclas = {'<Return>': 'ok', '<space>': 'ok', '<Delete>': 'descartar', 'x': 'descartar', 'X': 'descartar',
                  'v': 'varias', 'V': 'varias', '<Right>': 'pular', 's': 'pular', 'S': 'pular',
                  '<Left>': 'desfazer', '<BackSpace>': 'desfazer', '<Escape>': 'sair'}
        teclas.update({k: c for k, c in CLASSES.items()})
        for tecla, acao in teclas.items():
            self.root.bind(tecla, lambda e, a=acao: self.acao(a))
        self.root.bind('<Configure>', lambda e: self.root.after_idle(self.mostrar) if e.widget is self.root else None)
        self.root.after(100, self.mostrar)

    def atual(self):
        return self.conf.fila[self.i] if self.i < len(self.conf.fila) else None

    def carregar(self, item, w, h):
        chave = (item['imagem'], w, h)
        if chave not in self.cache:
            if len(self.cache) > 12:
                self.cache.clear()
            im = Image.open(self.conf.caminho_exibicao(item)).convert('RGB')
            im.thumbnail((w, h))
            self.cache[chave] = im
        return self.cache[chave]

    def pre_carregar(self, w, h):
        for k in (1, 2):
            if self.i + k < len(self.conf.fila):
                item = self.conf.fila[self.i + k]
                threading.Thread(target=lambda it=item: self.carregar(it, w, h), daemon=True).start()

    def mostrar(self):
        item = self.atual()
        total = len(self.conf.fila)
        if item is None:
            self.topo.config(text=f'Pronto: {total} fotos vistas nesta sessão. Feche a janela (Esc).')
            self.sub.config(text='Depois, rode o notebook 01 de novo para refazer a divisão e os recortes.')
            self.tela.config(image='')
            return
        w = max(200, self.root.winfo_width() - 20)
        h = max(200, self.root.winfo_height() - 190)
        try:
            im = self.carregar(item, w, h)
        except Exception as e:
            self.status.config(text=f'Não consegui abrir {item["imagem"]}: {e}')
            return
        self.foto = ImageTk.PhotoImage(im)
        self.tela.config(image=self.foto)
        self.topo.config(text=f'[{self.i + 1}/{total}]  pasta: {item["especie"].upper()}   split: {item["split"]}   '
                              f'animais detectados: {item["n_animais"]}')
        self.sub.config(text=f'{item["imagem"]}    {self.conf.info(item)}')
        self.pre_carregar(w, h)

    def acao(self, acao):
        if acao == 'sair':
            self.root.destroy()
            return
        if acao == 'desfazer':
            try:
                img = self.conf.desfazer()
            except Exception as e:
                self.status.config(text=f'Erro ao desfazer: {e}')
                return
            if img:
                if self.historico:
                    self.i = self.historico.pop()
                self.status.config(text=f'Desfeito: {img}')
            else:
                self.status.config(text='Nada para desfazer.')
            self.mostrar()
            return
        item = self.atual()
        if item is None:
            return
        if acao != 'pular':
            try:
                self.conf.decidir(item, acao)
            except Exception as e:
                self.status.config(text=f'Erro: {e}')
                return
            nomes = {'ok': 'certa', 'descartar': 'descartada', 'varias': 'várias espécies'}
            self.status.config(text=f'{Path(item["imagem"]).name}: {nomes.get(acao, "movida para " + acao)}')
            self.historico.append(self.i)
        self.i += 1
        self.mostrar()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--classe', nargs='+', choices=sorted(set(CLASSES.values())))
    ap.add_argument('--split', nargs='+', choices=list(ORDEM_SPLIT))
    ap.add_argument('--fonte', nargs='+', help='prefixos de fonte, ex.: gbif lila')
    ap.add_argument('--base', type=Path, help='pasta fotoarmadilhas (padrão: do config.yaml)')
    args = ap.parse_args()
    base = args.base or carregar()['caminhos']['base']
    conf = Conferencia(base, args)
    print(f'{len(conf.fila)} fotos para conferir ({len(conf.log)} já decididas em {conf.log_path}).')
    if not conf.fila:
        return
    Janela(conf).root.mainloop()
    decisoes = {}
    for l in conf.log:
        decisoes[l['decisao']] = decisoes.get(l['decisao'], 0) + 1
    print('Decisões até agora:', decisoes)
    print('Depois de conferir, rode o notebook 01 de novo (refaz a divisão e os recortes).')


if __name__ == '__main__':
    main()
