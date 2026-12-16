"""Interface gráfica da ferramenta de triagem, para quem não usa o terminal.

    .venv-md\\Scripts\\pythonw gui.py          (ou dois cliques em Triagem.bat)

Etapa 1, "Classificar": escolhe a pasta de fotos e a de saída e roda o mesmo processo do classificar.py,
com barra de progresso, botão de parar (retomável) e botão de desfazer o último lote.
Etapa 2, "Revisar": mostra as fotos de revisao_humana/ e a pessoa confirma a classe (teclas 1-6, Enter)
e pode apontar problemas na caixa do detector (D, C, F).
Também sorteia uma amostra de vazia/ para conferir se o detector perdeu algum animal.
As decisões vão para revisoes.csv (ver fauna/revisao.py; números para o artigo: scripts/analisar_revisoes.py).

Visual: tema próprio sobre o ttk 'clam' e componentes simples em Tkinter (sem dependências extras).
"""
import csv
import json
import os
import queue
import threading
import time
import tkinter as tk
import traceback
from collections import Counter
from pathlib import Path
from tkinter import filedialog, messagebox, ttk
from types import SimpleNamespace

from PIL import Image, ImageDraw, ImageOps, ImageTk

from classificar import ler_limiares, localizar_modelo
from fauna import revisao
from fauna.config import carregar
from fauna.pipeline import LOG, OUTROS, REVISAO, VAZIA, Classificador, Triagem, desfazer, detector_do_config

PREFS = Path.home() / '.fauna_triagem.json'
NOMES = {'corco': 'corço', 'outras_especies': 'outras espécies', 'revisao_humana': 'revisão humana',
         'outros': 'pessoas e veículos'}

# ------------------------------------------------------------ visual

FUNDO, SUPERFICIE, BORDA = '#F3F5F2', '#FFFFFF', '#E1E6E0'
TEXTO, MUDO, MUDO_CLARO = '#1E2722', '#66736B', '#A3ACA6'
PRIMARIA, PRIMARIA_ESCURA, PRIMARIA_CLARA = '#2F7A4D', '#25633E', '#E4F1E8'
TRILHO, HOVER, PERIGO, TELA = '#E6EAE5', '#F1F4F0', '#B42318', '#1B201D'
CORES = {'lobo': '#4C6A92', 'javali': '#8A5A3B', 'corco': '#C08A2B', 'outras_especies': '#2E8B7E',
         'outros': '#7B5EA7', 'vazia': '#66736B', 'revisao_humana': '#D9822B'}
FONTES = {'base': ('Segoe UI', 10), 'forte': ('Segoe UI Semibold', 10), 'pequeno': ('Segoe UI', 9),
          'secao': ('Segoe UI Semibold', 8), 'titulo': ('Segoe UI Semibold', 14), 'grande': ('Segoe UI Semibold', 20),
          'medio': ('Segoe UI Semibold', 12), 'botao': ('Segoe UI Semibold', 10)}


def nome(classe):
    return NOMES.get(classe, classe)


def cor(classe):
    return CORES.get(classe, '#5F6B65')


def num(x, casas=1):
    return f'{x:.{casas}f}'.replace('.', ',')


def rotulo(pai, texto='', fonte='base', fg=TEXTO, bg=SUPERFICIE, **kw):
    return tk.Label(pai, text=texto, font=FONTES[fonte], fg=fg, bg=bg, **kw)


def secao(pai, texto, bg=SUPERFICIE):
    """Título pequeno de seção, em maiúsculas."""
    return rotulo(pai, texto.upper(), 'secao', MUDO, bg)


def cartao(pai, titulo=None, subtitulo=None):
    """Cartão branco com borda fina; devolve (moldura, miolo)."""
    moldura = tk.Frame(pai, bg=SUPERFICIE, highlightthickness=1, highlightbackground=BORDA, highlightcolor=BORDA)
    miolo = tk.Frame(moldura, bg=SUPERFICIE)
    miolo.pack(fill='both', expand=True, padx=20, pady=16)
    if titulo:
        rotulo(miolo, titulo, 'medio').pack(anchor='w')
    if subtitulo:
        rotulo(miolo, subtitulo, 'pequeno', MUDO).pack(anchor='w', pady=(0, 10))
    return moldura, miolo


def barrinha(pai, fracao, cor_barra, largura=140, altura=8, bg=SUPERFICIE):
    """Barra horizontal arredondada (0 a 1)."""
    c = tk.Canvas(pai, width=largura, height=altura, bg=bg, highlightthickness=0)
    r = altura / 2
    c.create_line(r, r, largura - r, r, width=altura, capstyle='round', fill=TRILHO)
    if fracao > 0:
        c.create_line(r, r, r + max(0.0, min(1.0, fracao)) * (largura - altura), r, width=altura,
                      capstyle='round', fill=cor_barra)
    return c


def pegada(tamanho, cor_rgb=(47, 122, 77)):
    """Ícone de pegada (desenhado em 4x e reduzido, para ficar suave)."""
    n = 256
    im = Image.new('RGBA', (n, n), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.ellipse((60, 118, 196, 236), fill=cor_rgb)
    for caixa in ((18, 70, 74, 140), (70, 18, 124, 96), (132, 18, 186, 96), (182, 70, 238, 140)):
        d.ellipse(caixa, fill=cor_rgb)
    return im.resize((tamanho, tamanho), Image.LANCZOS)


def aplicar_tema(raiz):
    raiz.configure(bg=FUNDO)
    st = ttk.Style(raiz)
    st.theme_use('clam')
    st.configure('.', font=FONTES['base'], background=SUPERFICIE, foreground=TEXTO)
    st.configure('TButton', padding=(14, 7), background=SUPERFICIE, bordercolor='#CDD4CC', lightcolor=SUPERFICIE,
                 darkcolor=SUPERFICIE, font=FONTES['botao'], borderwidth=1, focuscolor=SUPERFICIE)
    st.map('TButton', background=[('disabled', SUPERFICIE), ('pressed', TRILHO), ('active', HOVER)],
           foreground=[('disabled', MUDO_CLARO)], lightcolor=[('active', HOVER)], darkcolor=[('active', HOVER)])
    st.configure('Primario.TButton', background=PRIMARIA, foreground='white', bordercolor=PRIMARIA,
                 lightcolor=PRIMARIA, darkcolor=PRIMARIA, padding=(18, 10), focuscolor=PRIMARIA)
    st.map('Primario.TButton',
           background=[('disabled', '#A8C7B3'), ('pressed', PRIMARIA_ESCURA), ('active', PRIMARIA_ESCURA)],
           bordercolor=[('disabled', '#A8C7B3'), ('active', PRIMARIA_ESCURA)],
           lightcolor=[('disabled', '#A8C7B3'), ('active', PRIMARIA_ESCURA)],
           darkcolor=[('disabled', '#A8C7B3'), ('active', PRIMARIA_ESCURA)], foreground=[('disabled', 'white')])
    st.configure('Perigo.TButton', foreground=PERIGO)
    st.configure('Fantasma.TButton', bordercolor=SUPERFICIE, padding=(8, 5), foreground=PRIMARIA)
    st.map('Fantasma.TButton', bordercolor=[('active', HOVER)])
    st.configure('Pequeno.TButton', padding=(10, 4), font=FONTES['pequeno'])
    st.configure('TEntry', fieldbackground=SUPERFICIE, bordercolor=BORDA, lightcolor=BORDA, darkcolor=BORDA,
                 padding=7, insertcolor=TEXTO)
    st.map('TEntry', bordercolor=[('focus', PRIMARIA)], lightcolor=[('focus', PRIMARIA)])
    st.configure('TSpinbox', fieldbackground=SUPERFICIE, bordercolor=BORDA, lightcolor=BORDA, darkcolor=BORDA,
                 arrowcolor=MUDO, background=SUPERFICIE, padding=5, arrowsize=12)
    st.map('TSpinbox', bordercolor=[('focus', PRIMARIA)], lightcolor=[('focus', PRIMARIA)])


class Barra(tk.Canvas):
    """Barra de progresso fina e arredondada."""

    def __init__(self, pai, altura=8, cor_barra=PRIMARIA, bg=SUPERFICIE):
        super().__init__(pai, height=altura, bg=bg, highlightthickness=0)
        self.altura, self.cor, self.fracao = altura, cor_barra, 0.0
        self.bind('<Configure>', lambda e: self._pintar())

    def set(self, fracao):
        self.fracao = max(0.0, min(1.0, fracao))
        self._pintar()

    def _pintar(self):
        self.delete('all')
        w, r = self.winfo_width(), self.altura / 2
        if w < self.altura * 2:
            return
        self.create_line(r, r, w - r, r, width=self.altura, capstyle='round', fill=TRILHO)
        if self.fracao > 0:
            self.create_line(r, r, r + self.fracao * (w - self.altura), r, width=self.altura, capstyle='round',
                             fill=self.cor)


class Deslizante(tk.Canvas):
    """Controle deslizante ligado a um DoubleVar (trilho fino, botão redondo), arredondado em `casas`."""

    def __init__(self, pai, var, de=0.0, ate=1.0, casas=2, bg=SUPERFICIE):
        super().__init__(pai, height=26, bg=bg, highlightthickness=0, cursor='hand2')
        self.var, self.de, self.ate, self.casas = var, de, ate, casas
        for ev in ('<Button-1>', '<B1-Motion>'):
            self.bind(ev, self._arrastar)
        self.bind('<Configure>', lambda e: self._pintar())
        var.trace_add('write', lambda *_: self._pintar())

    def _x(self, valor):
        w = self.winfo_width()
        return 11 + (valor - self.de) / (self.ate - self.de) * (w - 22)

    def _arrastar(self, e):
        w = self.winfo_width()
        f = max(0.0, min(1.0, (e.x - 11) / max(w - 22, 1)))
        self.var.set(round(self.de + f * (self.ate - self.de), self.casas))

    def _pintar(self):
        self.delete('all')
        if self.winfo_width() < 30:
            return
        try:
            v = max(self.de, min(self.ate, float(self.var.get())))
        except (tk.TclError, ValueError):
            return
        x, y = self._x(v), 13
        self.create_line(11, y, self.winfo_width() - 11, y, width=6, capstyle='round', fill=TRILHO)
        self.create_line(11, y, x, y, width=6, capstyle='round', fill=PRIMARIA)
        self.create_oval(x - 9, y - 9, x + 9, y + 9, fill=SUPERFICIE, outline=PRIMARIA, width=3)


class Chip(tk.Label):
    """Botão de alternar (liga/desliga) ligado a um BooleanVar; aceso com a cor dada."""

    def __init__(self, pai, texto, var, cor_acesa=PRIMARIA, tecla=None, comando=None, fonte='forte', **kw):
        super().__init__(pai, font=FONTES[fonte], cursor='hand2', bd=0, highlightthickness=1, anchor='w',
                         padx=kw.pop('padx', 12), pady=kw.pop('pady', 7), **kw)
        self.texto, self.var, self.cor, self.tecla, self.comando = texto, var, cor_acesa, tecla, comando
        self._ativo, self._sobre = True, False
        var.trace_add('write', lambda *_: self._pintar())
        self.bind('<Button-1>', self._clique)
        self.bind('<Enter>', lambda e: self._hover(True))
        self.bind('<Leave>', lambda e: self._hover(False))
        self._pintar()

    def _clique(self, _):
        if self._ativo:
            self.var.set(not self.var.get())
            if self.comando:
                self.comando()

    def _hover(self, sim):
        self._sobre = sim
        self._pintar()

    def ativar(self, sim):
        self._ativo = sim
        self.config(cursor='hand2' if sim else 'arrow')
        self._pintar()

    def _pintar(self):
        aceso = self.var.get() and self._ativo
        prefixo = f'{self.tecla}   ' if self.tecla else ''
        self.config(text=f'{prefixo}{self.texto}{"   ✓" if aceso else ""}')
        if not self._ativo:
            self.config(bg=SUPERFICIE, fg=MUDO_CLARO, highlightbackground=TRILHO, highlightcolor=TRILHO)
        elif aceso:
            self.config(bg=self.cor, fg='white', highlightbackground=self.cor, highlightcolor=self.cor)
        else:
            self.config(bg=HOVER if self._sobre else SUPERFICIE, fg=TEXTO,
                        highlightbackground=MUDO_CLARO if self._sobre else BORDA, highlightcolor=BORDA)


class Segmentado(tk.Frame):
    """Controle segmentado (escolha única), estilo pílula."""

    def __init__(self, pai, var, opcoes, comando):
        super().__init__(pai, bg=TRILHO, padx=3, pady=3)
        self.var, self.itens = var, {}
        for valor, texto in opcoes:
            item = tk.Label(self, text=texto, font=FONTES['forte'], padx=10, pady=6, cursor='hand2', bd=0)
            item.pack(side='left', expand=True, fill='x')
            item.bind('<Button-1>', lambda e, v=valor: (var.set(v), comando()))
            self.itens[valor] = item
        var.trace_add('write', lambda *_: self._pintar())
        self._pintar()

    def rotular(self, valor, texto):
        self.itens[valor].config(text=texto)

    def _pintar(self):
        for valor, item in self.itens.items():
            sel = valor == self.var.get()
            item.config(bg=SUPERFICIE if sel else TRILHO, fg=PRIMARIA if sel else MUDO)


class Paginas:
    """Etapas no cabeçalho (no lugar de um ttk.Notebook; mesma API: select, index)."""

    def __init__(self, cabecalho, corpo, ao_trocar):
        self.cabecalho, self.corpo, self.ao_trocar = cabecalho, corpo, ao_trocar
        self.paginas, self.abas, self.atual = [], [], None

    def add(self, pagina, texto):
        i = len(self.paginas)
        aba = tk.Frame(self.cabecalho, bg=SUPERFICIE, cursor='hand2')
        aba.pack(side='left', padx=4)
        numero = tk.Label(aba, text=str(i + 1), font=FONTES['forte'], width=2, bd=0)
        numero.pack(side='left', pady=(14, 11), padx=(6, 6))
        txt = rotulo(aba, texto, 'forte')
        txt.pack(side='left', pady=(14, 11), padx=(0, 8))
        risco = tk.Frame(aba, height=3, bg=SUPERFICIE)
        risco.place(relx=0, rely=1, relwidth=1, anchor='sw')
        for w in (aba, numero, txt):
            w.bind('<Button-1>', lambda e, k=i: self.select(k))
        self.paginas.append(pagina)
        self.abas.append((numero, txt, risco))

    def rotular(self, i, texto):
        self.abas[i][1].config(text=texto)

    def select(self, i):
        if self.atual is not None:
            self.paginas[self.atual].pack_forget()
        self.atual = i
        self.paginas[i].pack(fill='both', expand=True)
        for k, (numero, txt, risco) in enumerate(self.abas):
            sel = k == i
            numero.config(bg=PRIMARIA if sel else TRILHO, fg='white' if sel else MUDO)
            txt.config(fg=TEXTO if sel else MUDO)
            risco.config(bg=PRIMARIA if sel else SUPERFICIE)
        self.ao_trocar()

    def index(self, _='current'):
        return self.atual


class Parado(Exception):
    pass


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Triagem de fotoarmadilhas')
        self.minsize(980, 600)
        self.state('zoomed')   # maximizada: a foto da revisão fica maior
        self.report_callback_exception = self._erro_tk
        aplicar_tema(self)
        self._icone = ImageTk.PhotoImage(pegada(64))
        self.iconphoto(True, self._icone)

        self.cfg = carregar()
        self.classes = list(self.cfg['classes']['especies']) + [OUTROS, VAZIA]
        prefs = json.loads(PREFS.read_text(encoding='utf-8')) if PREFS.exists() else {}
        self.entrada = tk.StringVar(value=prefs.get('entrada', ''))
        self.saida = tk.StringVar(value=prefs.get('saida', ''))
        self.simular = tk.BooleanVar(value=False)
        self.limiar = tk.DoubleVar(value=0.5)
        self.fila, self.parar, self._triagem = queue.Queue(), threading.Event(), None

        # cabeçalho
        topo = tk.Frame(self, bg=SUPERFICIE)
        topo.pack(fill='x')
        self._icone_topo = ImageTk.PhotoImage(pegada(30))
        tk.Label(topo, image=self._icone_topo, bg=SUPERFICIE).pack(side='left', padx=(20, 10), pady=10)
        marca = tk.Frame(topo, bg=SUPERFICIE)
        marca.pack(side='left')
        rotulo(marca, 'Triagem de fotoarmadilhas', 'titulo').pack(anchor='w')
        rotulo(marca, 'Trás-os-Montes  ·  lobo-ibérico, javali e corço', 'pequeno', MUDO).pack(anchor='w')
        navegacao = tk.Frame(topo, bg=SUPERFICIE)
        navegacao.pack(side='left', padx=(48, 0), fill='y')
        tk.Frame(self, height=1, bg=BORDA).pack(fill='x')
        corpo = tk.Frame(self, bg=FUNDO)
        corpo.pack(fill='both', expand=True)

        self.abas = Paginas(navegacao, corpo, self._ao_trocar_aba)
        self.pendentes, self.pos, self.feitos, self._amostra_de = [], 0, [], None
        self._montar_classificar(tk.Frame(corpo, bg=FUNDO))
        self._montar_revisao(tk.Frame(corpo, bg=FUNDO))
        self.abas.select(0)
        self.bind('<Key>', self._tecla)
        self.protocol('WM_DELETE_WINDOW', self._fechar)
        self.after(50, self._carregar_limiar)
        self.after(100, self._ler_fila)

    # ------------------------------------------------------------ etapa 1: Classificar

    def _montar_classificar(self, f):
        self.abas.add(f, 'Classificar')
        f.columnconfigure(0, weight=5, uniform='c')
        f.columnconfigure(1, weight=4, uniform='c')
        f.rowconfigure(0, weight=1)
        esq = tk.Frame(f, bg=FUNDO)
        esq.grid(row=0, column=0, sticky='nsew', padx=(24, 12), pady=20)
        dir_ = tk.Frame(f, bg=FUNDO)
        dir_.grid(row=0, column=1, sticky='nsew', padx=(12, 24), pady=20)

        # pastas
        m, c = cartao(esq, 'Pastas', 'As fotos são movidas da primeira para a segunda, já separadas por espécie.')
        m.pack(fill='x')
        c = tk.Frame(c, bg=SUPERFICIE)   # grade própria (o cartão usa pack)
        c.pack(fill='x')
        c.columnconfigure(0, weight=1)
        for lin, (titulo, var, dica) in enumerate([
                ('Fotos para classificar', self.entrada, 'Subpastas incluídas. As fotos saem daqui.'),
                ('Onde guardar o resultado', self.saida, 'Aqui ficam lobo/, javali/, corco/, vazia/, revisão humana…')]):
            rotulo(c, titulo, 'forte').grid(row=3 * lin, column=0, columnspan=2, sticky='w', pady=(6 if lin else 0, 4))
            ttk.Entry(c, textvariable=var).grid(row=3 * lin + 1, column=0, sticky='ew')
            ttk.Button(c, text='Procurar…', command=lambda v=var: self._escolher(v)).grid(
                row=3 * lin + 1, column=1, padx=(8, 0))
            rotulo(c, dica, 'pequeno', MUDO).grid(row=3 * lin + 2, column=0, columnspan=2, sticky='w', pady=(3, 6))

        # opções
        m, c = cartao(esq, 'Opções')
        m.pack(fill='x', pady=16)
        linha = tk.Frame(c, bg=SUPERFICIE)
        linha.pack(fill='x', pady=(6, 0))
        rotulo(linha, 'Confiança mínima para decidir sozinho', 'forte').pack(side='left')
        self.rotulo_limiar = rotulo(linha, '', 'medio', PRIMARIA)
        self.rotulo_limiar.pack(side='right')
        Deslizante(c, self.limiar, 0.5, 1.0).pack(fill='x', pady=(6, 2))
        self.limiar.trace_add('write', lambda *_: self._mostrar_limiar())
        rotulo(c, 'Abaixo dela, a foto vai para a revisão humana. Mais alta = menos erros e mais fotos para revisar.',
               'pequeno', MUDO, wraplength=520, justify='left').pack(anchor='w')
        Chip(c, 'Só simular: não move nada, só gera o relatório', self.simular).pack(anchor='w', pady=(14, 0))
        self.info_modelo = rotulo(c, '', 'pequeno', MUDO_CLARO, wraplength=520, justify='left')
        self.info_modelo.pack(anchor='w', pady=(12, 0))

        # ações
        acoes = tk.Frame(esq, bg=FUNDO)
        acoes.pack(fill='x')
        self.bt_rodar = ttk.Button(acoes, text='▶   Classificar fotos', style='Primario.TButton', command=self._iniciar)
        self.bt_rodar.pack(side='left')
        self.bt_parar = ttk.Button(acoes, text='■  Parar', style='Perigo.TButton', command=self.parar.set,
                                   state='disabled')
        self.bt_parar.pack(side='left', padx=8)
        self.bt_desfazer = ttk.Button(acoes, text='↶  Desfazer o último lote', command=self._desfazer)
        self.bt_desfazer.pack(side='right')
        ttk.Button(acoes, text='Abrir pasta', command=self._abrir_saida).pack(side='right', padx=8)

        # progresso (coluna da direita, acima do resultado)
        m, c = cartao(dir_)
        m.pack(fill='x', pady=(0, 16))
        linha = tk.Frame(c, bg=SUPERFICIE)
        linha.pack(fill='x')
        self.status = rotulo(linha, 'Escolha as pastas e clique em Classificar fotos.', 'forte')
        self.status.pack(side='left')
        self.status_pct = rotulo(linha, '', 'forte', PRIMARIA)
        self.status_pct.pack(side='right')
        self.barra = Barra(c, 10)
        self.barra.pack(fill='x', pady=10)
        self.status_arq = rotulo(c, ' ', 'pequeno', MUDO, anchor='w')
        self.status_arq.pack(fill='x')

        # resultado
        m, self.painel_resultado = cartao(dir_, 'Resultado')
        m.pack(fill='both', expand=True)
        self._resultado_vazio()

    def _mostrar_limiar(self):
        try:
            self.rotulo_limiar.config(text=num(float(self.limiar.get()), 2))
        except (tk.TclError, ValueError):
            pass

    def _limpar_resultado(self):
        for w in self.painel_resultado.winfo_children()[1:]:   # mantém o título
            w.destroy()

    def _resultado_vazio(self):
        self._limpar_resultado()
        miolo = tk.Frame(self.painel_resultado, bg=SUPERFICIE)
        miolo.pack(expand=True)
        self._icone_vazio = ImageTk.PhotoImage(pegada(56, (214, 221, 213)))
        tk.Label(miolo, image=self._icone_vazio, bg=SUPERFICIE).pack(pady=(0, 10))
        rotulo(miolo, 'Os resultados aparecem aqui', 'forte', MUDO).pack()
        rotulo(miolo, 'Quantas fotos foram para cada pasta, e quantas\nprecisam de revisão humana.', 'pequeno',
               MUDO_CLARO, justify='center').pack(pady=(4, 0))

    def _escolher(self, var):
        pasta = filedialog.askdirectory(initialdir=var.get() or None)
        if pasta:
            var.set(pasta)
            # ao escolher as fotos, sugere um resultado ao lado (nunca uma pasta que contenha a de entrada)
            if var is self.entrada:
                saida = self.saida.get().strip()
                if not saida or Path(saida).resolve() in Path(pasta).resolve().parents:
                    self.saida.set(f'{pasta} - resultado')

    def _carregar_limiar(self):
        try:
            args = SimpleNamespace(modelo=None, run=None, limiar=None)
            run_dir, peso = localizar_modelo(self.cfg, args)
            lim = ler_limiares(self.cfg, run_dir, args)
            self.limiar.set(round(lim.padrao, 2))
            extra = f'  ·  por classe: {dict(lim)}' if lim else ''
            nome = run_dir.name
            if (run_dir / 'origem.json').exists():   # cópia local (scripts/instalar_modelos.py), sem o Drive
                nome = json.loads((run_dir / 'origem.json').read_text(encoding='utf-8')).get('run', nome) + ', cópia local'
            self.info_modelo.config(text=f'Modelo {nome} ({peso.name})  ·  limiar do treino '
                                         f'{num(lim.padrao, 2)}{extra}  ·  detector {self.cfg["deteccao"]["modelo"]}'
                                         + (f' + {cascata["modelo"]} nas fotos duvidosas'
                                            if (cascata := self.cfg['deteccao'].get('cascata') or {}).get('modelo') else ''))
        except Exception as ex:
            self.info_modelo.config(text=f'Modelo não encontrado: {ex}', fg=PERIGO)

    def _iniciar(self):
        entrada, saida = self.entrada.get().strip(), self.saida.get().strip()
        if not (entrada and saida):
            return messagebox.showwarning('Faltam pastas', 'Escolha a pasta das fotos e a de resultado.')
        if not Path(entrada).is_dir():
            return messagebox.showerror('Pasta não existe', entrada)
        if Path(entrada).resolve() == Path(saida).resolve():
            return messagebox.showerror('Pastas iguais', 'A pasta de resultado tem de ser outra.')
        if Path(saida).resolve() in Path(entrada).resolve().parents:
            sugestao = f'{entrada.rstrip("/").rstrip(chr(92))} - resultado'
            if messagebox.askyesno(
                    'Pasta de resultado contém a de entrada',
                    f'A pasta das fotos fica dentro da pasta de resultado:\n\n{entrada}\nestá dentro de\n{saida}\n\n'
                    'Assim nenhuma foto seria lida (a ferramenta ignora o que já está no resultado).\n\n'
                    f'Usar esta pasta de resultado?\n{sugestao}'):
                self.saida.set(sugestao)
                return self._iniciar()
            return
        try:
            limiar = float(self.limiar.get())
        except (tk.TclError, ValueError):
            return messagebox.showerror('Limiar inválido', 'Use um número entre 0 e 1, por exemplo 0.85.')
        if not self.simular.get() and not messagebox.askokcancel(
                'Mover as fotos?', f'As fotos de\n{entrada}\nserão MOVIDAS para\n{saida}.\n\n'
                                   'Dá para desfazer depois com "Desfazer o último lote". Continuar?'):
            return
        self._salvar_prefs()
        self.parar.clear()
        self.bt_rodar.config(state='disabled')
        self.bt_desfazer.config(state='disabled')
        self.bt_parar.config(state='normal')
        self._resultado_vazio()
        self.barra.set(0)
        self.status_pct.config(text='')
        threading.Thread(target=self._rodar, args=(entrada, saida, self.simular.get(), limiar), daemon=True).start()

    def _rodar(self, entrada, saida, simular, limiar):
        """Roda numa thread; fala com a janela só pela fila."""
        try:
            if self._triagem is None or self._triagem.limiares.padrao != limiar:
                self.fila.put(('status', 'Carregando os modelos…'))
                args = SimpleNamespace(modelo=None, run=None, limiar=limiar)
                run_dir, peso = localizar_modelo(self.cfg, args)
                det = self.cfg['deteccao']
                self._triagem = Triagem(detector_do_config(det),
                                        Classificador(peso, self.cfg['classificador']['imgsz']),
                                        ler_limiares(self.cfg, run_dir, args),
                                        set(self.cfg['pipeline']['sempre_revisar'] or []), det['margem'])
            t0 = time.time()

            def progresso(i, n, arquivo):
                if arquivo is not None and self.parar.is_set():
                    raise Parado
                self.fila.put(('progresso', i, n, arquivo, time.time() - t0))

            linhas = self._triagem.processar_pasta(entrada, saida, simular=simular, progresso=progresso)
            self.fila.put(('fim', linhas, time.time() - t0, simular))
        except Parado:
            self.fila.put(('parado',))
        except Exception:
            self.fila.put(('erro', traceback.format_exc()))

    def _ler_fila(self):
        try:
            while True:
                msg = self.fila.get_nowait()
                tipo = msg[0]
                if tipo == 'status':
                    self.status.config(text=msg[1])
                elif tipo == 'progresso':
                    _, i, n, arquivo, gasto = msg
                    self.barra.set(i / max(n, 1))
                    resta = gasto / i * (n - i) / 60 if i else 0
                    self.status.config(text=f'{i} de {n} fotos' + (f'  ·  faltam ~{num(resta)} min' if i else ''))
                    self.status_pct.config(text=f'{100 * i // max(n, 1)}%')
                    self.status_arq.config(text=Path(arquivo).name if arquivo else 'concluindo…')
                elif tipo == 'fim':
                    self._terminou(*msg[1:])
                elif tipo == 'parado':
                    self._liberar('Parado.', 'As fotos que faltam continuam na pasta de entrada. '
                                             'Clique em Classificar fotos para continuar.')
                elif tipo == 'desfeito':
                    self._liberar(*msg[1:])
                    self._resultado_vazio()
                elif tipo == 'erro':
                    self._liberar('Ocorreu um erro.', '')
                    messagebox.showerror('Erro', msg[1][-2000:])
        except queue.Empty:
            pass
        self.after(100, self._ler_fila)

    def _liberar(self, texto, detalhe=' '):
        self.status.config(text=texto)
        self.status_arq.config(text=detalhe or ' ')
        self.bt_rodar.config(state='normal')
        self.bt_desfazer.config(state='normal')
        self.bt_parar.config(state='disabled')

    def _terminou(self, linhas, gasto, simular):
        fotos = {r['arquivo']: r for r in linhas}
        erros = [r for r in fotos.values() if r.get('erro')]
        destinos = Counter(d for r in fotos.values() if not r.get('erro') for d in r['destinos'].split(';'))
        n = len(fotos)
        self._liberar('Pronto!' if n else 'Nenhuma foto encontrada na pasta de entrada.',
                      f'{n} fotos em {num(gasto / 60)} min' + (f' ({num(gasto / n, 2)} s por foto)' if n else ''))
        self.status_pct.config(text='100%' if n else '')
        self._limpar_resultado()
        p = self.painel_resultado
        topo = tk.Frame(p, bg=SUPERFICIE)
        topo.pack(fill='x', pady=(4, 14))
        rotulo(topo, str(n), 'grande').pack(side='left')
        rotulo(topo, '  fotos analisadas', 'base', MUDO).pack(side='left', pady=(10, 0))
        if simular:
            rotulo(topo, ' SIMULAÇÃO ', 'secao', '#8A5A00', '#FCEFD3', padx=6, pady=3).pack(side='right')

        tabela = tk.Frame(p, bg=SUPERFICIE)
        tabela.pack(fill='x')
        tabela.columnconfigure(2, weight=1)
        maior = max(destinos.values(), default=1)
        for k, classe in enumerate(c for c in self.classes + [REVISAO] if destinos.get(c)):
            q = destinos[classe]
            ponto = tk.Canvas(tabela, width=10, height=10, bg=SUPERFICIE, highlightthickness=0)
            ponto.create_oval(1, 1, 9, 9, fill=cor(classe), outline=cor(classe))
            ponto.grid(row=k, column=0, padx=(0, 8), pady=6)
            rotulo(tabela, nome(classe), 'forte' if classe == REVISAO else 'base').grid(row=k, column=1, sticky='w')
            barrinha(tabela, q / maior, cor(classe), largura=180).grid(row=k, column=2, sticky='e', padx=12)
            rotulo(tabela, str(q), 'forte').grid(row=k, column=3, sticky='e')
            rotulo(tabela, f'{round(100 * q / n)}%' if n else '', 'pequeno', MUDO, width=5, anchor='e').grid(
                row=k, column=4, sticky='e')
        if erros:
            rotulo(p, f'{len(erros)} fotos com erro ficaram na pasta de entrada:', 'forte', PERIGO).pack(
                anchor='w', pady=(14, 2))
            for r in erros[:5]:
                rotulo(p, f'{r["arquivo"]}: {r["erro"][:70]}', 'pequeno', MUDO).pack(anchor='w')
        rotulo(p, 'Uma foto com duas espécies conta nas duas. Detalhes em '
                  + ('resultados_simulacao.csv' if simular else 'resultados.csv') + '.',
               'pequeno', MUDO_CLARO, wraplength=420, justify='left').pack(anchor='w', pady=(14, 0))
        if destinos.get(REVISAO) and not simular:
            ttk.Button(p, text=f'Revisar as {destinos[REVISAO]} fotos duvidosas   →', style='Primario.TButton',
                       command=lambda: self._ir_para_revisao(revisao.DUVIDOSA)).pack(anchor='w', pady=(16, 0))
            self.abas.rotular(1, f'Revisar  ·  {destinos[REVISAO]}')

    def _ir_para_revisao(self, modo):
        self.modo.set(modo)
        self.abas.select(1)

    def _abrir_saida(self):
        if Path(self.saida.get()).is_dir():
            os.startfile(self.saida.get())

    def _desfazer(self):
        saida = Path(self.saida.get())
        ops = []
        if (saida / LOG).exists():
            with open(saida / LOG, newline='', encoding='utf-8') as f:
                ops = list(csv.DictReader(f))
        if not ops:
            return messagebox.showinfo('Nada a desfazer', f'Não há {LOG} em\n{saida}.')
        lote = max(o['lote'] for o in ops)
        n = sum(1 for o in ops if o['lote'] == lote and o['operacao'] == 'movido'
                and saida.resolve() not in Path(o['origem']).parents)   # só as que vieram da entrada
        if not messagebox.askyesno('Desfazer?', f'Desfazer o lote {lote}?\n\nCerca de {n} fotos voltam para a '
                                                'pasta de onde vieram, e as cópias marcadas e as revisões '
                                                'desse lote são apagadas.'):
            return
        self.bt_rodar.config(state='disabled')
        self.bt_desfazer.config(state='disabled')
        self.status.config(text='Desfazendo…')

        def tarefa():
            try:
                feitas, falhas = desfazer(saida, lote)
                revisao.descartar_lote(saida, lote)
                txt = f'{feitas} operações desfeitas.'
                if falhas:
                    txt += f' {len(falhas)} falharam e continuam no {LOG}.'
                self.fila.put(('desfeito', f'Lote {lote} desfeito.', txt))
            except Exception:
                self.fila.put(('erro', traceback.format_exc()))
        threading.Thread(target=tarefa, daemon=True).start()

    # ------------------------------------------------------------ etapa 2: Revisar

    def _montar_revisao(self, f):
        self.abas.add(f, 'Revisar')
        f.columnconfigure(0, weight=1)
        f.rowconfigure(0, weight=1)

        # foto
        area = tk.Frame(f, bg=FUNDO)
        area.grid(row=0, column=0, sticky='nsew', padx=(20, 0), pady=(16, 0))
        self.tela = tk.Canvas(area, background=TELA, highlightthickness=0)
        self.tela.pack(fill='both', expand=True)
        self.tela.bind('<Configure>', lambda e: self._desenhar())
        rodape = tk.Frame(f, bg=FUNDO)
        rodape.grid(row=1, column=0, sticky='ew', padx=20, pady=(6, 10))
        self.rv_stats = rotulo(rodape, '', 'forte', MUDO, FUNDO, anchor='w')
        self.rv_stats.pack(side='left')
        self.rv_atalhos = rotulo(rodape, '', 'pequeno', MUDO_CLARO, FUNDO, anchor='e')
        self.rv_atalhos.pack(side='right')

        # painel lateral
        lado_fora = tk.Frame(f, bg=SUPERFICIE, width=360, highlightthickness=1, highlightbackground=BORDA)
        lado_fora.grid(row=0, column=1, rowspan=2, sticky='ns', padx=20, pady=(16, 10))
        lado_fora.grid_propagate(False)
        lado_fora.pack_propagate(False)
        lado = tk.Frame(lado_fora, bg=SUPERFICIE)
        lado.pack(fill='both', expand=True, padx=18, pady=14)
        lado.columnconfigure(0, weight=1)

        self.modo = tk.StringVar(value=revisao.DUVIDOSA)
        topo = tk.Frame(lado, bg=SUPERFICIE)
        topo.grid(row=0, column=0, sticky='ew')
        self.seg = Segmentado(topo, self.modo, [(revisao.DUVIDOSA, 'Duvidosas'),
                                                (revisao.AMOSTRA_VAZIA, 'Amostra das vazias')],
                              lambda: self._recarregar(sortear=True))
        self.seg.pack(side='left', fill='x', expand=True)
        ttk.Button(topo, text='⟳', width=3, command=self._recarregar, takefocus=False).pack(side='left', padx=(6, 0))

        self.quadro_vazias = tk.Frame(lado, bg=SUPERFICIE)
        self.quadro_vazias.grid(row=1, column=0, sticky='ew', pady=(8, 0))
        linha = tk.Frame(self.quadro_vazias, bg=SUPERFICIE)
        linha.pack(fill='x')
        rotulo(linha, 'Amostra de', 'base').pack(side='left')
        self.tam_amostra = tk.IntVar(value=30)
        ttk.Spinbox(linha, from_=5, to=2000, increment=5, width=5, textvariable=self.tam_amostra).pack(
            side='left', padx=6)
        rotulo(linha, 'fotos', 'base').pack(side='left')
        ttk.Button(linha, text='Sortear', style='Pequeno.TButton', command=lambda: self._recarregar(sortear=True),
                   takefocus=False).pack(side='right')
        self.rv_vazias = rotulo(self.quadro_vazias, '', 'pequeno', MUDO, anchor='w')
        self.rv_vazias.pack(fill='x', pady=(4, 0))

        cont = tk.Frame(lado, bg=SUPERFICIE)
        cont.grid(row=2, column=0, sticky='ew', pady=(12, 0))
        self.rv_contador = rotulo(cont, '', 'titulo')
        self.rv_contador.pack(anchor='w')
        self.rv_progresso = Barra(cont, 5)
        self.rv_progresso.pack(fill='x', pady=(6, 4))
        self.rv_arquivo = rotulo(cont, '', 'pequeno', MUDO, wraplength=320, justify='left', anchor='w')
        self.rv_arquivo.pack(fill='x')

        secao(lado, 'O modelo viu').grid(row=3, column=0, sticky='w', pady=(12, 4))
        self.rv_sugestao = tk.Frame(lado, bg=SUPERFICIE)
        self.rv_sugestao.grid(row=4, column=0, sticky='ew')

        secao(lado, 'O que há na foto?').grid(row=5, column=0, sticky='w', pady=(12, 6))
        grade = tk.Frame(lado, bg=SUPERFICIE)
        grade.grid(row=6, column=0, sticky='ew')
        grade.columnconfigure((0, 1), weight=1, uniform='g')
        self.marcas, self.chips = {}, {}
        metade = (len(self.classes) + 1) // 2
        for k, classe in enumerate(self.classes, 1):
            v = tk.BooleanVar()
            chip = Chip(grade, nome(classe) if classe != OUTROS else 'pessoa/veículo', v, cor(classe), tecla=k,
                        comando=lambda c=classe: self._ao_marcar(c), pady=6)
            chip.grid(row=(k - 1) % metade, column=(k - 1) // metade, sticky='ew', padx=(0, 6) if k <= metade else 0,
                      pady=3)
            self.marcas[classe], self.chips[classe] = v, chip

        # problemas na caixa do detector: só registrados em revisoes.csv (análise de erros para o artigo)
        self.quadro_caixa = tk.Frame(lado, bg=SUPERFICIE)
        self.quadro_caixa.grid(row=7, column=0, sticky='ew', pady=(12, 0))
        secao(self.quadro_caixa, 'Problema na caixa?  (opcional)').pack(anchor='w', pady=(0, 6))
        curtos = {'duplicada': 'Duplicada', 'cortada': 'Cortando', 'sem_caixa': 'Sem caixa'}
        linha = tk.Frame(self.quadro_caixa, bg=SUPERFICIE)
        linha.pack(fill='x')
        self.problemas, self._botoes_caixa = {}, []
        for tecla, codigo in zip('DCF', revisao.PROBLEMAS_CAIXA):
            v = tk.BooleanVar()
            b = Chip(linha, curtos.get(codigo, codigo), v, '#B45309', tecla=tecla, fonte='pequeno', padx=8, pady=5)
            b.pack(side='left', padx=(0, 6))
            self.problemas[codigo] = (tecla.lower(), v)
            self._botoes_caixa.append(b)

        botoes = tk.Frame(lado, bg=SUPERFICIE)
        botoes.grid(row=8, column=0, sticky='ew', pady=(14, 0))
        self.bt_confirmar = ttk.Button(botoes, text='✔   Confirmar   (Enter)', style='Primario.TButton',
                                       command=self._confirmar, takefocus=False)
        self.bt_confirmar.pack(fill='x')
        nav = tk.Frame(botoes, bg=SUPERFICIE)
        nav.pack(fill='x', pady=(6, 0))
        ttk.Button(nav, text='←  Anterior', command=lambda: self._ir(-1), takefocus=False).pack(
            side='left', expand=True, fill='x')
        ttk.Button(nav, text='Pular  →', command=lambda: self._ir(+1), takefocus=False).pack(
            side='left', expand=True, fill='x', padx=(8, 0))
        extra = tk.Frame(botoes, bg=SUPERFICIE)
        extra.pack(fill='x', pady=(8, 0))
        self.ver_original = tk.BooleanVar()
        Chip(extra, 'Sem caixas', self.ver_original, MUDO, tecla='O', fonte='pequeno', padx=8, pady=5,
             comando=self._carregar_imagem).pack(side='left')
        ttk.Button(extra, text='↶  Desfazer  (Ctrl+Z)', style='Fantasma.TButton', command=self._voltar,
                   takefocus=False).pack(side='right')

        self._img, self._foto_tk, self._mostrada_em, self._aviso = None, None, time.time(), None

    def _ao_trocar_aba(self):
        if self.abas.index('current') == 1:
            self._recarregar()

    def _vazias_mode(self):
        return self.modo.get() == revisao.AMOSTRA_VAZIA

    def _recarregar(self, sortear=False):
        """Duvidosas: relê revisao_humana/. Vazias: a amostra só é sorteada de novo se pedido
        (ou se a pasta mudou), para não trocar as fotos a cada troca de etapa."""
        if not hasattr(self, 'quadro_vazias'):
            return
        saida = self.saida.get().strip()
        try:
            if not (saida and Path(saida).is_dir()):
                self.pendentes = []
            elif not self._vazias_mode():
                self._amostra_de = None
                self.pendentes = revisao.carregar_pendentes(saida)
            elif sortear or self._amostra_de != saida:
                n = max(1, int(self.tam_amostra.get()))
                self.pendentes, self._amostra_de, self.pos = revisao.amostra_vazias(saida, n), saida, 0
        except Exception:
            messagebox.showerror('Erro ao ler a pasta de resultado', traceback.format_exc()[-2000:])
            self.pendentes = []
        if self._vazias_mode():
            self.quadro_vazias.grid()
            self.quadro_caixa.grid_remove()
        else:
            self.quadro_vazias.grid_remove()
            self.quadro_caixa.grid()
            self.abas.rotular(1, f'Revisar  ·  {len(self.pendentes)}' if self.pendentes else 'Revisar')
        self.pos = min(self.pos, max(len(self.pendentes) - 1, 0))
        self._mostrar()

    def _mostrar(self):
        self._atualizar_stats()
        for w in self.rv_sugestao.winfo_children():
            w.destroy()
        if not self.pendentes:
            self._img = None
            self.rv_contador.config(text='Amostra concluída' if self._vazias_mode() else 'Tudo revisado')
            self.rv_progresso.set(0)
            self.rv_arquivo.config(text=self.saida.get() or 'Escolha a pasta de resultado na etapa 1.')
            rotulo(self.rv_sugestao, '—', 'base', MUDO_CLARO).pack(anchor='w')
            for v in self.marcas.values():
                v.set(False)
            for chip in self.chips.values():
                chip.ativar(False)
            self.bt_confirmar.config(state='disabled')
            self._desenhar()
            return
        p = self.pendentes[self.pos]
        total = len(self.pendentes) + (len([x for x in self.feitos if x[0].pendente.tipo == self.modo.get()]))
        self.rv_contador.config(text=f'{"Vazia" if self._vazias_mode() else "Foto"} {self.pos + 1} '
                                     f'de {len(self.pendentes)}')
        self.rv_progresso.set((total - len(self.pendentes)) / max(total, 1))
        self.rv_arquivo.config(text=p.arquivo)
        if p.tipo == revisao.AMOSTRA_VAZIA:
            rotulo(self.rv_sugestao, 'Nada. O detector mandou esta foto para vazia.', 'base', MUDO,
                   wraplength=310, justify='left').pack(anchor='w')
            rotulo(self.rv_sugestao, 'Há algum animal ou pessoa? Se não, confirme "vazia".', 'pequeno', MUDO,
                   wraplength=310, justify='left').pack(anchor='w', pady=(2, 0))
        else:
            for d in p.deteccoes or []:
                cat = d.get('categoria_detector')
                if not cat:
                    continue
                classe = d['classe'] if cat == 'animal' else OUTROS
                conf = float((d['conf_classe'] if cat == 'animal' else d['conf_detector']) or 0)
                linha = tk.Frame(self.rv_sugestao, bg=SUPERFICIE)
                linha.pack(fill='x', pady=2)
                ponto = tk.Canvas(linha, width=10, height=10, bg=SUPERFICIE, highlightthickness=0)
                ponto.create_oval(1, 1, 9, 9, fill=cor(classe), outline=cor(classe))
                ponto.pack(side='left', padx=(0, 8))
                texto = nome(classe) if cat == 'animal' else ('pessoa' if cat == 'person' else 'veículo')
                rotulo(linha, texto, 'base', width=15, anchor='w').pack(side='left')
                barrinha(linha, conf, cor(classe), largura=110, altura=6).pack(side='left', padx=6)
                rotulo(linha, num(conf, 2), 'forte').pack(side='right')
            if not p.deteccoes:
                rotulo(self.rv_sugestao, '(sem dados no resultados.csv)', 'pequeno', MUDO).pack(anchor='w')
        sugestao = set(p.sugestao())
        for classe, v in self.marcas.items():
            v.set(classe in sugestao)
        for chip in self.chips.values():
            chip.ativar(True)
        self.bt_confirmar.config(state='normal')
        for _, v in self.problemas.values():
            v.set(False)
        self._carregar_imagem()
        self._mostrada_em = time.time()

    def _carregar_imagem(self):
        if not self.pendentes:
            return
        p = self.pendentes[self.pos]
        try:
            with Image.open(p.original if self.ver_original.get() else p.marcada) as im:
                self._img = ImageOps.exif_transpose(im).convert('RGB')
        except Exception as ex:
            self._img = None
            self.rv_arquivo.config(text=f'{p.arquivo}\nNão consegui abrir a imagem: {ex}')
        self._desenhar()

    def _desenhar(self):
        self.tela.delete('all')
        w, h = self.tela.winfo_width(), self.tela.winfo_height()
        if w < 10 or h < 10:
            return
        if self._img is None:   # estado vazio
            vazias = self._vazias_mode()
            self.tela.create_text(w // 2, h // 2 - 30, text='✓', fill=PRIMARIA, font=('Segoe UI', 44))
            self.tela.create_text(w // 2, h // 2 + 22, fill='#E8ECE8', font=FONTES['titulo'],
                                  text='Amostra concluída' if vazias else 'Nenhuma foto para revisar')
            self.tela.create_text(w // 2, h // 2 + 50, fill='#8E9992', font=FONTES['base'],
                                  text='Clique em Sortear para conferir mais vazias.' if vazias else
                                  'Classifique uma pasta na etapa 1, ou confira uma amostra das vazias.')
        else:
            im = self._img.copy()
            im.thumbnail((w - 16, h - 16), Image.LANCZOS)
            self._foto_tk = ImageTk.PhotoImage(im)
            self.tela.create_image(w // 2, h // 2, image=self._foto_tk)
        if self._aviso:   # confirmação rápida no alto da foto
            texto, cor_aviso = self._aviso
            t = self.tela.create_text(w // 2, 34, text=texto, fill='white', font=FONTES['medio'])
            x1, y1, x2, y2 = self.tela.bbox(t)
            self.tela.create_rectangle(x1 - 18, y1 - 9, x2 + 18, y2 + 9, fill=cor_aviso, outline=cor_aviso)
            self.tela.tag_raise(t)

    def _avisar(self, texto, cor_aviso=PRIMARIA):
        self._aviso = (texto, cor_aviso)
        self._desenhar()
        marca = object()
        self._aviso_id = marca

        def apagar():
            if getattr(self, '_aviso_id', None) is marca:
                self._aviso = None
                self._desenhar()
        self.after(1300, apagar)

    def _ao_marcar(self, classe):
        """'vazia' não combina com as outras classes."""
        if classe == VAZIA and self.marcas[VAZIA].get():
            for c, v in self.marcas.items():
                if c != VAZIA:
                    v.set(False)
        elif classe != VAZIA and self.marcas[classe].get():
            self.marcas[VAZIA].set(False)

    def _confirmar(self):
        if not self.pendentes:
            return
        decisao = [c for c, v in self.marcas.items() if v.get()]
        if not decisao:
            return messagebox.showwarning('Nada marcado', 'Marque pelo menos uma opção (ou "vazia").')
        p = self.pendentes[self.pos]
        try:
            problemas = [c for c, (_, v) in self.problemas.items() if v.get()] if p.tipo == revisao.DUVIDOSA else []
            self.feitos.append((revisao.aplicar(self.saida.get(), p, decisao, time.time() - self._mostrada_em,
                                                problemas),
                                time.time() - self._mostrada_em, set(decisao) == set(p.sugestao())))
        except Exception:
            messagebox.showerror('Erro ao mover a foto', traceback.format_exc()[-2000:])
            return self._recarregar()
        del self.pendentes[self.pos]
        self.pos = min(self.pos, max(len(self.pendentes) - 1, 0))
        if not self._vazias_mode():
            self.abas.rotular(1, f'Revisar  ·  {len(self.pendentes)}' if self.pendentes else 'Revisar')
        self._aviso = None
        self._mostrar()
        self._avisar('✓  ' + ' + '.join(nome(c) for c in decisao),
                     cor(decisao[0]) if len(decisao) == 1 else PRIMARIA)

    def _voltar(self):
        if not self.feitos:
            return messagebox.showinfo('Nada a desfazer', 'Nenhuma revisão feita nesta sessão.')
        feito, _, _ = self.feitos.pop()
        try:
            revisao.reverter(self.saida.get(), feito)
        except Exception:
            messagebox.showerror('Erro ao desfazer', traceback.format_exc()[-2000:])
        if feito.pendente.tipo == revisao.AMOSTRA_VAZIA:
            if self._vazias_mode():
                self.pendentes.insert(self.pos, feito.pendente)
            self._mostrar()
        else:
            self._recarregar()
            for i, p in enumerate(self.pendentes):
                if p.original == feito.pendente.original:
                    self.pos = i
            self._mostrar()
        self._avisar('↶  Revisão desfeita', MUDO)

    def _ir(self, passo):
        if self.pendentes:
            self.pos = (self.pos + passo) % len(self.pendentes)
            self._mostrar()

    def _atualizar_stats(self):
        saida = self.saida.get().strip()
        if self._vazias_mode() and saida and Path(saida).is_dir():
            lista, conferidas = revisao.vazias(saida)
            com_animal = sum(1 for r in revisao._ler_csv(Path(saida) / revisao.REVISOES)
                             if r.get('tipo') == revisao.AMOSTRA_VAZIA and r['decisao'] != VAZIA)
            self.rv_vazias.config(text=f'{len(lista) + com_animal} vazias  ·  {len(conferidas)} conferidas  ·  '
                                       f'{com_animal} com animal')
        else:
            self.rv_vazias.config(text='')
        self.rv_atalhos.config(text='1–6 classe  ·  ' + ('' if self._vazias_mode() else 'D C F caixa  ·  ') +
                                    'Enter confirma  ·  ← → navegar  ·  O sem caixas  ·  Ctrl+Z desfaz')
        feitos = [x for x in self.feitos if x[0].pendente.tipo == self.modo.get()]
        if not feitos:
            self.rv_stats.config(text='')
            return
        n = len(feitos)
        iguais = sum(1 for _, _, ok in feitos if ok)
        media = sum(s for _, s, _ in feitos) / n
        if self._vazias_mode():
            txt = f'Sessão: {n} conferidas  ·  {n - iguais} com animal'
        else:
            txt = f'Sessão: {n} revisadas  ·  modelo acertou {100 * iguais / n:.0f}%'
        self.rv_stats.config(text=f'{txt}  ·  {num(media)} s por foto')

    def _tecla(self, e):
        if self.abas.index('current') != 1 or isinstance(self.focus_get(), (tk.Entry, ttk.Entry, ttk.Spinbox)):
            return
        if e.char.isdigit() and 1 <= int(e.char) <= len(self.classes):
            if not self.pendentes:
                return
            classe = self.classes[int(e.char) - 1]
            self.marcas[classe].set(not self.marcas[classe].get())
            self._ao_marcar(classe)
        elif e.keysym in ('Return', 'KP_Enter'):
            self._confirmar()
        elif e.keysym == 'Right':
            self._ir(+1)
        elif e.keysym == 'Left':
            self._ir(-1)
        elif e.keysym.lower() in {t for t, _ in self.problemas.values()} and not e.state & 0x4 \
                and not self._vazias_mode():
            _, v = next(x for x in self.problemas.values() if x[0] == e.keysym.lower())
            v.set(not v.get())
        elif e.keysym.lower() == 'o':
            self.ver_original.set(not self.ver_original.get())
            self._carregar_imagem()
        elif e.keysym.lower() == 'z' and e.state & 0x4:
            self._voltar()

    # ------------------------------------------------------------ geral

    def _salvar_prefs(self):
        PREFS.write_text(json.dumps({'entrada': self.entrada.get(), 'saida': self.saida.get()}), encoding='utf-8')

    def _erro_tk(self, *args):
        messagebox.showerror('Erro', ''.join(traceback.format_exception(*args))[-2000:])

    def _fechar(self):
        if str(self.bt_parar['state']) == 'normal' and not messagebox.askyesno(
                'Ainda classificando', 'Fechar agora? As fotos que faltam ficam na pasta de entrada '
                                       'e podem ser processadas depois.'):
            return
        self._salvar_prefs()
        self.destroy()


def _nitidez_windows():
    """Sem isto, o Windows amplia a janela e as letras ficam borradas em telas com escala > 100%."""
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass


if __name__ == '__main__':
    os.chdir(Path(__file__).resolve().parent)
    _nitidez_windows()
    App().mainloop()
