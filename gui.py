"""Interface gráfica da ferramenta de triagem, para quem não usa o terminal.

    .venv-md\\Scripts\\pythonw gui.py          (ou dois cliques em Triagem.bat)

Aba "Classificar": escolhe a pasta de fotos e a de saída e roda o mesmo processo do classificar.py,
com barra de progresso, botão de parar (retomável) e botão de desfazer o último lote.
Aba "Revisão": mostra as fotos de revisao_humana/ e a pessoa confirma a classe (teclas 1-6, Enter)
e pode apontar problemas na caixa do detector (D, C, F).
Também sorteia uma amostra de vazia/ para conferir se o detector perdeu algum animal.
As decisões vão para revisoes.csv (ver fauna/revisao.py; números para o artigo: scripts/analisar_revisoes.py).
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

from PIL import Image, ImageOps, ImageTk

from classificar import ler_limiares, localizar_modelo
from fauna import revisao
from fauna.config import carregar
from fauna.pipeline import LOG, OUTROS, REVISAO, VAZIA, Classificador, Detector, Triagem, desfazer

PREFS = Path.home() / '.fauna_triagem.json'
NOMES = {'corco': 'corço', 'outras_especies': 'outras espécies', 'revisao_humana': 'revisão humana'}


def nome(classe):
    return NOMES.get(classe, classe)


class Parado(Exception):
    pass


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title('Triagem de fotoarmadilhas')
        self.minsize(900, 560)
        self.state('zoomed')   # maximizada: a foto da revisão fica maior
        self.report_callback_exception = self._erro_tk
        self.cfg = carregar()
        self.classes = list(self.cfg['classes']['especies']) + [OUTROS, VAZIA]
        prefs = json.loads(PREFS.read_text(encoding='utf-8')) if PREFS.exists() else {}
        self.entrada = tk.StringVar(value=prefs.get('entrada', ''))
        self.saida = tk.StringVar(value=prefs.get('saida', ''))
        self.simular = tk.BooleanVar(value=False)
        self.limiar = tk.DoubleVar(value=0.5)
        self.fila, self.parar, self._triagem = queue.Queue(), threading.Event(), None

        abas = ttk.Notebook(self)
        abas.pack(fill='both', expand=True)
        self.abas = abas
        self._montar_classificar(ttk.Frame(abas, padding=12))
        self._montar_revisao(ttk.Frame(abas, padding=8))
        abas.bind('<<NotebookTabChanged>>', lambda e: self._ao_trocar_aba())
        self.bind('<Key>', self._tecla)
        self.protocol('WM_DELETE_WINDOW', self._fechar)
        self.after(50, self._carregar_limiar)
        self.after(100, self._ler_fila)

    # ------------------------------------------------------------ aba Classificar

    def _montar_classificar(self, f):
        self.abas.add(f, text='  1. Classificar fotos  ')
        f.columnconfigure(1, weight=1)
        for lin, (rotulo, var, dica) in enumerate([
                ('Pasta com as fotos:', self.entrada, 'as fotos serão MOVIDAS daqui (subpastas incluídas)'),
                ('Pasta de resultado:', self.saida, 'onde ficam lobo/, javali/, corco/, revisao_humana/ ...')]):
            ttk.Label(f, text=rotulo).grid(row=2 * lin, column=0, sticky='w', pady=(8, 0))
            ttk.Entry(f, textvariable=var).grid(row=2 * lin, column=1, sticky='ew', padx=6, pady=(8, 0))
            ttk.Button(f, text='Procurar…', command=lambda v=var: self._escolher(v)).grid(
                row=2 * lin, column=2, pady=(8, 0))
            ttk.Label(f, text=dica, foreground='gray').grid(row=2 * lin + 1, column=1, sticky='w', padx=6)

        op = ttk.Frame(f)
        op.grid(row=4, column=0, columnspan=3, sticky='w', pady=12)
        ttk.Checkbutton(op, text='Só simular (não move nada, só gera resultados_simulacao.csv)',
                        variable=self.simular).pack(side='left')
        ttk.Label(op, text='     Confiança mínima para decidir sozinho:').pack(side='left')
        ttk.Spinbox(op, from_=0.0, to=1.0, increment=0.01, width=6, textvariable=self.limiar,
                    format='%.2f').pack(side='left', padx=4)
        self.info_modelo = ttk.Label(f, text='', foreground='gray')
        self.info_modelo.grid(row=5, column=0, columnspan=3, sticky='w')

        bt = ttk.Frame(f)
        bt.grid(row=6, column=0, columnspan=3, sticky='w', pady=12)
        self.bt_rodar = ttk.Button(bt, text='▶  Classificar', command=self._iniciar)
        self.bt_rodar.pack(side='left')
        self.bt_parar = ttk.Button(bt, text='■  Parar', command=self.parar.set, state='disabled')
        self.bt_parar.pack(side='left', padx=6)
        ttk.Button(bt, text='Abrir pasta de resultado', command=self._abrir_saida).pack(side='left', padx=(24, 6))
        self.bt_desfazer = ttk.Button(bt, text='↶  Desfazer o último lote', command=self._desfazer)
        self.bt_desfazer.pack(side='left')

        self.barra = ttk.Progressbar(f, mode='determinate')
        self.barra.grid(row=7, column=0, columnspan=3, sticky='ew')
        self.status = ttk.Label(f, text='Escolha as pastas e clique em Classificar.')
        self.status.grid(row=8, column=0, columnspan=3, sticky='w', pady=4)

        self.resumo = tk.Text(f, height=14, relief='flat', background=self.cget('background'),
                              font=('Consolas', 11), state='disabled')
        self.resumo.grid(row=9, column=0, columnspan=3, sticky='nsew', pady=8)
        f.rowconfigure(9, weight=1)
        self.bt_ir_revisao = ttk.Button(f, text='Revisar as fotos duvidosas  →',
                                        command=lambda: self.abas.select(1))

    def _escolher(self, var):
        pasta = filedialog.askdirectory(initialdir=var.get() or None)
        if pasta:
            var.set(pasta)

    def _carregar_limiar(self):
        try:
            args = SimpleNamespace(modelo=None, run=None, limiar=None)
            run_dir, peso = localizar_modelo(self.cfg, args)
            lim = ler_limiares(self.cfg, run_dir, args)
            self.limiar.set(round(lim.padrao, 2))
            extra = f', por classe: {dict(lim)}' if lim else ''
            self.info_modelo.config(text=f'Modelo: {run_dir.name} / {peso.name}   ·   limiar do treino: '
                                         f'{lim.padrao:.2f}{extra}   ·   detector: {self.cfg["deteccao"]["modelo"]}')
        except Exception as ex:
            self.info_modelo.config(text=f'Modelo não encontrado: {ex}', foreground='red')

    def _escrever_resumo(self, texto):
        self.resumo.config(state='normal')
        self.resumo.delete('1.0', 'end')
        self.resumo.insert('end', texto)
        self.resumo.config(state='disabled')

    def _iniciar(self):
        entrada, saida = self.entrada.get().strip(), self.saida.get().strip()
        if not (entrada and saida):
            return messagebox.showwarning('Faltam pastas', 'Escolha a pasta das fotos e a de resultado.')
        if not Path(entrada).is_dir():
            return messagebox.showerror('Pasta não existe', entrada)
        if Path(entrada).resolve() == Path(saida).resolve():
            return messagebox.showerror('Pastas iguais', 'A pasta de resultado tem de ser outra.')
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
        self.bt_ir_revisao.grid_forget()
        self._escrever_resumo('')
        self.barra.config(value=0)
        threading.Thread(target=self._rodar, args=(entrada, saida, self.simular.get(), limiar), daemon=True).start()

    def _rodar(self, entrada, saida, simular, limiar):
        """Roda numa thread; fala com a janela só pela fila."""
        try:
            if self._triagem is None or self._triagem.limiares.padrao != limiar:
                self.fila.put(('status', 'Carregando os modelos…'))
                args = SimpleNamespace(modelo=None, run=None, limiar=limiar)
                run_dir, peso = localizar_modelo(self.cfg, args)
                det = self.cfg['deteccao']
                self._triagem = Triagem(Detector(det['modelo'], det['conf_pipeline']),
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
                    self.barra.config(maximum=max(n, 1), value=i)
                    resta = gasto / i * (n - i) / 60 if i else 0
                    self.status.config(text=f'{i} de {n} fotos   ·   ~{resta:.1f} min restantes   ·   '
                                            f'{Path(arquivo).name if arquivo else "concluindo"}')
                elif tipo == 'fim':
                    self._terminou(*msg[1:])
                elif tipo == 'parado':
                    self._liberar('Parado. As fotos que faltam continuam na pasta de entrada: '
                                  'clique em Classificar de novo para continuar.')
                elif tipo == 'desfeito':
                    self._liberar(msg[1])
                elif tipo == 'erro':
                    self._liberar('Ocorreu um erro.')
                    messagebox.showerror('Erro', msg[1][-2000:])
        except queue.Empty:
            pass
        self.after(100, self._ler_fila)

    def _liberar(self, texto):
        self.status.config(text=texto)
        self.bt_rodar.config(state='normal')
        self.bt_desfazer.config(state='normal')
        self.bt_parar.config(state='disabled')

    def _terminou(self, linhas, gasto, simular):
        fotos = {r['arquivo']: r for r in linhas}
        erros = [r for r in fotos.values() if r.get('erro')]
        destinos = Counter(d for r in fotos.values() if not r.get('erro') for d in r['destinos'].split(';'))
        n = len(fotos)
        txt = [f'{"SIMULAÇÃO: nada foi movido. " if simular else ""}{n} fotos em {gasto / 60:.1f} min', '']
        for classe in self.classes + [REVISAO]:
            if destinos.get(classe):
                txt.append(f'  {nome(classe):<18}{destinos[classe]:>6}')
        if erros:
            txt += ['', f'{len(erros)} fotos com erro ficaram na pasta de entrada:']
            txt += [f'  {r["arquivo"]}: {r["erro"][:90]}' for r in erros[:8]]
        txt += ['', 'Detalhes em ' + ('resultados_simulacao.csv' if simular else 'resultados.csv') +
                ' na pasta de resultado.', 'Uma foto com duas espécies conta nas duas.']
        self._escrever_resumo('\n'.join(txt))
        self._liberar('Pronto.')
        if destinos.get(REVISAO) and not simular:
            self.bt_ir_revisao.config(text=f'Revisar as {destinos[REVISAO]} fotos duvidosas  →')
            self.bt_ir_revisao.grid(row=10, column=0, columnspan=3, sticky='w')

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
                txt = f'Lote {lote} desfeito ({feitas} operações).'
                if falhas:
                    txt += f' {len(falhas)} falharam e continuam no {LOG}.'
                self.fila.put(('desfeito', txt))
            except Exception:
                self.fila.put(('erro', traceback.format_exc()))
        threading.Thread(target=tarefa, daemon=True).start()

    # ------------------------------------------------------------ aba Revisão

    def _montar_revisao(self, f):
        self.abas.add(f, text='  2. Revisão humana  ')
        f.columnconfigure(0, weight=1)
        f.rowconfigure(0, weight=1)
        self.tela = tk.Canvas(f, background='#202020', highlightthickness=0)
        self.tela.grid(row=0, column=0, sticky='nsew')
        self.tela.bind('<Configure>', lambda e: self._desenhar())

        lado = ttk.Frame(f, padding=(12, 0, 0, 0), width=290)
        lado.grid(row=0, column=1, sticky='ns')
        modo = ttk.LabelFrame(lado, text='O que revisar', padding=6)
        modo.pack(fill='x', pady=(0, 10))
        self.modo = tk.StringVar(value=revisao.DUVIDOSA)
        ttk.Radiobutton(modo, text='Fotos duvidosas (revisão humana)', variable=self.modo, value=revisao.DUVIDOSA,
                        command=lambda: self._recarregar(sortear=True)).pack(anchor='w')
        linha = ttk.Frame(modo)
        linha.pack(anchor='w')
        ttk.Radiobutton(linha, text='Amostra das vazias:', variable=self.modo, value=revisao.AMOSTRA_VAZIA,
                        command=lambda: self._recarregar(sortear=True)).pack(side='left')
        self.tam_amostra = tk.IntVar(value=30)
        ttk.Spinbox(linha, from_=5, to=2000, increment=5, width=5, textvariable=self.tam_amostra).pack(side='left')
        ttk.Button(linha, text='Sortear', width=8, command=lambda: self._recarregar(sortear=True)).pack(
            side='left', padx=4)
        self.rv_vazias = ttk.Label(modo, text='', foreground='gray', wraplength=270, justify='left')
        self.rv_vazias.pack(anchor='w')
        self.rv_contador = ttk.Label(lado, text='', font=('Segoe UI', 13, 'bold'))
        self.rv_contador.pack(anchor='w')
        self.rv_arquivo = ttk.Label(lado, text='', foreground='gray', wraplength=270)
        self.rv_arquivo.pack(anchor='w', pady=(2, 10))
        ttk.Label(lado, text='O modelo viu:').pack(anchor='w')
        self.rv_sugestao = ttk.Label(lado, text='', font=('Consolas', 11), justify='left')
        self.rv_sugestao.pack(anchor='w', pady=(0, 12))

        ttk.Label(lado, text='O que há na foto? (marque uma ou mais)').pack(anchor='w')
        grade = ttk.Frame(lado)   # duas colunas, para caber em telas baixas
        grade.pack(anchor='w', fill='x')
        self.marcas = {}
        metade = (len(self.classes) + 1) // 2
        for k, classe in enumerate(self.classes, 1):
            v = tk.BooleanVar()
            ttk.Checkbutton(grade, text=f'{k}   {nome(classe)}', variable=v,
                            command=lambda c=classe: self._ao_marcar(c)).grid(
                row=(k - 1) % metade, column=(k - 1) // metade, sticky='w', pady=2, padx=(0, 18))
            self.marcas[classe] = v

        # problemas na caixa do detector: só registrados em revisoes.csv (análise de erros para o artigo)
        self.quadro_caixa = ttk.LabelFrame(lado, text='Problema na caixa? (opcional)', padding=(6, 2))
        self.quadro_caixa.pack(fill='x', pady=(10, 0))
        self.problemas, self._botoes_caixa = {}, []
        for tecla, (codigo, texto) in zip('DCF', revisao.PROBLEMAS_CAIXA.items()):
            v = tk.BooleanVar()
            b = ttk.Checkbutton(self.quadro_caixa, text=f'{tecla}   {texto}', variable=v)
            b.pack(anchor='w')
            self.problemas[codigo] = (tecla.lower(), v)
            self._botoes_caixa.append(b)

        self.bt_confirmar = ttk.Button(lado, text='✔  Confirmar   (Enter)', command=self._confirmar)
        self.bt_confirmar.pack(fill='x', pady=(14, 4))
        nav = ttk.Frame(lado)
        nav.pack(fill='x')
        ttk.Button(nav, text='←  Anterior', command=lambda: self._ir(-1)).pack(side='left', expand=True, fill='x')
        ttk.Button(nav, text='Pular  →', command=lambda: self._ir(+1)).pack(side='left', expand=True, fill='x')
        self.ver_original = tk.BooleanVar()
        ttk.Checkbutton(lado, text='Ver sem as caixas   (O)', variable=self.ver_original,
                        command=self._carregar_imagem).pack(anchor='w', pady=(10, 0))
        ttk.Button(lado, text='↶  Desfazer a última revisão   (Ctrl+Z)', command=self._voltar).pack(
            fill='x', pady=(14, 0))
        ttk.Button(lado, text='Recarregar a lista', command=self._recarregar).pack(fill='x', pady=4)
        self.rv_stats = ttk.Label(f, text='', foreground='gray', justify='left')   # embaixo da foto
        self.rv_stats.grid(row=1, column=0, sticky='w', pady=(4, 0))

        self.pendentes, self.pos, self.feitos, self._amostra_de = [], 0, [], None
        self._img, self._foto_tk, self._mostrada_em = None, None, time.time()

    def _ao_trocar_aba(self):
        if self.abas.index('current') == 1:
            self._recarregar()

    def _vazias_mode(self):
        return self.modo.get() == revisao.AMOSTRA_VAZIA

    def _recarregar(self, sortear=False):
        """Duvidosas: relê revisao_humana/. Vazias: a amostra só é sorteada de novo se pedido
        (ou se a pasta mudou), para não trocar as fotos a cada troca de aba."""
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
        self.pos = min(self.pos, max(len(self.pendentes) - 1, 0))
        self._mostrar()

    def _mostrar(self):
        self._atualizar_stats()
        if not self.pendentes:
            self._img = None
            self.rv_contador.config(text='Amostra concluída' if self._vazias_mode() else 'Nada para revisar')
            self.rv_arquivo.config(text=f'Pasta de resultado: {self.saida.get() or "(escolha na aba 1)"}')
            self.rv_sugestao.config(text='')
            for v in self.marcas.values():
                v.set(False)
            self.bt_confirmar.config(state='disabled')
            self._desenhar()
            return
        p = self.pendentes[self.pos]
        self.rv_contador.config(text=f'{"Vazia" if self._vazias_mode() else "Foto"} {self.pos + 1} '
                                     f'de {len(self.pendentes)}')
        self.rv_arquivo.config(text=p.arquivo)
        linhas = []
        for d in p.deteccoes:
            if d.get('categoria_detector') == 'animal':
                linhas.append(f'{nome(d["classe"]):<16}{float(d["conf_classe"] or 0):.2f}')
            elif d.get('categoria_detector'):
                linhas.append(f'{"pessoa" if d["categoria_detector"] == "person" else "veículo":<16}'
                              f'{float(d["conf_detector"] or 0):.2f}')
        if p.tipo == revisao.AMOSTRA_VAZIA:
            linhas = ['nada (foi para vazia/)', '', 'Há algum animal ou pessoa?', 'Se não, confirme "vazia".']
        self.rv_sugestao.config(text='\n'.join(linhas) or '(sem dados no resultados.csv)')
        sugestao = set(p.sugestao())
        for classe, v in self.marcas.items():
            v.set(classe in sugestao)
        self.bt_confirmar.config(state='normal')
        for _, v in self.problemas.values():
            v.set(False)
        for b in self._botoes_caixa:   # nas vazias não há caixa para avaliar
            b.config(state='disabled' if p.tipo == revisao.AMOSTRA_VAZIA else 'normal')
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
        if self._img is None or w < 10 or h < 10:
            return
        im = self._img.copy()
        im.thumbnail((w, h), Image.LANCZOS)
        self._foto_tk = ImageTk.PhotoImage(im)
        self.tela.create_image(w // 2, h // 2, image=self._foto_tk)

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
        self._mostrar()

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
            return self._mostrar()
        self._recarregar()
        for i, p in enumerate(self.pendentes):
            if p.original == feito.pendente.original:
                self.pos = i
        self._mostrar()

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
            self.rv_vazias.config(text=f'{len(lista) + com_animal} vazias no total; {len(conferidas)} já '
                                       f'conferidas, {com_animal} delas com animal ou pessoa.')
        else:
            self.rv_vazias.config(text='')
        feitos = [x for x in self.feitos if x[0].pendente.tipo == self.modo.get()]
        if not feitos:
            self.rv_stats.config(text='Atalhos: 1-6 marcam a classe, D C F o problema na caixa, Enter confirma, '
                                      '← → navegam, O tira as caixas.')
            return
        n = len(feitos)
        iguais = sum(1 for _, _, ok in feitos if ok)
        media = sum(s for _, s, _ in feitos) / n
        if self._vazias_mode():
            txt = f'Nesta sessão: {n} vazias conferidas, {n - iguais} tinham animal ou pessoa'
        else:
            txt = f'Nesta sessão: {n} revisadas, o modelo acertou {iguais} ({100 * iguais / n:.0f}%)'
        self.rv_stats.config(text=f'{txt}, {media:.1f} s por foto em média'
                                  '   ·   Tudo fica em revisoes.csv; números para o artigo: scripts/analisar_revisoes.py.')

    def _tecla(self, e):
        if self.abas.index('current') != 1 or isinstance(self.focus_get(), (tk.Entry, ttk.Entry, ttk.Spinbox)):
            return
        if e.char.isdigit() and 1 <= int(e.char) <= len(self.classes):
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
        if self.bt_parar['state'] == 'normal' and not messagebox.askyesno(
                'Ainda classificando', 'Fechar agora? As fotos que faltam ficam na pasta de entrada '
                                       'e podem ser processadas depois.'):
            return
        self._salvar_prefs()
        self.destroy()


if __name__ == '__main__':
    os.chdir(Path(__file__).resolve().parent)
    App().mainloop()
