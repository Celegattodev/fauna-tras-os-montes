"""Baixa fotos de FOTOARMADILHA europeias do GBIF para imagens_brutas/<classe>/<fonte>/.

Fonte: ocorrências do GBIF com basisOfRecord = MACHINE_OBSERVATION e foto (projetos de
fotoarmadilha publicados no formato Camtrap DP, a maioria hospedada no Agouti). Inclui o
"Long-term monitoring of mammal communities in the Peneda-Gerês National Park" (Portugal,
CC BY 4.0), o conjunto mais parecido com Trás-os-Montes.

Critérios:
- Europa (ou --pais), licença CC0 / CC BY / CC BY-NC.
- Uma foto por ocorrência (o quadro do meio da sequência), no máximo --por-local fotos por
  câmera (locationID), alternando entre os conjuntos de dados para variar a origem.
- Lobo: o GBIF agrupa o cão (Canis lupus familiaris) e o dingo dentro de "Canis lupus";
  essas ocorrências são descartadas (eram ~96% dos registros em 15/12/2026).
- outras_especies: alterna entre as espécies da lista OUTRAS (parecidas com as espécies-alvo
  e comuns nas câmeras do Nordeste de Portugal).

Retomável: ocorrências já baixadas (em qualquer subpasta gbif* da classe) são puladas.
A licença, o conjunto de dados e a câmera de cada foto ficam em atribuicoes.csv.

Uso (biblioteca padrão; Pillow é opcional, para reduzir as fotos):
    python scripts/baixar_gbif.py lobo --max 150
    python scripts/baixar_gbif.py corco --max 300
    python scripts/baixar_gbif.py outras_especies --max 500
    python scripts/baixar_gbif.py javali --max 300 --pais PT     # só Peneda-Gerês

Depois: CONFIRA as fotos. O rótulo é da sequência, então há quadros sem o animal (o
notebook 01 descarta os que o MegaDetector não detectar) ou com outra espécie.
"""

from __future__ import annotations

import argparse
import collections
import csv
import io
import json
import random
import time
import urllib.parse
import urllib.request
from pathlib import Path

try:   # usa os certificados do Windows (evita erros de SSL)
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

API = "https://api.gbif.org/v1"
USER_AGENT = "fauna-camtrap-research-script/0.1"
SAIDA_PADRAO = Path("G:/My Drive/fotoarmadilhas/imagens_brutas")
LICENCAS = {"CC0_1_0": "CC0", "CC_BY_4_0": "CC BY 4.0", "CC_BY_NC_4_0": "CC BY-NC 4.0"}

ALVO = {
    "lobo": ["Canis lupus"],
    "javali": ["Sus scrofa"],
    "corco": ["Capreolus capreolus"],
}
OUTRAS = [
    "Canis lupus familiaris",   # cão: o principal confundidor do lobo
    "Vulpes vulpes", "Cervus elaphus", "Dama dama", "Meles meles", "Martes foina", "Martes martes",
    "Genetta genetta", "Herpestes ichneumon", "Felis catus", "Felis silvestris", "Lepus europaeus",
    "Lepus granatensis", "Oryctolagus cuniculus", "Erinaceus europaeus", "Sciurus vulgaris",
    "Bos taurus", "Ovis aries", "Capra hircus", "Equus caballus", "Aves",
]
# nomes científicos que NÃO contam como lobo, embora o GBIF os ponha sob Canis lupus
NAO_LOBO = ("familiaris", "dingo")
CAMPOS = ["arquivo", "gbif_id", "especie", "nome_gbif", "dataset_key", "dataset", "licenca",
          "local", "localidade", "pais", "data", "hora", "quadro", "n_quadros", "url",
          "url_ocorrencia"]


def pedir(url: str, params: dict | list | None = None, tentativas: int = 4, timeout: int = 90) -> bytes:
    if params:
        url = url + "?" + urllib.parse.urlencode(params, doseq=True)
    tentativa = 0
    while True:
        try:
            pedido = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(pedido, timeout=timeout) as resposta:
                return resposta.read()
        except Exception as erro:
            # 403/404: a foto não é pública (alguns projetos do Agouti); não adianta repetir
            if getattr(erro, "code", None) in (403, 404):
                raise
            if getattr(erro, "code", None) is None and not online():
                esperar_conexao()   # a falha era nossa, não do servidor: não gasta tentativa
                continue
            tentativa += 1
            if tentativa >= tentativas:
                raise
            espera = 5 * tentativa
            print(f"  falha ({erro}); tentando de novo em {espera}s")
            time.sleep(espera)


def online() -> bool:
    try:
        urllib.request.urlopen(urllib.request.Request(f"{API}/enumeration/country",
                                                      headers={"User-Agent": USER_AGENT}), timeout=15)
        return True
    except Exception:
        return False


def esperar_conexao() -> None:
    """Se a internet caiu, espera ela voltar (sem limite de tempo) antes de continuar."""
    if online():
        return
    print("  sem conexão com a internet: esperando ela voltar...", flush=True)
    inicio = time.time()
    while not online():
        time.sleep(20)
    print(f"  conexão de volta após {(time.time() - inicio) / 60:.0f} min; continuando", flush=True)


def taxon_key(nome: str) -> int:
    d = json.loads(pedir(f"{API}/species/match", {"name": nome, "strict": "true"}))
    if "usageKey" not in d:
        raise SystemExit(f"GBIF não reconhece o táxon {nome!r}")
    return d["usageKey"]


def filtros(args, licencas) -> dict:
    f = {"basisOfRecord": "MACHINE_OBSERVATION", "mediaType": "StillImage", "license": licencas}
    if args.pais:
        f["country"] = args.pais
    else:
        f["continent"] = "EUROPE"
    return f


def nome_dataset(chave: str, cache: dict = {}) -> str:
    if chave not in cache:
        try:
            cache[chave] = json.loads(pedir(f"{API}/dataset/{chave}")).get("title", "")
        except Exception:
            cache[chave] = ""
    return cache[chave]


def fatias(base: dict, dataset: str, total: int, paginas: int) -> list[dict]:
    """Até `paginas` consultas de 300 ocorrências, espalhadas no tempo.

    Conjuntos pequenos: páginas seguidas. Conjuntos grandes: o GBIF fica muito lento para
    paginar fundo (offset alto), então sorteia anos (ou meses de um ano) e lê só a primeira
    página de cada um.
    """
    base = {**base, "datasetKey": dataset}
    if total <= 300 * paginas:
        return [{**base, "offset": o} for o in range(0, total, 300)]
    facetas = json.loads(pedir(f"{API}/occurrence/search",
                               {**base, "limit": 0, "facet": "year", "facetLimit": 50}))["facets"]
    anos = [c["name"] for c in facetas[0]["counts"]] if facetas else []
    if len(anos) >= paginas:
        return [{**base, "year": a, "offset": 0} for a in random.sample(anos, paginas)]
    meses = [(a, m) for a in anos for m in range(1, 13)]
    random.shuffle(meses)
    return [{**base, "year": a, "month": m, "offset": 0} for a, m in meses[:paginas * 2]]


def candidatos(nome: str, args, licencas, ja_tem: set) -> dict[str, list]:
    """Ocorrências elegíveis de um táxon, agrupadas por conjunto de dados, em ordem aleatória."""
    chave = taxon_key(nome)
    base = {**filtros(args, licencas), "taxonKey": chave}
    faceta = json.loads(pedir(f"{API}/occurrence/search",
                              {**base, "limit": 0, "facet": "datasetKey", "facetLimit": args.max_datasets}))
    por_dataset = {}
    for c in faceta["facets"][0]["counts"] if faceta["facets"] else []:
        consultas = fatias(base, c["name"], c["count"], args.paginas)
        lista = []
        for consulta in consultas:
            pag = json.loads(pedir(f"{API}/occurrence/search", {**consulta, "limit": 300}))
            for r in pag["results"]:
                nome_r = (r.get("scientificName") or "").lower()
                if nome == "Canis lupus" and any(p in nome_r for p in NAO_LOBO):
                    continue
                fotos = [m for m in r.get("media", []) if m.get("identifier")
                         and m.get("type") == "StillImage"]
                if any(m.get("type") == "Sound" for m in r.get("media", [])):
                    continue   # gravações de som (ex.: Xeno-canto): a "foto" é um espectrograma
                if fotos and str(r["key"]) not in ja_tem:
                    lista.append((r, fotos))
            time.sleep(0.2)
        random.shuffle(lista)
        if lista:
            por_dataset[c["name"]] = lista
    total = sum(len(l) for l in por_dataset.values())
    print(f"  {nome}: {total} ocorrências elegíveis em {len(por_dataset)} conjuntos de dados")
    return por_dataset


def salvar(conteudo: bytes, destino: Path, lado_max: int) -> None:
    if lado_max:
        try:
            from PIL import Image
            im = Image.open(io.BytesIO(conteudo))
            if max(im.size) > lado_max:
                exif = im.info.get("exif", b"")
                im.thumbnail((lado_max, lado_max))
                im.convert("RGB").save(destino, quality=90, exif=exif)
                return
        except ImportError:
            pass
    destino.write_bytes(conteudo)


def linha(r: dict, fotos: list, i: int, especie: str) -> dict:
    lic = r.get("license", "")
    return dict(
        arquivo=f"gbif_{r['key']}.jpg", gbif_id=r["key"], especie=especie,
        nome_gbif=r.get("scientificName", ""), dataset_key=r["datasetKey"],
        dataset=nome_dataset(r["datasetKey"]),
        licenca=("CC0" if "zero" in lic else "CC BY-NC 4.0" if "by-nc" in lic else
                 "CC BY 4.0" if "by/" in lic else lic),
        local=r.get("locationID") or r.get("locality") or "", localidade=r.get("locality", ""),
        pais=r.get("countryCode", ""), data=r.get("eventDate", ""), hora=r.get("eventTime", ""),
        quadro=i + 1, n_quadros=len(fotos), url=fotos[i]["identifier"],
        url_ocorrencia=f"https://www.gbif.org/occurrence/{r['key']}")


def gravar(tabela: Path, registros: dict) -> None:
    with tabela.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CAMPOS)
        w.writeheader()
        w.writerows(registros.values())


def recuperar(destino: Path, registros: dict, nomes: list) -> int:
    """Recria pela API as linhas de fotos que estão na pasta sem linha no atribuicoes.csv
    (acontece se o processo for encerrado à força antes de gravar a tabela)."""
    n = 0
    for arq in sorted(destino.glob("gbif_*.jpg")):
        if arq.name in registros:
            continue
        try:
            r = json.loads(pedir(f"{API}/occurrence/{arq.stem.split('_', 1)[1]}"))
        except Exception as erro:
            print(f"  não deu para recuperar {arq.name}: {erro}")
            continue
        fotos = [m for m in r.get("media", []) if m.get("identifier") and m.get("type") == "StillImage"]
        if not fotos:
            continue
        nome_r = (r.get("scientificName") or "").lower()
        especie = next((n for n in sorted(nomes, key=len, reverse=True)
                        if n.lower() in nome_r or n == r.get("class")), r.get("species", ""))
        registros[arq.name] = linha(r, fotos, len(fotos) // 2, especie)
        n += 1
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("classe", choices=[*ALVO, "outras_especies"])
    ap.add_argument("--max", type=int, default=300, help="número de fotos a ter no fim, nesta fonte")
    ap.add_argument("--por-local", type=int, default=4, help="máximo de fotos por câmera (locationID)")
    ap.add_argument("--pais", help="código ISO do país (ex.: PT); sem isso, toda a Europa")
    ap.add_argument("--sem-nc", action="store_true", help="exclui CC BY-NC (só CC0 e CC BY)")
    ap.add_argument("--paginas", type=int, default=4,
                    help="páginas de 300 ocorrências lidas por táxon e conjunto de dados")
    ap.add_argument("--max-datasets", type=int, default=10,
                    help="por táxon, só os N conjuntos de dados com mais ocorrências")
    ap.add_argument("--lado-max", type=int, default=1920, help="reduz fotos maiores (0 = original)")
    ap.add_argument("--fonte", default="gbif_camtrap", help="nome da subpasta de fonte")
    ap.add_argument("--saida", type=Path, default=SAIDA_PADRAO)
    ap.add_argument("--semente", type=int, default=0)
    args = ap.parse_args()
    random.seed(args.semente)
    licencas = [k for k in LICENCAS if not (args.sem_nc and "NC" in k)]

    destino = args.saida / args.classe / args.fonte
    destino.mkdir(parents=True, exist_ok=True)
    tabela = destino / "atribuicoes.csv"
    registros: dict[str, dict] = {}
    if tabela.exists():
        with tabela.open(encoding="utf-8", newline="") as f:
            registros = {l["arquivo"]: l for l in csv.DictReader(f)}
    nomes = ALVO.get(args.classe, OUTRAS)
    recuperadas = recuperar(destino, registros, nomes)
    if recuperadas:
        gravar(tabela, registros)
        print(f"  {recuperadas} fotos sem linha no atribuicoes.csv foram recuperadas pela API")
    ja_tem, n_local = set(), collections.Counter()
    linhas = list(registros.values())
    for t in (args.saida / args.classe).glob("gbif*/atribuicoes.csv"):
        if t != tabela:
            with t.open(encoding="utf-8", newline="") as f:
                linhas += list(csv.DictReader(f))
    for l in linhas:
        ja_tem.add(str(l["gbif_id"]))
        n_local[(l["dataset_key"], l["local"])] += 1
    print(f"{args.classe}: {len(registros)} fotos já baixadas em {destino}")

    filas = {}   # táxon -> [candidatos do conjunto de dados 1, do conjunto 2, ...]
    for nome in nomes:
        filas[nome] = [l for l in candidatos(nome, args, licencas, ja_tem).values()]

    baixadas = erros = 0
    falhas_host = collections.Counter()   # servidores que não respondem são pulados após 3 falhas
    try:
        # alterna entre táxons (cada um com a mesma parte) e, dentro deles, entre conjuntos de dados
        while len(registros) < args.max and filas:
            for taxon in list(filas):
                if len(registros) >= args.max:
                    break
                listas = filas[taxon]
                fila = listas.pop(0) if listas else []
                while fila:
                    r, fotos = fila.pop()
                    local = (r["datasetKey"], r.get("locationID") or r.get("locality") or "")
                    if str(r["key"]) in ja_tem or (local[1] and n_local[local] >= args.por_local):
                        continue
                    i = len(fotos) // 2
                    url = fotos[i]["identifier"]
                    host = urllib.parse.urlparse(url).netloc
                    if falhas_host[host] >= 3:
                        continue
                    nome_arq = f"gbif_{r['key']}.jpg"
                    try:
                        salvar(pedir(url, tentativas=2, timeout=30), destino / nome_arq, args.lado_max)
                    except Exception as erro:
                        erros += 1
                        print(f"  erro em {url}: {erro}")
                        if getattr(erro, "code", None) is None:   # sem resposta (não é 403/404)
                            falhas_host[host] += 1
                            if falhas_host[host] == 3:
                                print(f"  {host} não responde: as próximas fotos dele serão puladas")
                        continue
                    falhas_host[host] = 0
                    registros[nome_arq] = linha(r, fotos, i, taxon)
                    ja_tem.add(str(r["key"]))
                    n_local[local] += 1
                    baixadas += 1
                    if baixadas % 10 == 0:
                        gravar(tabela, registros)   # se o processo morrer, perde no máximo 10 linhas
                    if baixadas % 25 == 0:
                        print(f"  {len(registros)}/{args.max} fotos")
                    break
                if fila:
                    listas.append(fila)   # volta para o fim: o próximo turno usa outro conjunto
                if not listas:
                    filas.pop(taxon)
    finally:   # grava as atribuições mesmo se for interrompido
        gravar(tabela, registros)

    print(f"Pronto: {baixadas} novas, {erros} erros, {len(registros)} no total em {destino}")
    for campo in ("especie", "dataset", "pais", "licenca"):
        print(f"  por {campo}:", dict(collections.Counter(l[campo] for l in registros.values()).most_common(12)))
    if len(registros) < args.max:
        print("Aviso: acabaram as ocorrências elegíveis antes de --max. "
              "Aumente --por-local ou --paginas, ou tire --pais.")
    print("Agora CONFIRA as fotos: apague as que não mostram o animal certo e a linha no atribuicoes.csv.")


if __name__ == "__main__":
    main()
