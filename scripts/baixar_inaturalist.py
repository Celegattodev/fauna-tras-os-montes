"""Baixa fotos de observações do iNaturalist para imagens_brutas/<classe>/<fonte>/.

Critérios: grau de pesquisa (identificação confirmada pela comunidade), animal fora de
cativeiro, foto com licença aberta, anotada como "organismo" (exclui fezes, pegadas,
ossos etc., muito comuns nas observações de lobo), animal não morto, uma foto por
observação e no máximo --max-por-usuario observações do mesmo observador (evita dezenas
de fotos quase iguais da mesma câmera).

A autoria e a licença de cada foto ficam em <saida>/<classe>/<fonte>/atribuicoes.csv.
É retomável: arquivos já baixados são pulados.

Uso (só biblioteca padrão do Python):
    python scripts/baixar_inaturalist.py corco --max 300
    python scripts/baixar_inaturalist.py lobo --max 300                    # Península Ibérica
    python scripts/baixar_inaturalist.py lobo --max 300 --regiao europa    # completa com a Europa

Cada região vai para a sua subpasta (inat_iberia, inat_europa). Observações já baixadas
em qualquer subpasta da classe não se repetem. --max conta só a subpasta da região.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path

API = "https://api.inaturalist.org/v1/observations"
USER_AGENT = "fauna-camtrap-research-script/0.1"
LICENCAS = "cc0,cc-by,cc-by-sa,cc-by-nc,cc-by-nc-sa"
TAXONS = {
    "corco": 42184,   # Capreolus capreolus
    "lobo": 42048,    # Canis lupus (inclui a subespécie C. l. signatus)
    "javali": 42134,  # Sus scrofa
}
REGIOES = {"iberia": 61015, "europa": 97391, "mundo": None}
EVIDENCIA, ORGANISMO = 22, 24       # anotação "Evidence of Presence" = "Organism"
VIVO_OU_MORTO, MORTO = 17, 19       # anotação "Alive or Dead" = "Dead"
SAIDA_PADRAO = Path("G:/My Drive/fotoarmadilhas/imagens_brutas")
CAMPOS = ["arquivo", "observacao_id", "foto_id", "url_observacao", "url_foto", "licenca",
          "atribuicao", "observador", "data", "local", "taxon"]


def pedir(url: str, params: dict | None = None, tentativas: int = 4) -> bytes:
    if params:
        url = url + "?" + urllib.parse.urlencode(params)
    for tentativa in range(tentativas):
        try:
            pedido = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(pedido, timeout=60) as resposta:
                return resposta.read()
        except Exception as erro:  # rede instável ou limite de requisições
            if tentativa == tentativas - 1:
                raise
            espera = 5 * (tentativa + 1)
            print(f"  falha ({erro}); tentando de novo em {espera}s")
            time.sleep(espera)
    raise RuntimeError("inalcançável")


def observacoes(taxon_id: int, place_id: int | None, so_organismo: bool):
    """Percorre as observações por id decrescente (paginação estável)."""
    id_abaixo = None
    while True:
        params = dict(taxon_id=taxon_id, quality_grade="research", captive="false",
                      photos="true", photo_license=LICENCAS, per_page=200,
                      order_by="id", order="desc")
        if so_organismo:
            params.update(term_id=EVIDENCIA, term_value_id=ORGANISMO)
        if place_id:
            params["place_id"] = place_id
        if id_abaixo:
            params["id_below"] = id_abaixo
        pagina = json.loads(pedir(API, params))["results"]
        if not pagina:
            return
        for obs in pagina:
            anotacoes = {(a.get("controlled_attribute_id"), a.get("controlled_value_id"))
                         for a in obs.get("annotations", [])}
            vestigio = any(t == EVIDENCIA and v != ORGANISMO for t, v in anotacoes)
            if vestigio or (VIVO_OU_MORTO, MORTO) in anotacoes:
                continue
            yield obs
        id_abaixo = pagina[-1]["id"]
        time.sleep(1.0)  # o iNaturalist pede no máximo ~1 requisição por segundo


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("classe", choices=sorted(TAXONS))
    parser.add_argument("--max", type=int, default=300, help="número de fotos a ter no fim")
    parser.add_argument("--max-por-usuario", type=int, default=15)
    parser.add_argument("--regiao", choices=sorted(REGIOES), default="iberia")
    parser.add_argument("--fonte", help="nome da subpasta de fonte (padrão: inat_<regiao>)")
    parser.add_argument("--incluir-sem-anotacao", action="store_true",
                        help="inclui observações sem anotação de evidência (podem ser fezes ou pegadas; "
                             "o MegaDetector descarta as que não têm animal)")
    parser.add_argument("--saida", type=Path, default=SAIDA_PADRAO)
    parser.add_argument("--tamanho", default="large", choices=["medium", "large", "original"],
                        help="medium ~500 px, large ~1024 px")
    args = parser.parse_args()

    fonte = args.fonte or f"inat_{args.regiao}"
    destino = args.saida / args.classe / fonte
    destino.mkdir(parents=True, exist_ok=True)
    tabela = destino / "atribuicoes.csv"
    registros: dict[str, dict] = {}
    if tabela.exists():
        with tabela.open(encoding="utf-8", newline="") as arquivo:
            registros = {linha["arquivo"]: linha for linha in csv.DictReader(arquivo)}
    por_usuario = Counter(linha["observador"] for linha in registros.values())
    ja_tem = {linha["observacao_id"] for linha in registros.values()}
    for outra in (args.saida / args.classe).glob("*/atribuicoes.csv"):   # outras regiões
        if outra != tabela:
            with outra.open(encoding="utf-8", newline="") as arquivo:
                for linha in csv.DictReader(arquivo):
                    ja_tem.add(linha["observacao_id"])
                    por_usuario[linha["observador"]] += 1
    print(f"{args.classe}: {len(registros)} fotos já baixadas em {destino}")

    baixadas = erros = 0
    try:
        for obs in observacoes(TAXONS[args.classe], REGIOES[args.regiao], not args.incluir_sem_anotacao):
            if len(registros) >= args.max:
                break
            usuario = (obs.get("user") or {}).get("login", "")
            if str(obs["id"]) in ja_tem or por_usuario[usuario] >= args.max_por_usuario:
                continue
            foto = next((f for f in obs.get("photos", []) if f.get("license_code")), None)
            if foto is None or not foto.get("url"):
                continue
            url = foto["url"].replace("/square.", f"/{args.tamanho}.")
            nome = f"inat_{obs['id']}_{foto['id']}.jpg"
            try:
                (destino / nome).write_bytes(pedir(url))
            except Exception as erro:
                erros += 1
                print(f"  erro em {url}: {erro}")
                continue
            registros[nome] = dict(
                arquivo=nome, observacao_id=obs["id"], foto_id=foto["id"],
                url_observacao=f"https://www.inaturalist.org/observations/{obs['id']}",
                url_foto=url, licenca=foto["license_code"], atribuicao=foto.get("attribution", ""),
                observador=usuario, data=obs.get("observed_on") or "",
                local=obs.get("place_guess") or "", taxon=(obs.get("taxon") or {}).get("name", ""))
            por_usuario[usuario] += 1
            ja_tem.add(str(obs["id"]))
            baixadas += 1
            if baixadas % 25 == 0:
                print(f"  {len(registros)}/{args.max} fotos")
            time.sleep(0.3)
    finally:  # grava as atribuições mesmo se for interrompido
        with tabela.open("w", encoding="utf-8", newline="") as arquivo:
            escritor = csv.DictWriter(arquivo, fieldnames=CAMPOS)
            escritor.writeheader()
            escritor.writerows(registros.values())

    print(f"Pronto: {baixadas} novas, {erros} erros, {len(registros)} no total em {destino}")
    print("Licenças:", dict(Counter(linha["licenca"] for linha in registros.values())))
    if len(registros) < args.max:
        print("Aviso: acabaram as observações elegíveis antes de chegar a --max. "
              "Use outra --regiao, --incluir-sem-anotacao ou aumente --max-por-usuario.")


if __name__ == "__main__":
    main()
