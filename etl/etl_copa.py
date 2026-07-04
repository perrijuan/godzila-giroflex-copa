#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
============================================================================
 ETL COPA 2026 — Fusion Model input builder
============================================================================
Arquitetura medalhão:  BRONZE (raw)  ->  SILVER (limpo)  ->  GOLD (model-ready)

Fontes:
  1) PDF OFICIAL FIFA (base dos jogadores)  -> pdfplumber
     https://fdp.fifa.org/assetspublic/ce281/pdf/SquadLists-English.pdf
  2) Wikipedia "2026 FIFA World Cup squads" -> requests + BeautifulSoup
  3) Histórico de partidas internacionais   -> CSV (martj42/results ou FBref)
     https://github.com/martj42/international_results  (results.csv)

Saídas (data/gold):
  - players_wc2026.csv     (1248 jogadores das 48 seleções)
  - teams_wc2026.csv       (48 seleções + host flag + confederação)
  - matches_history.csv    (partidas internacionais p/ Dixon-Coles/GRU/TFT)
  - elo_ratings.csv        (Elo pré-jogo por partida + Elo atual por seleção)

NÃO instala nada e NÃO precisa de rede se você passar os arquivos locais
(--pdf, --history-csv). O scraping da Wikipedia é opcional (--scrape-wiki).

Uso:
  python etl_copa.py \
      --pdf ./data/bronze/SquadLists-English.pdf \
      --history-csv ./data/bronze/results.csv \
      --scrape-wiki \
      --outdir ./data/gold
============================================================================
"""
from __future__ import annotations

import argparse
import logging
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("etl_copa")

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
FIFA_PDF_URL = "https://fdp.fifa.org/assetspublic/ce281/pdf/SquadLists-English.pdf"
WIKI_SQUADS_URL = "https://en.wikipedia.org/wiki/2026_FIFA_World_Cup_squads"
HISTORY_CSV_URL = (
    "https://raw.githubusercontent.com/martj42/"
    "international_results/master/results.csv"
)
HOSTS_2026 = {"United States", "USA", "Mexico", "Canada"}
POSITIONS = {"GK", "DF", "MF", "FW"}
UA = {"User-Agent": "Mozilla/5.0 (research ETL; +https://ufrj.br) python-requests"}

# Nomes no PDF/FIFA nem sempre batem com os nomes do histórico
# `martj42/international_results`. O modelo usa o histórico/Elo como referência,
# então canonizamos para maximizar cobertura de ratings e sequências temporais.
TEAM_ALIASES = {
    "Bosnia And Herzegovina": "Bosnia and Herzegovina",
    "Cabo Verde": "Cape Verde",
    "Congo DR": "DR Congo",
    "Czechia": "Czech Republic",
    "Côte D'Ivoire": "Ivory Coast",
    "IR Iran": "Iran",
    "Korea Republic": "South Korea",
    "Türkiye": "Turkey",
    "USA": "United States",
}


def canonical_team_name(team: str) -> str:
    """Nome de seleção compatível com o histórico internacional/Elo."""
    if not isinstance(team, str):
        return team
    team = team.strip()
    return TEAM_ALIASES.get(team, team)


# ===========================================================================
# BRONZE — coleta
# ===========================================================================
def download(url: str, dest: Path) -> Path:
    """Baixa um arquivo se ainda não existir localmente (idempotente)."""
    import requests

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        log.info("[bronze] já existe: %s", dest.name)
        return dest
    log.info("[bronze] baixando %s", url)
    r = requests.get(url, headers=UA, timeout=60)
    r.raise_for_status()
    dest.write_bytes(r.content)
    return dest


# ---------------------------------------------------------------------------
# 1) PDF OFICIAL FIFA  ->  jogadores
# ---------------------------------------------------------------------------
def parse_fifa_pdf(pdf_path: Path) -> pd.DataFrame:
    """
    Extrai as 48 escalações do PDF oficial.
    Layout real observado por linha de jogador (SquadLists-English.pdf v1):
      <#> <POS> <PLAYER NAME> <FIRST NAME(S)> <LAST NAME(S)> <NAME ON SHIRT> \
          <DOB dd/mm/aaaa> <Club (COD)> <HEIGHT> <CAPS> <GOALS>
    e cabeçalho de time numa linha isolada:  "<Country> (COD)".
    Estratégia robusta: varre o texto, detecta o time atual pelo header
    "Nome (COD)"; cada linha iniciada por "<numero> <POS>" vira um jogador.
    """
    import pdfplumber

    rows: list[dict] = []
    current_team = None
    current_code = None

    team_hdr = re.compile(r"^([A-ZÀ-Þ][A-Za-zÀ-ÿ .'\-]+?)\s*\(([A-Z]{3})\)\s*$")
    # <#> <POS> <nomes...> dd/mm/yyyy <Club (COD)> <HEIGHT> <CAPS> <GOALS>
    player_re = re.compile(r"^(\d{1,2})\s+(GK|DF|MF|FW)\b")
    dob_re = re.compile(r"(\d{2}/\d{2}/\d{4})")

    log.info("[bronze] lendo PDF: %s", pdf_path)
    with pdfplumber.open(str(pdf_path)) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ""
            for raw in text.split("\n"):
                line = raw.strip()
                if not line:
                    continue

                # header de seleção?
                m = team_hdr.match(line)
                if m and m.group(2) not in POSITIONS:
                    current_team = m.group(1).strip()
                    current_code = m.group(2).strip()
                    continue

                # linha de jogador? começa por "<numero> <POS>"
                pm = player_re.match(line)
                if pm and current_team:
                    shirt_no = int(pm.group(1))
                    pos = pm.group(2)
                    dob_m = dob_re.search(line)
                    dob = dob_m.group(1) if dob_m else None
                    # nome = bloco entre a posição e a DOB (PLAYER/FIRST/LAST/SHIRT)
                    if dob_m:
                        name = line[pm.end():dob_m.start()].strip()
                        tail = line[dob_m.end():].strip()
                    else:
                        toks = line.split()
                        name = " ".join(toks[2:5])
                        tail = " ".join(toks[5:])
                    # club (COD) + numeros no final (height, caps, goals)
                    club_m = re.search(r"(.+?\([A-Z]{3}\))", tail)
                    club = club_m.group(1).strip() if club_m else None
                    nums = re.findall(r"\b\d+\b", tail)
                    height = int(nums[-3]) if len(nums) >= 3 else None
                    caps = int(nums[-2]) if len(nums) >= 2 else None
                    goals = int(nums[-1]) if len(nums) >= 1 else None
                    rows.append(
                        dict(
                            team=current_team,
                            fifa_code=current_code,
                            shirt_no=shirt_no,
                            position=pos,
                            player_name=name,
                            date_of_birth=dob,
                            club=club,
                            height_cm=height,
                            caps=caps,
                            goals=goals,
                            source="fifa_pdf",
                        )
                    )

    df = pd.DataFrame(rows)
    log.info("[bronze] PDF -> %d jogadores em %d seleções",
             len(df), df["team"].nunique() if len(df) else 0)
    return df


# ---------------------------------------------------------------------------
# 2) Wikipedia squads  ->  BeautifulSoup (enriquecimento / fallback)
# ---------------------------------------------------------------------------
def scrape_wiki_squads(url: str = WIKI_SQUADS_URL, delay: float = 1.0) -> pd.DataFrame:
    """
    Scrape das tabelas de escalação da Wikipedia com BeautifulSoup.
    Cada seleção tem um <h3> com o nome e uma tabela .sortable logo abaixo.
    Colunas típicas: No. | Pos. | Player | Date of birth (age) | Caps | Goals | Club
    """
    import requests
    from bs4 import BeautifulSoup

    log.info("[bronze] scraping Wikipedia: %s", url)
    r = requests.get(url, headers=UA, timeout=60)
    r.raise_for_status()
    soup = BeautifulSoup(r.text, "lxml")

    rows: list[dict] = []
    # A Wikipedia (MediaWiki >= 2023) removeu o <span class="mw-headline">;
    # os títulos agora ficam diretamente em <h2>/<h3> (às vezes dentro de
    # <div class="mw-heading">). Cobrimos os dois layouts.
    headlines = soup.select("span.mw-headline")
    if headlines:
        header_iter = [(hl.get_text(strip=True),
                        hl.find_parent(["h2", "h3", "h4"]))
                       for hl in headlines]
    else:
        header_iter = [(h.get_text(strip=True), h)
                       for h in soup.select("h2, h3, h4")]

    for team, header_tag in header_iter:
        if not team or header_tag is None:
            continue
        # primeira tabela de squad após o header
        table = header_tag.find_next("table", class_=re.compile("sortable|wikitable"))
        if table is None:
            continue
        try:
            from io import StringIO
            parsed = pd.read_html(StringIO(str(table)))[0]
        except (ValueError, ImportError):
            continue
        # tabelas podem vir com MultiIndex de colunas -> achata
        if isinstance(parsed.columns, pd.MultiIndex):
            parsed.columns = [
                " ".join(str(x) for x in tup if str(x) != "nan").strip()
                for tup in parsed.columns
            ]
        parsed.columns = [str(c).lower() for c in parsed.columns]
        # heurística de mapeamento de colunas
        colmap = {}
        for c in parsed.columns:
            if "pos" in c:
                colmap[c] = "position"
            elif "player" in c or "name" in c:
                colmap[c] = "player_name"
            elif "birth" in c or "age" in c:
                colmap[c] = "dob_age"
            elif "cap" in c:
                colmap[c] = "caps"
            elif "goal" in c:
                colmap[c] = "goals"
            elif "club" in c:
                colmap[c] = "club"
            elif c in ("no.", "no", "#"):
                colmap[c] = "shirt_no"
        parsed = parsed.rename(columns=colmap)
        keep = [c for c in ["shirt_no", "position", "player_name",
                            "dob_age", "caps", "goals", "club"]
                if c in parsed.columns]
        if "player_name" not in keep:
            continue
        parsed = parsed[keep].copy()
        # remove colunas de nome duplicado (mantém a primeira ocorrência)
        parsed = parsed.loc[:, ~parsed.columns.duplicated()]
        parsed["team"] = team
        parsed["source"] = "wikipedia"
        rows.append(parsed)
        time.sleep(delay)  # scraping educado

    if not rows:
        log.warning("[bronze] Wikipedia: nenhuma tabela reconhecida")
        return pd.DataFrame()
    df = pd.concat(rows, ignore_index=True)
    log.info("[bronze] Wikipedia -> %d linhas em %d headers",
             len(df), df["team"].nunique())
    return df


# ===========================================================================
# SILVER — limpeza e consolidação
# ===========================================================================
def _norm_name(s: str) -> str:
    from unidecode import unidecode

    if not isinstance(s, str):
        return ""
    return re.sub(r"\s+", " ", unidecode(s).lower().strip())


def build_players_gold(pdf_df: pd.DataFrame, wiki_df: pd.DataFrame) -> pd.DataFrame:
    """PDF é a fonte-base; Wikipedia enriquece (market value/idade quando houver)."""
    base = pdf_df.copy()
    if base.empty and not wiki_df.empty:
        log.warning("[silver] PDF vazio -> usando Wikipedia como base")
        base = wiki_df.copy()

    if "team" in base.columns:
        base["team_raw"] = base["team"]
        base["team"] = base["team"].map(canonical_team_name)

    base["player_key"] = base["player_name"].map(_norm_name)
    base["team_key"] = base["team"].map(_norm_name)

    if not wiki_df.empty and "player_name" in wiki_df.columns:
        w = wiki_df.copy()
        if "team" in w.columns:
            w["team_raw"] = w["team"]
            w["team"] = w["team"].map(canonical_team_name)
        w["player_key"] = w["player_name"].map(_norm_name)
        w["team_key"] = w["team"].map(_norm_name)
        extra = [c for c in ["shirt_no", "dob_age"]
                 if c in w.columns and c not in base.columns]
        if extra:
            base = base.merge(
                w[["player_key", "team_key", *extra]].drop_duplicates(
                    ["player_key", "team_key"]),
                on=["player_key", "team_key"], how="left",
            )

    base = base.drop_duplicates(["player_key", "team_key"]).reset_index(drop=True)
    base["player_id"] = np.arange(1, len(base) + 1)
    log.info("[silver] players consolidado -> %d jogadores", len(base))
    return base


def build_teams_gold(players: pd.DataFrame) -> pd.DataFrame:
    # `fifa_code` só existe quando o PDF da FIFA é a base; se caímos no
    # fallback da Wikipedia a coluna pode não existir -> cria vazia.
    if "fifa_code" not in players.columns:
        players = players.assign(fifa_code=pd.NA)
    teams = (players[["team", "fifa_code"]]
             .dropna(subset=["team"])
             .drop_duplicates()
             .reset_index(drop=True))
    teams["is_host"] = teams["team"].isin(HOSTS_2026).astype(int)
    teams["team_id"] = np.arange(1, len(teams) + 1)
    log.info("[silver] teams -> %d seleções", len(teams))
    return teams


# ---------------------------------------------------------------------------
# 3) Histórico de partidas + Elo
# ---------------------------------------------------------------------------
def load_history(csv_path: Path | None) -> pd.DataFrame:
    """
    results.csv (martj42): date, home_team, away_team, home_score,
    away_score, tournament, city, country, neutral.
    """
    if csv_path and csv_path.exists():
        df = pd.read_csv(csv_path)
    else:
        log.info("[bronze] baixando histórico: %s", HISTORY_CSV_URL)
        df = pd.read_csv(HISTORY_CSV_URL)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date", "home_score", "away_score"])
    df = df.sort_values("date").reset_index(drop=True)
    log.info("[silver] histórico -> %d partidas (%s a %s)",
             len(df), df["date"].min().date(), df["date"].max().date())
    return df


def compute_elo(
    history: pd.DataFrame,
    k: float = 40.0,
    home_adv: float = 65.0,
    base: float = 1500.0,
    mov: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """
    World Football Elo. Retorna:
      - history com colunas elo_home_pre / elo_away_pre / elo_home_post / elo_away_post
      - dict {team: elo_atual}
    K ajustado por importância de torneio e por margem de vitória (MOV).
    """
    rating: dict[str, float] = {}
    # Peso (K) por importância do torneio. Torneios não listados usam `k`
    # (parâmetro configurável via --elo-k), garantindo que o argumento tenha efeito.
    imp = {
        "FIFA World Cup": 60, "FIFA World Cup qualification": 40,
        "Copa América": 50, "UEFA Euro": 50, "African Cup of Nations": 50,
        "Confederations Cup": 45, "Friendly": 20,
    }
    cols = {c: [] for c in
            ["elo_home_pre", "elo_away_pre", "elo_home_post", "elo_away_post"]}

    for _, row in history.iterrows():
        h, a = row["home_team"], row["away_team"]
        rh = rating.get(h, base)
        ra = rating.get(a, base)
        neutral = bool(row.get("neutral", False))
        adv = 0.0 if neutral else home_adv
        # expectativa
        eh = 1.0 / (1.0 + 10 ** (-((rh + adv) - ra) / 400.0))
        ea = 1.0 - eh
        gh, ga = row["home_score"], row["away_score"]
        sh = 1.0 if gh > ga else 0.5 if gh == ga else 0.0
        sa = 1.0 - sh
        kk = imp.get(str(row.get("tournament", "Friendly")), k)
        if mov:
            diff = abs(gh - ga)
            g = 1.0 if diff <= 1 else (1.5 if diff == 2 else (11 + diff) / 8.0)
            kk *= g
        cols["elo_home_pre"].append(rh)
        cols["elo_away_pre"].append(ra)
        rh_new = rh + kk * (sh - eh)
        ra_new = ra + kk * (sa - ea)
        cols["elo_home_post"].append(rh_new)
        cols["elo_away_post"].append(ra_new)
        rating[h], rating[a] = rh_new, ra_new

    for c, v in cols.items():
        history[c] = v
    log.info("[silver] Elo calculado; %d seleções com rating", len(rating))
    return history, rating


# ===========================================================================
# GOLD — persistência
# ===========================================================================
def save_gold(outdir: Path, **frames: pd.DataFrame) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    for name, df in frames.items():
        # remove NUL/control chars que o PDF injeta e quebram o to_csv
        obj_cols = df.select_dtypes(include="object").columns
        if len(obj_cols):
            df = df.copy()
            df[obj_cols] = df[obj_cols].apply(
                lambda s: s.map(
                    lambda v: re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", v)
                    if isinstance(v, str) else v
                )
            )
        p = outdir / f"{name}.csv"
        df.to_csv(p, index=False)
        log.info("[gold] salvo %-22s (%d linhas)", p.name, len(df))


# ===========================================================================
# MAIN
# ===========================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="ETL Copa 2026 -> gold CSVs")
    ap.add_argument("--pdf", type=Path, default=None,
                    help="PDF oficial FIFA local (senão baixa)")
    ap.add_argument("--history-csv", type=Path, default=None,
                    help="results.csv local (senão baixa martj42)")
    ap.add_argument("--scrape-wiki", action="store_true",
                    help="scrape Wikipedia squads (BeautifulSoup)")
    ap.add_argument("--download-pdf", action="store_true",
                    help="baixa o PDF oficial da FIFA se --pdf não existir")
    ap.add_argument("--outdir", type=Path, default=Path("./data/gold"))
    ap.add_argument("--bronze", type=Path, default=Path("./data/bronze"))
    ap.add_argument("--elo-k", type=float, default=40.0)
    args = ap.parse_args()

    # ---- PDF ----
    pdf_path = args.pdf
    if (pdf_path is None or not pdf_path.exists()):
        if args.download_pdf:
            pdf_path = download(FIFA_PDF_URL, args.bronze / "SquadLists-English.pdf")
        else:
            log.error("PDF não encontrado. Passe --pdf <arquivo> ou --download-pdf")
            return 2
    pdf_df = parse_fifa_pdf(pdf_path)

    # ---- Wikipedia (opcional) ----
    wiki_df = scrape_wiki_squads() if args.scrape_wiki else pd.DataFrame()

    # ---- consolida jogadores / times ----
    players = build_players_gold(pdf_df, wiki_df)
    teams = build_teams_gold(players)

    # ---- histórico + Elo ----
    history = load_history(args.history_csv)
    history, elo_now = compute_elo(history, k=args.elo_k)
    elo_df = (pd.DataFrame({"team": list(elo_now), "elo": list(elo_now.values())})
              .sort_values("elo", ascending=False).reset_index(drop=True))

    # ---- salva ----
    save_gold(
        args.outdir,
        players_wc2026=players,
        teams_wc2026=teams,
        matches_history=history,
        elo_ratings=elo_df,
    )
    log.info("ETL concluído com sucesso.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
