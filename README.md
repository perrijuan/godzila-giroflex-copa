# Godizila Model — Futebol/Copa 2026

Pacote com o ETL e os dados preparados para o modelo de predição de futebol.

## Conteúdo

- `etl/etl_copa.py` — pipeline ETL para gerar a camada `data/gold`.
- `data/gold/players_wc2026.csv` — jogadores das 48 seleções, extraídos do PDF FIFA.
- `data/gold/teams_wc2026.csv` — seleções classificadas/consideradas, com flag de anfitrião.
- `data/gold/matches_history.csv` — histórico internacional de partidas com Elo pré/pós-jogo.
- `data/gold/elo_ratings.csv` — rating Elo atual por seleção.
- `notebooks/fusion_model_copa.ipynb` — notebook do modelo de predição/fusão, já configurado para consumir `data/gold/*.csv` do ETL.
- `requirements.txt` — dependências do projeto.
- `docs/PROMPT_COMPLETO.md` — especificação completa do pipeline/modelo.

## Observação

Nenhum arquivo treinado `fusion_copa2026.keras` foi encontrado no projeto no momento da cópia. O notebook do modelo está incluído para treino/geração do modelo.

## Como usar o notebook

A partir desta pasta, instale as dependências e abra o notebook:

```bash
pip install -r requirements.txt
jupyter lab notebooks/fusion_model_copa.ipynb
```

As saídas do treino/previsão são salvas em `outputs/`.

## Como regenerar os dados

A partir desta pasta:

```bash
python etl/etl_copa.py \
  --pdf data/bronze/SquadLists-English.pdf \
  --history-csv data/gold/matches_history.csv \
  --outdir data/gold
```
