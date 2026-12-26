# RAG-based event summarisation

Does better retrieval help a language model forecast how one country will act towards another? This project compares keyword search (BM25) with dense retrieval (DPR and SBERT) as the retrieval step in front of GPT-3.5 and GPT-4.

It was my MSc Data Science dissertation at the University of Glasgow, supervised by Dr. Zaiqiao Meng. It uses event data derived from [GDELT](https://www.gdeltproject.org/) and takes MIRAI as its point of comparison.

## How it works

```mermaid
flowchart LR
    Q[Query: country A, country B, date] --> R[Retriever: BM25, SBERT or DPR]
    N[(News articles)] --> R
    R -->|top 15 articles| G[GPT-3.5 or GPT-4]
    G --> S[Summary and three predicted relations]
    S --> E[Compare with the recorded CAMEO relations]
```

[CAMEO](Dataset/info/CAMEO_relation.txt) is a standard set of codes for political events, such as "Make a visit" or "Express intent to meet or negotiate".

## Results

BM25 and DPR were each run on the same 50 queries. This table scores both saved output files with the same method.

| Measure | BM25 | DPR |
|---|---:|---:|
| Closest predicted relation matches a recorded one exactly | 0 of 50 | 1 of 50 |
| ROUGE-L, full response against recorded relations | 0.021 | 0.036 |
| ROUGE-1, closest predicted relation only | 0.183 | 0.138 |

Exact matches are too rare to separate the two, DPR is ahead on ROUGE-L and BM25 on ROUGE-1. With 50 queries this is a mixed result, not proof that either retriever is better.

One BM25 answer and four DPR answers could not be parsed, so they have no predicted relation and count as misses.

**Don't compare the scores stored in the JSON files directly.** The two notebooks calculate them differently:

- **Similarity:** the BM25 notebook uses BERT embeddings, and the DPR notebook uses `text-embedding-ada-002`.
- **BLEU and ROUGE:** the BM25 notebook scores the short predicted relations, and the DPR notebook scores the full response.

The SBERT and GPT-3.5 comparison runs cover only four queries each, so they are exploratory.

## Notebooks

| Notebook | Retriever | Generator | Queries |
|---|---|---|---:|
| `Baseline_Model.ipynb` | BM25 | GPT-4 | 50 |
| `Proposed_RAG.ipynb` | DPR | Set by `model_name` (default `gpt-3.5-turbo`) | 50 |
| `BM25_GPT_3_5.ipynb` | BM25 | GPT-3.5 | 4 |
| `DPR_GPT_3_5.ipynb` | DPR | GPT-3.5 | 4 |
| `SBERT_GPT_3_5.ipynb` | BM25, then SBERT re-ranking | GPT-3.5 | 4 |
| `SBERT_GPT_4.ipynb` | BM25, then SBERT re-ranking | GPT-4 | 4 |

Saved outputs are in `Dataset/Output`. The 50-query runs are `eval_bm25_4.json` (BM25) and `DPR_GPT4.json` (DPR).

## Run it

1. Download the [news dataset](https://drive.google.com/file/d/1q8ws-MzdIkQ2dbBza-F6D2U9_Up5tvG0/view?usp=drive_link), which is too large for GitHub, and put `data_news_50k.csv` in `Dataset/data/`.
2. Install the packages, using Python 3.10:
   ```bash
   pip install -r requirements.txt
   ```
3. Set `OPENAI_API_KEY` in your environment. The notebooks make paid API calls.
4. Start Jupyter from the repository root, because the notebooks use relative paths. Several notebooks save to `Dataset/Output/forecast_results.json`, so rename that file between runs.

## Limitations

- The main comparison uses 50 queries, so small differences may be noise.
- Retrieval does not filter by date, so a query can retrieve articles published after the day it asks about.
- BLEU and ROUGE reward shared wording, so they suit short relation labels poorly.
- The notebooks use an older version of the OpenAI library.
