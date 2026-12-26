# RAG-based event summarization

Given two countries and a date, what is one likely to do towards the other? This project retrieves relevant news articles, asks a GPT model to answer from them, and checks the predicted actions against real events coded in [GDELT](https://www.gdeltproject.org/).

It compares three ways of finding the articles: keyword search (BM25), BM25 with Sentence-BERT re-ranking, and Dense Passage Retrieval (DPR). It was my MSc Data Science dissertation at the University of Glasgow.

## How it works

```mermaid
flowchart LR
    Q["Query: country A, country B, date"] --> R["Retriever<br/>BM25, BM25 + SBERT, or DPR"]
    N[("50,000 news articles")] --> R
    R -->|top 15 articles| G["GPT-3.5 or GPT-4"]
    G --> S["Written answer"]
    G --> D["Three predicted actions"]
    D --> E["Compare with the recorded events"]
```

For example, query 1 asks what Australia will do towards China on 1 November 2023. The recorded events are "Express intent to meet or negotiate" and "Make a visit". Actions are described using [CAMEO](Dataset/info/CAMEO_relation.txt), a standard list of event types.

## Notebooks

| Notebook | Retrieval | Queries run | Saved answers |
|---|---|---:|---|
| [Baseline_Model](Baseline_Model.ipynb) | BM25 | 50 | [eval_bm25_4.json](Dataset/Output/eval_bm25_4.json) |
| [Proposed_RAG](Proposed_RAG.ipynb) | DPR | 50 | [DPR_GPT4.json](Dataset/Output/DPR_GPT4.json) |
| [BM25_GPT_3_5](BM25_GPT_3_5.ipynb) | BM25 | 4 | [BM25_3_5_1.json](Dataset/Output/BM25_3_5_1.json) |
| [SBERT_GPT_3_5](SBERT_GPT_3_5.ipynb) | BM25, then SBERT re-ranking | 4 | [SBERT_3.5_50k.json](Dataset/Output/SBERT_3.5_50k.json) |
| [SBERT_GPT_4](SBERT_GPT_4.ipynb) | BM25, then SBERT re-ranking | 4 | [SBERT_4_50k.json](Dataset/Output/SBERT_4_50k.json) |
| [DPR_GPT_3_5](DPR_GPT_3_5.ipynb) | DPR | 4 | [DPR_3.5_50k.json](Dataset/Output/DPR_3.5_50k.json) |

The 4-query notebooks were quick trials for choosing a design. The `model_name` argument of `classify_relationship` sets the GPT model.

Each saved answer holds the model's text, the recorded events, the closest matching pair of actions with its similarity score, and the articles retrieved.

## Limitations

- **Similarity scores are not comparable between retrievers.** The BM25 notebooks measure similarity with BERT, the SBERT notebooks with MiniLM and the DPR notebooks with OpenAI's ada-002, and each model has its own scale. BLEU and ROUGE are also computed differently in the two 50-query notebooks.
- **Retrieval does not filter by date.** A query can retrieve articles published after the date it asks about, so this measures explaining events rather than strictly forecasting them.
- **The samples are small**: 50 queries at most, all from November 2023.

## Run it

You need Python 3.10, an OpenAI API key (calls are billed), and ideally a GPU for the DPR notebooks, which encode all 50,000 articles.

```bash
git clone https://github.com/shirisha4m/RAG-based-summarization.git
cd RAG-based-summarization
pip install -r requirements.txt
export OPENAI_API_KEY="..."
jupyter notebook
```

Download the [news articles from Google Drive](https://drive.google.com/file/d/1q8ws-MzdIkQ2dbBza-F6D2U9_Up5tvG0/view?usp=drive_link) and save them as `Dataset/data/data_news_50k.csv`. The other data files are already in the repository. Start Jupyter from the repository root, because the notebooks use relative paths.

The code uses the older `openai` 0.28 interface, so keep the pinned version.

## Data

| Path | Contents |
|---|---|
| `Dataset/data/test_subset/` | 100 queries with their recorded events. The notebooks use the first 50. |
| `Dataset/data/test/` | The full set of 705 queries |
| `Dataset/info/` | CAMEO event codes, country names and precomputed embeddings |
| `Dataset/Output/` | Saved answers from each notebook |

The events come from GDELT. The project was inspired by and compared with [MIRAI](https://arxiv.org/abs/2407.01231), a benchmark for forecasting international events with language models.

## Acknowledgements

Thanks to Dr. Zaiqiao Meng for guidance and support throughout the dissertation.
