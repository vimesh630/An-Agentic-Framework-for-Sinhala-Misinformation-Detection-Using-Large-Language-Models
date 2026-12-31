# An Agentic Framework for Sinhala Misinformation Detection Using Large Language Models

Final year Individual Research Project (CM4609), Informatics Institute of Technology, affiliated with Robert Gordon University.

The project checks Sinhala news articles by comparing their claims with evidence. It has two parts so far:

- **Dataset A:** pairs of a real Sinhala news article and an altered, false version of the same article.
- **Evidence store:** old news articles that the agents search for evidence.

## Folder layout

| Path | What it is | In Git |
|---|---|---|
| `dataset_builder/build_dataset_v2.py` | Reads NSINA, labels topics and holds the shared functions | Yes |
| `dataset_builder/finalize_dataset_a.py` | Makes, checks and exports the final strong pairs | Yes |
| `dataset_builder/data_structuring.py` | Turns the article dates into `YYYY-MM-DD` | Yes |
| `evidence_store/` | Makes and searches the evidence store | Yes |
| `evidence_store_data/` | The store itself: articles, keyword index and vectors | No |
| `dataset_v3_output/` | First full run. `finalize_dataset_a.py` still reads it, so keep it | No |
| `dataset_v4_output/` | Final Dataset A, its working files and the hand review | No |
| `.env` | Private settings. Copy `.env.example` to make it | No |

The datasets are not in Git because they are large and contain news text owned by its publishers.

## Set up (Windows)

```
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
gcloud auth application-default login
```

Then open `.env` and fill in the values.

## Dataset A

Run every command from the main project folder.

| Step | Command |
|---|---|
| Show the counts (free) | `python dataset_builder/finalize_dataset_a.py --status` |
| Make strong pairs (paid Gemini calls) | `python dataset_builder/finalize_dataset_a.py --fill --six --flexible --model gemini-3.8-flash --flex --think low --rpm 60 --workers 20 --budget 15` |
| Write the final files | `python dataset_builder/finalize_dataset_a.py --export` |
| Clean the dates | `python dataset_builder/data_structuring.py dataset_v4_output` |

A pair is **strong** when:

1. the changed fact is the main point, and the headline or first lines show it
2. the altered article does not contradict itself
3. the new statement is really false
4. it is believable, natural Sinhala, with only one false fact

The six change types are person, organisation, location, number, event outcome and claim reversal. Topics are equal. Change types are as equal as the news allows, and none fills more than 25% of a topic.

After `--export`, fill in `dataset_v4_output/hand_review.xlsx`, then run `--export` again. Pairs marked `n` under KEEP are replaced by spare pairs.

## Evidence store

| Step | Where | Command |
|---|---|---|
| 1. Choose and clean the articles | Laptop | `python evidence_store/prepare_articles.py --sample 1000` |
| 2. Make the vectors (BGE-M3) | Colab with a GPU | open `evidence_store/colab_vectors.ipynb` |
| 3. Search | Colab or laptop | `python evidence_store/search.py --data evidence_store_data/small "claim" --before 2023-06-05` |

Leave out `--sample 1000` to make the full store. Install the extra packages for step 3 on the laptop with `pip install -r evidence_store/requirements.txt`. Run the checks with `python evidence_store/test_evidence_store.py`.

Every strong Dataset A pair, every spare pair and every near-copy of them is left out, so the store never holds the original of an article being checked. Each search joins a meaning search (FAISS) and a keyword search (BM25), and never returns news published after the given day.

## Responsible use

The altered articles are **false on purpose** and name real people. They are for research only. Do not share them without the FALSE label.
