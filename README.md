# TKB-AND

Code for **"TKB-AND: A Training-Free Temporal Evidence Fusion Framework for Author Name Disambiguation"** (Waqas et al., under review).

TKB-AND clusters the publications of an ambiguous name without task-specific model training and without the true number
of authors (it uses pretrained text embeddings). Its parameters were calibrated once on 100 AMiner training names and are transferred unchanged to the other
datasets.

* **Stages 1–4** build precise clusters with joint rules on coauthors and affiliations, starting within each
  publication year (Stage 1), joining year by year (Stage 2), across all years (Stage 3), and finally with all four
  features — coauthor, affiliation, title, venue (Stage 4).
* **Stage 5** builds a temporally consistent, variant-aware knowledge base (KB) for every cluster and merges clusters
  with Dempster–Shafer evidence from coauthors, affiliations, venues, and titles, combined with Yager's rule. Every
  merge is stored with the masses of the four sources and a short reason.

Two operating points are reported: **OP1** (high precision, θ = 0.66) and **OP2** (best F1, θ = 0.38). All parameter
values are listed in [`config/parameters.json`](config/parameters.json).

## Installation

```bash
git clone https://github.com/cofttech/tkb-and.git && cd tkb-and
pip install -r requirements.txt
```

Python 3.10 or later. No GPU is needed.

## Data

The datasets are not redistributed here; they are available from their original sources:

| Dataset | Source | Files used |
|---|---|---|
| AMiner-18 | Zhang et al. (2018), KDD Cup name-disambiguation release `na-data-kdd18.zip` | `pubs_raw.json`, `name_to_pubs_train_500.json`, `name_to_pubs_test_100.json` |
| AMiner-12 (ArnetMiner) | Wang et al. (2011), ArnetMiner name-disambiguation data (109 names) | one CSV per name with `Title, Co_authors, Affiliation, Conference, Year, label` |
| S2AND-KISTI | Subramanian et al. (2021), S2AND | KISTI table (see [`data/README.md`](data/README.md)) |
| LAGOS-AND | Zhang et al. (2023), block-trimmed release | test split (`source_split == 0`) |

[`data/README.md`](data/README.md) describes the table format and how each table is built. The exact blocks used in
the paper are listed in [`blocks/`](blocks/):

| File | Blocks | Use |
|---|---|---|
| `aminer18_train.txt` | 100 | calibration (drawn with seed 42 from the 500 training names) |
| `aminer18_test.txt` | 100 | official test names |
| `arnetminer.txt` | 109 | complete dataset |
| `kisti.txt` | 738 | eligible KISTI blocks |
| `lagos.txt` | 7,914 | test-split blocks with ≥ 5 publications and ≥ 2 authors |
| `lagos_sample.txt` | 1,000 | sample (seed 42) used only to choose θ under the re-tuned protocol; the re-tuned results are reported on the other 6,914 blocks |

### Title and venue vectors

Titles and normalised venue names are embedded once with OpenAI `text-embedding-3-small` (1536 dimensions). Put
cached vectors as `title_*.npz` and `venue_*.npz` (arrays `hashes`, `emb`) in one folder and pass it with `--emb`.
Missing vectors are computed when `OPENAI_API_KEY` is set (the cost is capped with `--budget`, in US dollars; for
example, the 162,229 LAGOS-AND titles cost about 0.08 USD).

## Reproducing the paper

| Paper | Command |
|---|---|
| Overall results, AMiner-18 test names | `python scripts/reproduce.py main --data aminer18 --aminer-zip na-data-kdd18.zip --emb emb/ --retune` |
| Overall results and comparison, AMiner-12 | `python scripts/reproduce.py main --data arnetminer --arnetminer-dir arnetminer/ --emb emb/ --retune` |
| S2AND-KISTI | `python scripts/reproduce.py main --data kisti --kisti kisti.parquet --kisti-profile kisti_block_profile.csv --emb emb/ --retune` |
| LAGOS-AND (B-cubed) | `python scripts/reproduce.py main --data lagos --lagos lagos_and.parquet --emb emb/ --retune` |
| Ablation, bootstrap intervals, precision–recall grid | `python scripts/reproduce.py ablation --aminer-zip ... --arnetminer-dir ... --emb emb/` |
| Sensitivity to the masses | `python scripts/reproduce.py sensitivity --aminer-zip ... --emb emb/` |
| Missing metadata | `python scripts/reproduce.py missing --aminer-zip ... --emb emb/` |
| Time and memory per block | `python scripts/reproduce.py runtime --aminer-zip ... --emb emb/` |
| Comparison with MHCF | `python scripts/reproduce.py mhcf --arnetminer-dir ... --emb emb/` |

Results are written to `results/`. Each summary also gives the number of blocks without predicted pairs (`no_pred_pairs`), which are left out of macro P, and macro P when they
count as zero (`P_zero`). It reports pairwise macro P (over blocks with predicted pairs) and R
(over blocks with true pairs), F1 as the harmonic mean of macro P and R **and** as the mean of the per-name F1 (the
values of most compared studies are consistent with this aggregation), and micro B-cubed bP, bR, bF.

`results/mhcf_arnetminer_per_name.csv` holds the per-name MHCF results on ArnetMiner (Table A.26 of Liaquat, 2024),
used for the MHCF comparison.

## Using TKB-AND on new data

```python
from tkb_and.embeddings import EmbeddingStore
from tkb_and.pipeline import run_dataset

store = EmbeddingStore(); store.load_dir("emb/"); store.embed_missing(df)
(blocks, inits), labels, rows = run_dataset(df, persons, store)   # labels["OP2"][block] -> cluster id per row
```

`df` has one row per author mention with columns `name` (block), `paper`, `label` (may be a dummy value when no
ground truth exists), `title`, `coauthors` (list of names), `affiliation`, `venue`, `year`. `persons` maps each block
to the person name that is removed from the coauthor lists (or `None`). Pass `log=[]` to `run_dataset` to record the
reason of every Stage-5 merge.

## Citation

If you use this code, please cite the paper (see [`CITATION.cff`](CITATION.cff)).

## License

MIT (see [`LICENSE`](LICENSE)). The datasets keep their original licenses.
