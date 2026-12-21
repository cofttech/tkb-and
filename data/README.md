# Data preparation

All loaders are in `tkb_and/data.py`. Each returns a table with one row per author mention:

| Column | Content |
|---|---|
| `name` | block (ambiguous name or block id) |
| `paper` | publication id within the block |
| `label` | true author id (used only for scoring) |
| `title`, `affiliation`, `venue` | text, empty when missing |
| `coauthors` | list of coauthor names |
| `year` | publication year (float, NaN when missing) |

**AMiner-18.** `load_aminer18(zip)` reads the official KDD 2018 release. Authors with fewer than five publications are
removed, as in the official evaluation code. The 100 training names are drawn from the 500 training names with
`numpy.random.default_rng(42)`.

**AMiner-12 (ArnetMiner).** `load_arnetminer(folder)` reads one CSV per name (109 names, 7,528 publications).

**S2AND-KISTI.** `load_s2and(parquet, block_profile)` expects the KISTI part of S2AND as one table with the columns
`block_id, source_record_id, true_author_id, title, coauthors_json, affiliation, venue, year`, prepared from the
S2AND release. `blocks/kisti.txt` lists the 738 blocks used.

**LAGOS-AND.** `load_lagos(parquet)` expects the block-trimmed release with the columns
`block_id, paper_id, source_record_id, source_split, true_author_id, title, coauthors_json, affiliation, venue, year`.
Blocks of the test split (`source_split == 0`) with at least five publications and two authors are used (7,914 blocks).
