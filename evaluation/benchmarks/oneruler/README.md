# OneRuler dataset

[OneRuler](https://arxiv.org/abs/2502.00913) is a multilingual long-context benchmark built on top of [RULER](https://arxiv.org/abs/2404.06654). It evaluates models across 26 languages with 7 synthetic tasks that test both retrieval and aggregation, including a "needle-in-a-haystack" variant where the needle does not exist (`niah_none`).

## Tasks

| Task | Category | Description |
|------|----------|-------------|
| `niah_single` | Retrieval | Single needle, single key, single query |
| `niah_none` | Retrieval | Query key is absent — correct answer is the language-specific word for "none" |
| `niah_multikey` | Retrieval | 4 needles inserted, 1 queried |
| `niah_multivalue` | Retrieval | 1 key mapped to 4 values, all must be retrieved |
| `niah_multiquery` | Retrieval | 1 needle, 2 simultaneous queries |
| `cwe` | Aggregation | Common words extraction (harder: freq ratio 20:10) |
| `cwe_easy` | Aggregation | Common words extraction (easier: freq ratio 30:3) |

## Languages

26 languages: `cs`, `da`, `de`, `en`, `es`, `fa`, `fi`, `fr`, `hi`, `hu`, `it`, `ja`, `ko`, `nl`, `no`, `pl`, `pt`, `ru`, `sr`, `st`, `sv`, `sw`, `ta`, `uk`, `vi`, `zh`

## Hugging Face dataset

The Hugging Face dataset for OneRuler can be found at `simonjegou/oneruler`. Each config is named `{language}_{context_length}` (e.g. `en_4096`, `ko_16384`), with a single `test` split. To reproduce this dataset:

1. Clone the [OneRuler repository](https://github.com/mungg/OneRuler) and ensure the data files are in place:
   - `OneRuler/OneRuler/data/books/{lang}/*.txt` — one book per language used as the haystack distractor
   - `OneRuler/OneRuler/data/prompt/{lang}/niah.txt` and `cwe.txt` — translated prompt templates
   - `OneRuler/OneRuler/data/vocab/100_noun_list_translated.tsv` — translated noun vocabulary for NIAH keys
   - `OneRuler/OneRuler/data/vocab/dictionaries/{Language}/{Language}.csv` — POS-tagged word lists for CWE

2. Install dependencies:
   ```
   pip install -r /path/to/OneRuler/requirement.txt
   ```

3. Set `ONERULER_DIR`, `DATA_DIR`, and `TOKENIZER_PATH` at the top of `generate.sh`, then run it:
   ```
   bash generate.sh
   ```
   This loops over all 26 languages and the configured sequence lengths (`4096`, `8192`, `16384`), calling `OneRuler/prepare.py` for each `(language, context_length, task)` combination. Output is written to:
   ```
   data/oneruler/{lang}/{context_length}/{task}/validation.jsonl
   ```

4. Set `data_dir`, `prompt_dir`, and `repo_id` in `create_huggingface_dataset.py`, then run it:
   ```
   python create_huggingface_dataset.py
   ```

## Implementation notes

### Context/question splitting

Unlike the original RULER pipeline, which splits the combined `input` string using hardcoded English regex patterns, `create_huggingface_dataset.py` reads the language-specific prompt templates directly from `OneRuler/data/prompt/{lang}/` to find the exact boundary strings. This works correctly for all 26 languages.

### `niah_none` scoring

`niah_none` samples have no needle in the haystack. A prediction is correct if it contains the language-specific none-word (loaded from `prompt/{lang}/niah.txt`, e.g. `"none"` for English, `"없음"` for Korean, `"无"` for Chinese) and does **not** contain any digit sequence (to penalise hallucinated numbers).

### Tokenizer

By default `meta-llama/Meta-Llama-3.1-8B` is used as the tokenizer when generating samples, matching the convention in the original RULER HuggingFace pipeline. Context lengths are therefore approximate when evaluated with other models' tokenizers.

### `tokens_to_generate` / `max_new_tokens`

OneRuler uses smaller generation budgets than the original RULER:

| Task category | `max_new_tokens` |
|---------------|-----------------|
| `niah`        | 30              |
| `cwe`         | 50              |