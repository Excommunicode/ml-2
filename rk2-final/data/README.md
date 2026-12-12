# Cached data

Everything in this directory is derived and can be rebuilt:

```
python src/prepare_data.py           # build whatever is missing
python src/prepare_data.py --force   # rebuild every file
```

| File | What it is |
|---|---|
| `massive.parquet` | 5 400 balanced MASSIVE utterances: 4 320 in-scope (12 scenarios) + 1 080 held out (6 scenarios) |
| `mlsum.parquet` | 4 000 MLSUM news headlines + summaries, 4 languages, 4 mapped categories |
| `emb_massive_{minilm,mbert,labse}.npz` | L2-normalised embeddings of the above, one file per encoder |
| `emb_mlsum_{minilm,mbert,labse}.npz` | the same for the news corpus |

The parquet files are the exact samples the notebooks use, so a rerun reproduces the published numbers
without downloading anything. Model weights are not stored here — `sentence-transformers` and
`transformers` keep them in the usual Hugging Face cache (`~/.cache/huggingface`).
