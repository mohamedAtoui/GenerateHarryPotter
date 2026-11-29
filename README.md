# Learning character generation

Train a small GRU to predict the next character, then compare sampling temperatures.
The repository name comes from an earlier experiment; the runnable lesson now uses
Lewis Carroll's public-domain **Alice's Adventures in Wonderland**.

## Run

Use Python 3.11 or 3.12.

```sh
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt pytest
python download.py
python char_rnn.py train data/alice.txt --steps 1000 --seed 42
python char_rnn.py sample outputs/alice/checkpoint.pt --temperature 0.9
python -m pytest -q
```

The downloader uses a pinned GITenberg mirror of Project Gutenberg ebook 11,
keeps the original file and license, normalizes newlines and records checksums.
[Source and attribution](https://github.com/GITenberg/Alice-s-Adventures-in-Wonderland_11)
remain separate from the model code. Downloaded text stays in ignored `data/`.

## What to inspect

[`examples/alice/report.json`](examples/alice/report.json) records the actual
1,000-update CPU run: configuration, training and validation loss, and 200-character
samples at temperatures 0.5, 0.9 and 1.2. Its checkpoint can be loaded directly:

```sh
python char_rnn.py sample examples/alice/checkpoint.pt --prompt 'Alice ' --temperature 0.9
```

The final 10% of the book is held out; vocabulary is learned from training text.
The default model has 46,986 parameters. It learns local spelling patterns and
still produces broken prose. Lower character loss is not a measure of story
quality, originality or factual knowledge.

[`char_rnn.py`](char_rnn.py) contains the complete model, training and sampling.
[`notebooks/character_generation.ipynb`](notebooks/character_generation.ipynb)
walks through the same steps. Tests check causal behavior, train-only vocabulary,
checkpoint loading and reproducible sampling. New runs write to ignored `outputs/`.
