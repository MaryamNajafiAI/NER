# MarSan at SemEval-2022 Task 11: multilingual complex named-entity recognition

[![Paper](https://img.shields.io/badge/ACL%20Anthology-2022.semeval--1.226-176B70?style=flat-square)](https://aclanthology.org/2022.semeval-1.226/)
[![SemEval-2022 Task 11](https://img.shields.io/badge/SemEval--2022-Task%2011%20MultiCoNER-555?style=flat-square)](https://aclanthology.org/2022.semeval-1.196/)
[![Python 3.8](https://img.shields.io/badge/python-3.8-555?style=flat-square)](requirements.txt)
[![License: MIT](https://img.shields.io/badge/license-MIT-555?style=flat-square)](LICENSE)

Code for our system in SemEval-2022 Task 11, **MultiCoNER**: finding complex, ambiguous named
entities, such as titles of creative works, products and groups, in short sentences with little
context, across 11 languages.

## Approach

```mermaid
flowchart LR
    S[Sentence] --> T[T5 / mT5 encoder]
    T --> E[Transformer encoder layer<br/>8 heads]
    E --> C[Token classifier]
    C --> B[BIO tags<br/>PER · LOC · GRP · CORP · PROD · CW]
```

- A pre-trained T5 encoder (mT5 for the multilingual setting) feeds one transformer encoder layer and a
  linear token classifier.
- **Sub-token check.** Only the first sub-token of each word carries its tag; the others are masked,
  so every word gets exactly one prediction. This added 4 points of F1 in English.
- Six configurations were compared on the English development set, and the model was then evaluated
  on the other languages. The paper reports the scores.

## Data

`data/SemEval/` holds the MultiCoNER training and development sets released by the task organisers,
in CoNLL format: Bangla, Chinese, Dutch, English, Farsi, German, Hindi, Korean, Russian, Spanish and
Turkish, plus the multilingual and code-mixed tracks. Each language has 15,300 training and 800
development sentences. The data belongs to the MultiCoNER organisers, and their terms apply.

## Setup and training

```bash
python3.8 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python src/trainer.py \
  --train_data EN-English/en_train.conll \
  --dev_data EN-English/en_dev.conll \
  --n_epochs 10        # the default is 1
```

The trainer fine-tunes `t5-large` by default; `--language_model_path` and
`--language_model_tokenizer_path` accept any Hugging Face id or local directory. It evaluates on the
development set, logs to `assets/` and keeps the best checkpoints by validation loss and F1. Every
option, with its default, is in [`src/configuration/config.py`](src/configuration/config.py).

`src/inferencer.py` writes predictions in CoNLL format; set the checkpoint path at the top of its
`__main__` block.

## Repository layout

| Path | Contents |
|---|---|
| `src/trainer.py` | Training and development-set evaluation |
| `src/inferencer.py` | Predictions in CoNLL format |
| `src/models/` | T5 encoder + transformer encoder + classifier, and earlier variants |
| `src/data_preparation/`, `src/indexer/` | CoNLL reading, sub-token alignment, label indexing |
| `data/SemEval/` | MultiCoNER train and dev sets |

## Citation

```bibtex
@inproceedings{tavan-najafi-2022-marsan,
  title     = {{M}ar{S}an at {S}em{E}val-2022 Task 11: Multilingual complex named entity recognition using {T}5 and transformer encoder},
  author    = {Tavan, Ehsan and Najafi, Maryam},
  booktitle = {Proceedings of the 16th International Workshop on Semantic Evaluation (SemEval-2022)},
  year      = {2022},
  address   = {Seattle, United States},
  publisher = {Association for Computational Linguistics},
  pages     = {1639--1647},
  doi       = {10.18653/v1/2022.semeval-1.226}
}
```

## License

MIT. Team MarSan: [Ehsan Tavan](https://github.com/Ehsan-Tavan) and [Maryam Najafi](https://github.com/MaryamNajafiAI).
