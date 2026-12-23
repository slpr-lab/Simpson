# Simpson

**Beyond Speaker Verification: Speaker Embeddings for Perceptual Similarity**

[![Demo](https://img.shields.io/badge/Demo-Page-blue)](https://slpr-lab.github.io/Simpson/)
![arXiv](https://img.shields.io/badge/arXiv-Paper-B31B1B)
[![OpenReview](https://img.shields.io/badge/OpenReview-ICLR_2027-8C1B13)](https://openreview.net/forum?id=yAeuz6RyBD)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Model-FFD21E)](https://huggingface.co/slpr-lab/Simpson)

Simpson is a speaker embedder that measures **Sim**ilarity like a **p**er**son**. Use it in place of a speaker verification model to compute speaker similarity (SIM) for TTS and voice conversion.

## Installation

```bash
git clone https://github.com/slpr-lab/Simpson.git
cd Simpson
uv sync
```

To use Simpson in another project, run `pip install git+https://github.com/slpr-lab/Simpson.git`.

## Usage

```python
from simpson import Simpson

model = Simpson.from_pretrained("slpr-lab/Simpson")

score = model.score("reference.wav", "synthesized.wav")    # 0 to 1, cosine rescaled on the VoxSim training set
cosine = model.cosine("reference.wav", "synthesized.wav")  # raw cosine
embedding = model.embed("audio.wav")                       # 256-dimensional unit vector
```

Score a list of pairs (one `reference|audio` per line) and print the mean:

```bash
uv run python infer.py --list pairs.txt --output scores.txt
```

Average scores on the VoxSim test set:

| Pair | Score | Listeners (scaled to 0–1) |
|---|:---:|:---:|
| Same speaker | 0.65 | 0.68 |
| Different speakers, same gender | 0.28 | 0.28 |
| Different speakers, different gender | 0.04 | 0.02 |

## Results

Spearman correlation (SRCC) with human similarity ratings. The released model is Simpson + DPO in the paper.

| Model | VoxSim (different speakers) | VCC2018 | VCC2020 | TTSDS2 |
|---|:---:|:---:|:---:|:---:|
| ECAPA-TDNN | -0.010 | 0.484 | 0.683 | 0.308 |
| WavLM(Large)-ECAPA | 0.061 | 0.400 | 0.647 | 0.320 |
| **Simpson + DPO** | **0.785** | **0.569** | **0.752** | **0.452** |

## Citation

```bibtex
@inproceedings{moon2027beyond,
  title     = {Beyond Speaker Verification: Speaker Embeddings for Perceptual Similarity},
  author    = {Junwon Moon and Seungbeom Kim and Hoseong Ahn and Kyuhong Shim},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=yAeuz6RyBD}
}
```

## License

The code is released under the Apache-2.0 license.
The model weights are built on [WavLM-Large](https://huggingface.co/microsoft/wavlm-large) and follow its CC BY-SA 3.0 license.
