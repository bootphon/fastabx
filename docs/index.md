---
title: fastabx
---

<div class="hero" markdown>

# ![fastabx](assets/logo-full.svg){ .hero-logo }

<div class="page-subtitle">A library for efficient computation of ABX discriminability</div>

[arXiv](https://arxiv.org/abs/2505.02692) · [GitHub](https://github.com/bootphon/fastabx) · [PyPI](https://pypi.org/project/fastabx) · [Demo](https://colab.research.google.com/github/bootphon/fastabx/blob/main/notebooks/demo.ipynb)

</div>

fastabx is a Python package for efficient computation of ABX discriminability.

The ABX discriminability measures how well categories of interest are separated in the representation space
by determining whether tokens from the same category are closer to each other than to those from a different category.
While ABX has been mostly used to evaluate speech representations,
it is a generic framework that can be applied to other domains of representation learning.

This package provides a simple interface that can be adapted to any ABX conditions, and to any input modality.

On speech, what to compare is described by an [item file](items.md). Some item files can be
[downloaded directly](items.md#item-downloads).

## Install

Install the package with pip:

```console
$ pip install fastabx
```

fastabx requires Python 3.12 or later, and depends on PyTorch 2.10.0 or later, NumPy, Polars, tqdm, and
[torchdtw](https://github.com/bootphon/torchdtw).

fastabx is available on Linux x86-64 (with glibc 2.34 or later[^glibc]), macOS arm64, and Windows x86-64.

## Citation

A preprint is available on arXiv: <https://arxiv.org/abs/2505.02692>

If you use fastabx in your work, please cite it:

```bibtex
@misc{fastabx,
  title={fastabx: A library for efficient computation of ABX discriminability},
  author={Maxime Poli and Emmanuel Chemla and Emmanuel Dupoux},
  year={2025},
  eprint={2505.02692},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2505.02692},
}
```

## Contents

- [ABX discriminability](abx.md): what the ABX task measures, and the ON, BY and ACROSS conditions.
- [User guide](guide.md): quickstart, Python API and command line interface.
- [Item files](items.md): the format describing what to compare, and where to download them.
- Examples
    - [Gaussians](examples/gaussians.md): ABX on samples drawn from Gaussians, checked against the closed-form score.
    - [Usage with other libraries](examples/external.md): computing the ZeroSpeech ABX with torchaudio or Transformers features.
    - [With constraints](examples/constraints.md): filtering the triplets inside each cell.
    - [Interactive demo](https://colab.research.google.com/github/bootphon/fastabx/blob/main/notebooks/demo.ipynb): run fastabx in your browser with Google Colab.
- Advanced
    - [Statistics](advanced/statistics.md): the variance of a score over speakers and models, and comparisons of groups of models.
    - [Bootstrap](advanced/bootstrap.md): confidence intervals, by resampling the tokens or the speakers.
    - [Coming from other libraries](advanced/comparison.md): differences with ABXpy and Libri-Light / ZeroSpeech 2021.
    - [Slicing features](advanced/slicing.md): how the onset and offset of a token are turned into a range of frames.
    - [Performance and memory](advanced/performance.md): what is allocated, and how to make it fit.
    - [Extending fastabx](advanced/extending.md): pooling, custom alignments, subsamplers, distances, accessors and hand-built cells.
- [API reference](api.md)
- [Troubleshooting](troubleshooting.md)

[^glibc]:
    The glibc constraint is due to the runners available in GitHub CI that are used to build torchdtw.
    If you build from source, you can use the lowest version of glibc supported by PyTorch.
