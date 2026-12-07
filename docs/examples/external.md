# Usage with other libraries

In this tutorial, we will show how to compute the Triphone ABX error rate
within speaker of the 11th layer of HuBERT base, on the dev-clean subset of LibriSpeech.
This will show how to use fastabx with various libraries.
The only thing to adapt is the feature extraction part, everything else is handled by `zerospeech_abx`.

In the following examples, the wav files are in the `dev-clean` directory and the item file is
`triphone-dev-clean.item`, one of the ZeroSpeech 2021 triphone item file that can be
[downloaded directly](../items.md#item-downloads). Here `feature_maker` computes the representations on the fly
from the audio, instead of loading pre-computed features; see [Item files](../items.md) for the other arguments of
[`Dataset.from_item`][fastabx.Dataset.from_item]. The audio is read with [soundfile](https://python-soundfile.readthedocs.io).

!!! note

    HuBERT base was trained on raw waveforms, while HuBERT large and extra large expect each waveform to be
    normalized to zero mean and unit variance first, with `F.layer_norm(x, x.shape)`. The torchaudio bundles apply
    this normalization when the model needs it. With Transformers, it is up to you: do not rely on
    `Wav2Vec2FeatureExtractor`, whose configuration for `facebook/hubert-base-ls960` sets `do_normalize=True`
    although the model was trained without normalization.

## With torchaudio

```python
import soundfile as sf
import torch
import torchaudio
from fastabx import zerospeech_abx

layer = 11
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
bundle = torchaudio.pipelines.HUBERT_BASE
model = bundle.get_model().eval().to(device)


@torch.inference_mode()
def maker(path: str) -> torch.Tensor:
    x, sr = sf.read(path, dtype="float32")
    assert sr == bundle.sample_rate
    features, _ = model.extract_features(torch.from_numpy(x).unsqueeze(0).to(device))
    return features[layer - 1].squeeze(0)


abx = zerospeech_abx(
    "./triphone-dev-clean.item",
    "./dev-clean",
    max_size_group=10,
    feature_maker=maker,
    extension=".wav",
)
print(abx)
```

## With Transformers

```python
import soundfile as sf
import torch
from fastabx import zerospeech_abx
from transformers import HubertModel

layer, sample_rate = 11, 16_000
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = HubertModel.from_pretrained("facebook/hubert-base-ls960").eval().to(device)


@torch.inference_mode()
def maker(path: str) -> torch.Tensor:
    x, sr = sf.read(path, dtype="float32")
    assert sr == sample_rate
    outputs = model(torch.from_numpy(x).unsqueeze(0).to(device), output_hidden_states=True)
    return outputs.hidden_states[layer].squeeze(0)  # hidden_states[0] is the input of the Transformer


abx = zerospeech_abx(
    "./triphone-dev-clean.item",
    "./dev-clean",
    max_size_group=10,
    feature_maker=maker,
    extension=".wav",
)
print(abx)
```
