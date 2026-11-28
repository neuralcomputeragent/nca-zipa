# nca-zipa

Speech written down in the International Phonetic Alphabet by ZIPA, packed as an expert for the Elisa agent.

ZIPA (Zhu, Samir, Chodroff and Mortensen, ACL 2025) is a phone recogniser fitted on about 17,000 hours of speech in
many languages. This package does not fit anything. It gives the model the contract that `phonetics/write-down` of
`nca-phonetics` has, so the kernel holds two experts for the same request, and neither package depends on the other:
the two types are stated here with the same contents.

| Operation | Takes | Gives |
|---|---|---|
| `zipa/write-down` | `phonetics.waveform-16k` | `phonetics.ipa`: the sounds heard, in order, with a space between; the small model |
| `zipa/write-down-large` | `phonetics.waveform-16k` | the same, by the large model |

## The models

The model files are not in the distribution. Each expert names the SHA-256 of the file it reads and asks the agent
for it (`nca.agents.blob`) the first time it writes something down; installing the package and listing what it
contributes need no model. `elisa-package.json` is the package's record for an index: the commit of the code, and
for each file where it is published, its revision, its size and its digest.

| File | Published as | Size | Needed |
|---|---|---|---|
| small, 64 million numbers | `anyspeech/zipa-small-crctc-500k`, `model.fp16.onnx` | 132 MB | yes |
| large, 300 million numbers | `anyspeech/zipa-large-crctc-500k`, `model.fp16.onnx` | 604 MB | no |

The weights are licensed CC BY 4.0 by their authors and are used unchanged; see `NOTICE`. The models fitted on
pseudo-labelled speech are licensed for non-commercial use only and are not used here.

## What is in the package

`filterbank.py` is the model's input in numpy alone: 80 log band energies every 10 ms, as Kaldi computes them with a
reflected edge, within 0.0002 of the implementation the model was fitted with. The model writes letters and marks as
separate tokens; `sounds` joins a mark to the letter before it. Sounds are written as the model writes them: an
affricate is two letters with no tie bar, and a language's own conventions (which of `e` and `ɛ` its transcripts
use) are for the asker to bring to it. Decoding a compressed file to a waveform is left to the asker too.

## Measured

On a laptop's processor the small model takes 0.08 s for an utterance of four seconds. Held against transcripts, in
errors for every hundred sounds, each sound first brought to the symbol the language's transcripts use for it:

| | small | large |
|---|---|---|
| Catalan, English, French (Common Voice) | 2.2, 7.4, 9.8 | 1.3, 6.2, 8.9 |
| Belarusian, German (Common Voice) | 22.1, 25.5 | 21.5, 24.7 |
| Spanish, Italian (Common Voice) | | 11.8, 13.8 |
| 95 languages it was not fitted on (VoxAngeles, single words), nothing brought to their conventions | 54.4 | 54.7 |

The Common Voice figures are an upper reading: the model was fitted on that corpus's training split, with labels
made the way these transcripts were, so it has very likely met these recordings. The last row is clean, and shows
what the model is not: a phonetician's narrow transcription of a language never heard.

## Development

```
uv pip install -e .
python -m pytest -q tests
```

One test asks the kernel to write speech down and is skipped where the small model is not among the agent's blobs.
