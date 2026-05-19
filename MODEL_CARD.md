---
language:
- hi
- bn
- ta
- te
- mr
- gu
- kn
- ml
- pa
- or
- as
- ur
- sa
- mai
- sd
- ks
- doi
- kok
- mni
- ne
- brx
- sat
tags:
- audio
- speech
- automatic-speech-recognition
- conformer
- indic
- multilingual
- hindi
license: apache-2.0
datasets:
- google/fleurs
- mozilla-foundation/common_voice_17_0
- ai4bharat/IndicSUPERB
metrics:
- wer
- cer
model-index:
- name: indic-conformer-600m
  results:
  - task:
      type: automatic-speech-recognition
      name: Automatic Speech Recognition
    dataset:
      name: FLEURS
      type: google/fleurs
      args: hi_in
    metrics:
    - type: wer
      value: null
      name: WER
  - task:
      type: automatic-speech-recognition
    dataset:
      name: Common Voice 17
      type: mozilla-foundation/common_voice_17_0
      args: hi
    metrics:
    - type: wer
      value: null
      name: WER
---

# Indic Conformer ASR — 600M

A **600-million parameter Conformer model** for automatic speech recognition across **all 22 scheduled Indian languages**. Fine-tuned for high accuracy on Hindi and other Indic scripts.

## Model Description

This model uses a **Conformer** (Convolution-augmented Transformer) architecture, which combines the local feature extraction power of convolutional layers with the global context modelling of transformers — making it particularly effective for tonal and morphologically rich Indic languages.

- **Architecture**: Conformer encoder + CTC/Attention decoder
- **Parameters**: ~600M
- **Input**: 16kHz mono audio → 80-dim log-Mel filterbank features
- **Output**: Subword transcription (multilingual BPE vocabulary)

## Supported Languages

All 22 languages listed under the 8th Schedule of the Indian Constitution:
`hi` `bn` `ta` `te` `mr` `gu` `kn` `ml` `pa` `or` `as` `ur` `sa` `mai` `sd` `ks` `doi` `kok` `mni` `ne` `brx` `sat`

## How to Use

### Via Docker (easiest)

```bash
docker pull paperships/my_images:asr_multilingual_v3

docker run --rm \
  -v /path/to/audio:/audio \
  paperships/my_images:asr_multilingual_v3 \
  --input /audio/speech.wav \
  --language hi
```

### Via Python wrapper (from GitHub repo)

```bash
git clone https://github.com/paperships/indic-asr-conformer
cd indic-asr-conformer
pip install -r requirements.txt
python inference/transcribe.py --audio speech.wav --language hi
```

## Evaluation Results

| Dataset | Language | WER (%) | CER (%) |
|---------|----------|---------|---------|
| FLEURS Hindi | `hi` | TBD | TBD |
| CommonVoice 17 Hindi | `hi` | TBD | TBD |
| IndicSUPERB Hindi | `hi` | TBD | TBD |

> Results will be updated after benchmark runs. See the [GitHub repo](https://github.com/paperships/indic-asr-conformer) for evaluation scripts.

## Training Details

- **Base architecture**: Indic Conformer
- **Fine-tuning**: Hindi + multilingual Indic corpus
- **Framework**: TBD
- **Hardware**: TBD

## Intended Use

- Hindi and Indic language speech-to-text transcription
- Voice interfaces for Indic language applications
- Research on low-resource and multilingual ASR for Indian languages
- Accessibility tools for Indic language speakers

## Limitations

- Performance may vary across dialects and recording conditions
- Very low-resource languages among the 22 may have higher WER
- Best results with 16kHz clean microphone audio

## Citation

```bibtex
@misc{indic-conformer-600m,
  author    = {Abhay},
  title     = {Indic Conformer ASR: A 600M parameter multilingual model for Indian languages},
  year      = {2026},
  url       = {https://huggingface.co/paperships/indic-conformer-600m}
}
```

## License

Apache 2.0
