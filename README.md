![Speech Emotion · PyTorch · Transformers · Wav2Vec2](docs/assets/readme/hero.svg)

<p align="center">
  <a href="#open-the-notebook"><strong>Notebook</strong></a> &nbsp; · &nbsp;
  <a href="#reproducibility-checks"><strong>Checks</strong></a> &nbsp; · &nbsp;
  <a href="Main.ipynb"><strong>Open file</strong></a>
</p>

# Speech emotion classification

[Main.ipynb](Main.ipynb) uses Wav2Vec2 to classify short recordings into seven emotion categories. The classification head assigns one label to each clip.

## Count the recordings

| What is counted | Count |
| --- | ---: |
| Tracked WAV paths | 5,800 |
| Distinct file contents by Git blob ID | 2,800 |
| Output categories | 7 |

Use the Git index to repeat the first two counts without loading audio or model weights. Run these commands at the repository root in a POSIX shell.

```bash
git ls-files -- '*.wav' | wc -l
git ls-files -s -- '*.wav' | awk '{print $2}' | sort -u | wc -l
```

Identical files can have different paths. Check that the training and evaluation sets do not share a blob before comparing accuracy.

## Inspect the audio first

![Audio clip → Audio encoder → Emotion class](docs/assets/readme/workflow.svg)

The notebook derives labels from the final part of each filename, plots waveforms and spectrograms, then loads training clips at 16 kHz. It uses `facebook/wav2vec2-base` as the starting checkpoint. Initial model loading needs network access or a populated cache.

## Reproducibility checks

- **Duplicates** — The notebook stops its directory walk when the list length equals 2,800. Traversal order alone does not ensure unique recordings. Check content overlap across the train and test split before reporting scores.
- **Label order** — The mapping follows the order in which labels appear. Keep that mapping with the model when interpreting output indices.
- **Processor settings** — The processor call spells the sampling argument `smapling_rate` and uses `truncate`. Inspect warnings and tensor lengths with your Transformers version before training.

## Open the notebook

Run these commands from the repository root on macOS or Linux. In PowerShell, replace the activation line with `.\.venv\Scripts\Activate.ps1`.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab numpy pandas seaborn matplotlib librosa torch torchaudio transformers accelerate scikit-learn
python -m jupyter lab Main.ipynb
```

Use compatible PyTorch and torchaudio builds. Review the audio examples before running the training cells. The notebook requests an 80/20 split and one training epoch. The save step writes to `./wav2vec2`. No trained checkpoint is included at that path.
