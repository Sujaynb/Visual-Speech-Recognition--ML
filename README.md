# Visual Speech Recognition (VSR) - ML

A repository for training and evaluating visual speech recognition (lipreading) models using machine learning techniques.

## Summary

This project implements pipelines to preprocess video data, train lipreading models, and run inference to transcribe speech from silent video.

## Features

- Data preprocessing (frame extraction, face/lip cropping)
- Model training and evaluation scripts
- Inference pipeline for single videos and batches
- Utilities for decoding and scoring (WER/CER)

## Requirements

- Python 3.8+
- PyTorch
- OpenCV
- NumPy
- tqdm

Install with:

```bash
python -m pip install -r requirements.txt
```

## Quickstart

1. Prepare your dataset following the expected structure:

```
data/
  train/
  val/
  test/
```

Each split should contain video files and corresponding transcripts (or annotations) as used by the project's preprocessing scripts.

2. Preprocess the data:

```bash
python scripts/preprocess.py --data-dir data --out-dir processed --resize 112
```

3. Train a model:

```bash
python train.py --config configs/default.yaml --output-dir experiments/run1
```

4. Evaluate / run inference:

```bash
python evaluate.py --checkpoint experiments/run1/checkpoint.pt --data processed/test
python inference.py --video path/to/video.mp4 --checkpoint experiments/run1/checkpoint.pt
```

## Project structure

- scripts/           - preprocessing and utility scripts
- models/            - model definitions
- data/              - (recommended) dataset location
- experiments/       - training outputs and checkpoints

## Contributing

Contributions are welcome. Please open issues or pull requests with clear descriptions of changes.

## License

Add a license file or set the license for this repository.
