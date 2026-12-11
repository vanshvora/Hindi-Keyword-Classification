# Hindi keyword classification with IndicVoices

This project compares a logistic regression baseline and a lightweight CNN for nine Hindi voice commands. The experiment uses speaker-disjoint IndicVoices clips and includes two CNN training runs, an FP32 deployment export, static INT8 calibration, and local CPU benchmarks.

Each input in the closed-set experiment is expected to belong to one of the nine trained commands. The original design included `abhi`, `unknown`, and `silence` as additional labels. The configurable pipeline still supports those labels for a future open-set experiment.

## Dataset and audit

The supplied archives derive from AI4Bharat's IndicVoices, Hindi configuration, revision `c96f9088`, distributed under CC BY 4.0. The delivery cropped, trimmed, downmixed, resampled, and padded source utterances. Attribution should include AI4Bharat and the IndicVoices paper, the source dataset and license links, and a description of those changes if derived clips are redistributed. [Dataset card](https://huggingface.co/datasets/ai4bharat/IndicVoices) · [IndicVoices paper](https://aclanthology.org/2024.findings-acl.639/) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

The four inner ZIP files contained **4,070 WAVs from 1,773 speakers**. All were readable and each contained exactly 16,000 mono uncompressed PCM16 frames at 16 kHz. The four part manifests matched the shared metadata. The delivered splits held 2,858 train, 680 validation, and 532 test clips. The SHA-256 audit found one pair of identical PCM clips with different labels (`abhi` and `school`) from the same source row. Both were train clips requiring alignment and both were excluded.

The upstream candidate manifest packaged with the delivery contains 4,100 rows, including 25 marked rejected and 4,075 marked extracted. The shared metadata and archives contain 4,070 clips. The upstream README attributes the five additional omissions to a low-peak level check. The source waveforms of those omitted clips were unavailable for independent verification. An earlier research document described a larger candidate list of 4,924, before this extraction.

### Accepted experiment data

| Command | Hindi | Standalone delivered | Accepted | Speakers | Train | Validation | Test |
|---|---|---:|---:|---:|---:|---:|---:|
| haan | हाँ | 497 | 485 | 485 | 332 | 84 | 69 |
| nahin | नहीं | 495 | 494 | 455 | 337 | 85 | 72 |
| achha | अच्छा | 491 | 461 | 461 | 290 | 82 | 89 |
| kya | क्या | 254 | 248 | 189 | 185 | 44 | 19 |
| shuru | शुरू | 300 | 300 | 300 | 194 | 62 | 44 |
| dhanyavaad | धन्यवाद | 144 | 144 | 120 | 105 | 25 | 14 |
| band | बंद | 297 | 296 | 296 | 203 | 53 | 40 |
| ruko | रुको | 299 | 298 | 298 | 203 | 52 | 43 |
| namaste | नमस्ते | 298 | 292 | 292 | 204 | 50 | 38 |
| **Total** | | **3,075** | **3,018** | **1,578 unique** | **2,053** | **537** | **428** |

The original assignments survived filtering. Train, validation and test contain 1,062, 261 and 255 speakers, respectively, with zero overlap by speaker, source locator or decoded audio hash. All nine commands appear in each split. The validator derives source utterance identity from `(shard, row_group, row_index)` and records both original and canonicalized split names in the output manifests.

The audit found 3,111 standalone rows. The experiment excluded 1,052 rows from the full delivery. The reasons were 959 requiring alignment, 17 standalone `abhi`, 19 standalone unknown, 49 insufficient active speech under the configured energy gate, and 8 clipping. There was no dedicated silence class. None of the alignment-required WAVs were removed from the source archive or used in training or augmentation. `alignment_pending.csv` records their source references. Valid prepared WAVs are read in place with samples left unchanged. Energy checks can detect gross silence and clipping. They cannot verify the spoken word or its exact boundaries.

## Models and evaluation

The feature extractor uses 40 log-mel bins, a 25 ms Hann window, a 10 ms hop, and a 512-point FFT. Each one-second clip yields a `40 × 98` tensor. Logistic regression pools mean and standard deviation over time and fits the scaler on training clips. Validation macro F1 selects the regularization strength.

The CNN uses three convolution, batch normalization, ReLU, and max-pool blocks with 16, 32, and 64 channels, then global average pooling and a nine-class head. It has **23,993 trainable parameters**. Both CNNs use seed 42, training-only per-mel normalization, AdamW, batch size 64, initial learning rate 0.001, up to 50 epochs, and patience eight for validation macro F1. The second CNN adds gain shifts, zero-filled time shifts, and frequency and time masking on training clips. Background noise was disabled because the delivery has no suitable independent noise source.

Validation selected the CNN for optimization. INT8 calibration used seeded class-covering training samples. The export was reloaded and profiled for actual quantized convolution execution. Final clip test metrics use the same 428 examples for all models. CPU benchmarks use the same local Windows CPU, a single inference thread, batch size one, 20 warmups and 200 measured calls on validation clips. Model timing starts with log-mel input. End-to-end timing includes prepared WAV I/O, decoding, feature extraction and the classification decision.

<!-- measured-results -->

### Measured results

Validation selected the **unaugmented FP32 CNN** for INT8 quantization. Its held-out accuracy was **66.59%** and macro F1 was **64.41%** on 428 clips from 255 speakers. Logistic regression achieved the highest test accuracy at **68.69%**.

| Model | Test accuracy | Macro F1 | Weighted F1 | File | CPU median / p95 | WAV-to-label median / p95 | Training |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 68.69% | 64.84% | 70.36% | 6.1 KiB | 1.352 / 2.437 ms | 5.269 / 7.147 ms | 5.4 s |
| CNN FP32 | 66.59% | 64.41% | 67.68% | 101.3 KiB | 4.880 / 20.215 ms | 7.217 / 9.173 ms | 79.8 s |
| CNN FP32 with augmentation | 63.79% | 60.62% | 64.80% | 101.4 KiB | 4.182 / 7.823 ms | 8.605 / 12.186 ms | 650.0 s |
| CNN INT8 | 65.65% | 63.45% | 66.41% | 37.2 KiB | 1.090 / 2.820 ms | 4.044 / 7.598 ms | Shared FP32 run |

INT8 changed test accuracy by -0.93 pp and macro F1 by -0.96 pp. File size fell from 101.3 KiB to 37.2 KiB (63.27% smaller). Its measured median model latency was 1.090 ms, with a p95 of 2.820 ms.

INT8 had lower median model-only latency than FP32 in both benchmark runs. WAV-to-label timing varied across runs, and the median comparison reversed on the repeat. The timing table shows the initial benchmark. [Repeat benchmark](reports/indicvoices_closed_set/benchmark_repeat.json)

Training used the NVIDIA GeForce RTX 4050 Laptop GPU and inference timing used 13th Gen Intel(R) Core(TM) i5-13420H. [Consolidated report and error analysis](reports/indicvoices_closed_set/README.md)

<!-- end-measured-results -->

## Reproduce locally on Windows

The measured run used Python 3.13.5 and PyTorch 2.9.1 with the CUDA 12.8 wheel. The project supports CPU fallback. Use the official CPU wheel index for a CPU-only installation. Install `onnx` for the optional FP32 ONNX export used in the measured run. [Official PyTorch 2.9.1 installation commands](https://pytorch.org/get-started/previous-versions/#v291)

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
& $py -m pip install -r requirements.txt onnx
& $py -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
& $py -m pytest -q
```

Use the delivered outer ZIP. The adapter preserves the inner `clips/<speaker>/...` paths, retains each part's provenance files, and uses the shared `metadata.csv`. Reports, caches and checkpoints go into `--out`; `--extract-dir` selects where the merged dataset is extracted.

```powershell
$zip = ".\hindi_kws_dataset-20261211T104011Z-1-001.zip"
$cfg = ".\configs\indicvoices_closed_set.json"
$run = ".\outputs\indicvoices_closed_set"
& $py scripts/run_pipeline.py validate --data-root $zip --manifest metadata.csv --extract-dir .\data\indicvoices --config $cfg --out $run
& $py scripts/run_pipeline.py split --config $cfg --out $run
& $py scripts/run_pipeline.py pipeline --config $cfg --out $run --device cuda --resume --onnx
& $py scripts/run_pipeline.py predict --out $run --model int8 --wav ".\data\your_prepared_clip.wav" --already-processed
```

Set `--device auto` for automatic CUDA detection or `--device cpu` for CPU training. Omit `--already-processed` for a raw WAV that needs mono conversion, resampling, trimming and padding. Prediction returns the highest-scoring trained command. Use a separate run directory for a changed dataset or training protocol.

The FP32 ONNX export takes normalized log-mels of shape `[N, 1, 40, 98]` and returns logits. The selected FP32 model's JSON contains the normalization vectors and class order.

## Google Colab

Open [train_colab.ipynb](notebooks/train_colab.ipynb) through **File → Upload notebook**. Upload a project ZIP to Drive or fill in `PROJECT_REPO` and optionally `PROJECT_REF`. Put `hindi_kws_dataset-20261211T104011Z-1-001.zip` on Drive and set `DATASET_ZIP`. The notebook defaults to `configs/indicvoices_closed_set.json`, preserves the same splits and extracts all four parts into the runtime. Run all cells and keep the same `RUN_DIR` on Drive to resume. The notebook format and Python source were validated locally. The measured run used Windows, and any Colab CPU timings should be reported separately.

## Outputs and limitations

Full artifacts live under `outputs/indicvoices_closed_set/`. Audit and training files include `delivery_audit.json`, `coverage.json`, `accepted_manifest.csv`, `alignment_pending.csv`, `rejections.csv`, `split_report.json`, `splits/`, `run_config.json`, `environment.json`, `checkpoints/`, `models/`, and `evaluation/`. The tracked experiment report includes lightweight aggregate results and selected plots. Dataset audio, manifests with speaker IDs, feature caches, and model artifacts stay local.

Open-set unknown and silence detection, continuous keyword spotting, and false accepts per hour require independent evaluation recordings. The experiment records false accepts per hour as `not_measured`. Collect 300–500 genuine non-command clips and 300–500 quiet or room-tone clips across varied speakers, sessions, devices and conditions. Reserve at least five hours of audited continuous non-command speech from separate speakers and recording sessions for an initial false-accept test. Keep its source recordings separate from training and validation. To recover `abhi`, align and review the retained crops against their original full utterances, verify the complete word and boundaries, deduplicate, and require at least 100 accepted clips across five speakers before expanding the command set.
