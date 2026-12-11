# Hindi command classification experiment

This experiment compares utterance-level classification of nine Hindi commands on speaker-disjoint IndicVoices splits. The work covers archive integration, automated audio acceptance, reproducible training, error analysis, and CPU deployment measurements.

Validation selected the **unaugmented FP32 CNN** for INT8 quantization. Its held-out accuracy was **66.59%** and macro F1 was **64.41%** on 428 clips from 255 speakers. Logistic regression achieved the highest test accuracy at **68.69%**.

## Dataset acceptance

The delivery contains Hindi speech derived from AI4Bharat IndicVoices, revision `c96f9088`. It is distributed under CC BY 4.0. The clips were cropped, downmixed, resampled and padded upstream. [Dataset card](https://huggingface.co/datasets/ai4bharat/IndicVoices) · [IndicVoices paper](https://aclanthology.org/2024.findings-acl.639/) · [License](https://creativecommons.org/licenses/by/4.0/)

The delivery contained 4,070 one-second PCM16 WAV files from 1,773 speakers. The audit matched each WAV to metadata and found one identical PCM pair from the same source row in train. Both clips required alignment and were excluded. The upstream candidate manifest marks 4,075 rows as extracted. The audit identifies the five marked rows without matching delivered WAVs.

3,018 clips from 1,578 speakers passed the experiment gates. The 1,052 excluded rows comprised 959 requiring alignment, 17 standalone abhi, 19 standalone unknown, 49 with insufficient active speech, and 8 with clipping. The split audit found zero cross-split overlaps by speaker, source locator or decoded audio identity. All three splits contained all nine commands and no accepted split assignments changed. The largest accepted per-command contribution from one speaker was 5 clips.

| Split | Clips | Speakers |
|---|---:|---:|
| Train | 2,053 | 1,062 |
| Validation | 537 | 261 |
| Test | 428 | 255 |

## Held-out results

| Model | Test accuracy | Macro F1 | Weighted F1 | File | CPU median / p95 | WAV-to-label median / p95 | Training |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic regression | 68.69% | 64.84% | 70.36% | 6.1 KiB | 1.352 / 2.437 ms | 5.269 / 7.147 ms | 5.4 s |
| CNN FP32 | 66.59% | 64.41% | 67.68% | 101.3 KiB | 4.880 / 20.215 ms | 7.217 / 9.173 ms | 79.8 s |
| CNN FP32 with augmentation | 63.79% | 60.62% | 64.80% | 101.4 KiB | 4.182 / 7.823 ms | 8.605 / 12.186 ms | 650.0 s |
| CNN INT8 | 65.65% | 63.45% | 66.41% | 37.2 KiB | 1.090 / 2.820 ms | 4.044 / 7.598 ms | Shared FP32 run |

Both CNNs have 23,993 trainable parameters. Logistic regression chose C=1.0 at validation macro F1 68.16%. The unaugmented CNN selected epoch 45 of 50 at validation macro F1 66.88%. The augmented CNN selected epoch 43 of 50 at 63.61%. Both used seed 42, AdamW, a batch size of 64 and an initial learning rate of 0.001. Augmentation used gain, zero-filled time shifts and spectrogram masking. Background noise was disabled because the delivery had no suitable noise source.

## Error analysis

At the selected checkpoint, train accuracy on original clips was 76.13% and validation accuracy was 70.20%. The lowest recalls on validation were dhanyavaad 24.00% on 25 clips, achha 64.63% on 82 clips. The validation counts give context for the corresponding held-out recall estimates.

Augmentation changed validation macro F1 by -3.27 pp and held-out macro F1 by -3.78 pp. On the same test clips it corrected 20 unaugmented errors and introduced 32 new ones.

- **Logistic regression** most often confused achha → namaste (11), haan → kya (11), shuru → ruko (9). Its three lowest recalls were dhanyavaad 57.14% of 14 clips, kya 63.16% of 19 clips, namaste 63.16% of 38 clips.
- **CNN FP32** most often confused achha → haan (14), haan → kya (14), achha → namaste (12). Its three lowest recalls were namaste 55.26% of 38 clips, dhanyavaad 57.14% of 14 clips, achha 58.43% of 89 clips.
- **CNN FP32 with augmentation** most often confused haan → kya (17), namaste → achha (10), achha → kya (9). Its three lowest recalls were namaste 47.37% of 38 clips, dhanyavaad 50.00% of 14 clips, haan 57.97% of 69 clips.
- **CNN INT8** most often confused achha → haan (16), achha → namaste (15), haan → kya (11). Its three lowest recalls were achha 52.81% of 89 clips, namaste 55.26% of 38 clips, kya 57.89% of 19 clips.

Test support ranged from 14 to 89 clips per command. Recall for the sparsest commands is sensitive to a handful of examples. The selected FP32 model's observed audio-flag error counts were 142/427 for ok, 1/1 for peaks_at_full_scale. The flags describe upstream peak behavior. These counts do not identify the causes of model errors.

## Optimization and runtime

Training times include model fitting and validation progress measurement. Audio intake, feature-cache generation and final reporting run separately.

INT8 changed test accuracy by -0.93 pp and macro F1 by -0.96 pp. File size fell from 101.3 KiB to 37.2 KiB (63.27% smaller). Its measured median model latency was 1.090 ms, with a p95 of 2.820 ms. The INT8 export changed 25 of the 428 held-out argmax predictions.

Calibration used 256 training clips on the onednn backend. Profiler counts after reloading the INT8 export were quantized::conv2d_relu × 3, quantized::linear × 1. FP32 TorchScript, INT8 TorchScript, and ONNX were executed successfully in post-run checks.

Training used an NVIDIA GeForce RTX 4050 Laptop GPU with 6,140 MiB visible to PyTorch on driver 610.91. CPU timings were measured on a 13th Gen Intel Core i5-13420H. Python 3.13.5, PyTorch 2.9.1+cu128, CUDA runtime 12.8, NumPy 2.5.5, SciPy 1.18.1, and scikit-learn 1.10.0 were recorded. The benchmark used batch size 1, a single inference thread, 20 warmups and 200 recorded invocations per path. The end-to-end timing includes prepared WAV I/O and feature extraction.

On an independent repeat with the same settings and validation inputs, median model-only latency was 6.207 ms for FP32 and 2.318 ms for INT8. The WAV-to-label medians were 10.765 ms for FP32 and 16.996 ms for INT8, reversing the ordering from the initial run. Model-only and WAV-to-label timings are sampled separately. The measured model-only improvement held across both runs, while WAV-to-label performance varied substantially. [Repeat timing JSON](benchmark_repeat.json)

## Scope and reproducibility

This is a nine-class closed-set test on isolated clips. False accepts per hour are unmeasured. An independent negative speech corpus and representative unknown and silence samples are required for an open-set evaluation. The audio-quality gates cannot confirm word identity.

The accepted manifest and the three split CSVs were reproduced byte for byte from a clean run. The local automated suite passed 7 tests, including the multipart fixture, grouped split audit, checkpoint resume, quantized execution and ONNX parity. The notebook was validated locally at the format and Python syntax level.

## Files

- [Comparison CSV](comparison.csv) and [per-class metrics](per_class.csv).
- [Error analysis JSON](error_analysis.json).
- [Unaugmented training curves](training_curves.png) and [augmented training curves](training_curves_aug.png).
- [Validation-selected model confusion matrix](cnn_confusion.png) and [INT8 confusion matrix](int8_confusion.png).
- [Setup, attribution and reproduction commands](../../README.md).
