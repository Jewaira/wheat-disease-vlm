# Wheat Disease Diagnosis with a Fine-Tuned Vision-Language Model

**Photograph a wheat leaf and get a diagnosis, an explanation and treatment advice.** Qwen2.5-VL-3B-Instruct is fine-tuned with QLoRA on 10,509 labelled wheat images covering 6 conditions and 3 co-infections. The model is served through a FastAPI API that returns a structured 4-part report.

[![CI](https://github.com/Jewaira/wheat-disease-vlm/actions/workflows/ci.yml/badge.svg)](https://github.com/Jewaira/wheat-disease-vlm/actions/workflows/ci.yml)
![Model](https://img.shields.io/badge/Qwen2.5--VL-3B-blue)
![Method](https://img.shields.io/badge/QLoRA-r%3D32%2C%204--bit-green)
![API](https://img.shields.io/badge/FastAPI-0.115-009688)

## Why

Wheat rusts and mildews can destroy a large part of a field within weeks, and early treatment depends on telling them apart: yellow rust, brown rust and stem rust need different responses. Agronomists aren't always available in the field. A vision-language model can do more than a plain image classifier: it can say **what** it sees, **why** it reached that diagnosis and **what to do next**, in language a farmer can act on.

## What it does

```
leaf photo ──► Qwen2.5-VL-3B + LoRA adapter ──► [Answer]          Brown rust + Yellow rust
                                                [Classification]  Puccinia triticina + P. striiformis
                                                [Reasoning]       visual symptoms supporting the diagnosis
                                                [Recommendations] fungicide, field management, monitoring
```

| | |
|---|---|
| **Classes (9)** | Healthy, Brown rust, Yellow rust, Stem rust, Powdery mildew, Leaf blight, Brown + Yellow rust, Yellow rust + Powdery mildew, Brown + Yellow rust + Powdery mildew |
| **Base model** | `Qwen/Qwen2.5-VL-3B-Instruct` |
| **Fine-tuning** | LoRA (rank 32, alpha 64, dropout 0.05, all linear layers) on a 4-bit quantised base, via LLaMA-Factory |
| **Serving** | FastAPI (`POST /diagnose`, `GET /health`, `GET /classes`); local GPU, or a remote Colab endpoint |

## Data

10,509 wheat images (source: Bharani Research), converted by [`data/build_full_dataset.py`](data/build_full_dataset.py) into chat-format SFT records (system prompt, image + question, 4-part answer), with a 90/10 train/validation split.

| Class | Images | | Class | Images |
|---|---|---|---|---|
| Healthy | 1,500 | | Leaf blight | 1,496 |
| Brown rust | 1,500 | | Brown + Yellow rust | 711 |
| Yellow rust | 1,500 | | Brown + Yellow rust + Powdery mildew | 475 |
| Stem rust | 1,500 | | Yellow rust + Powdery mildew | 327 |
| Powdery mildew | 1,500 | | **Total** | **10,509** |

The validation set (1,051 images) is held out from training.

## Training

Configuration: [`training/train_qwen25vl_lora.yaml`](training/train_qwen25vl_lora.yaml) and [`training/Qwen25VL_FullTrain.ipynb`](training/Qwen25VL_FullTrain.ipynb). Images are capped at 262,144 pixels.

From the final run's logs ([`results/trainer_state.json`](results/trainer_state.json)):

| | |
|---|---|
| Hardware and time | single NVIDIA Blackwell GPU, 13.5 hours |
| Schedule | 5 epochs, 250 optimizer steps (per-device batch 24, about 190 images per step), cosine LR with peak 1e-4 |
| Training loss | 2.26 at the first log, under 0.01 by the end of epoch 1, 0.003 at the end |

![Training loss](results/training_loss.png)

**Reading the loss honestly:** every training answer for a given class uses the same fixed reasoning and recommendation text. A near-zero loss therefore shows the model has learned the output format and the per-class text. It does **not** show the diagnosis is accurate. Accuracy has to be measured on held-out images, which is what the evaluation below does.

## Evaluation

[`evaluation/Qwen25VL_Evaluate.ipynb`](evaluation/Qwen25VL_Evaluate.ipynb) runs the fine-tuned model on all 1,051 held-out validation images:

- It uses exactly the prompt and image size used in training.
- It scores all **9 classes**. A co-infection only counts as correct if every disease is named, and Jaccard overlap is reported as partial credit.
- Every image goes through the model, with no rule-based shortcuts, and answers that can't be parsed count as **wrong**.
- It compares against a **zero-shot baseline**: the same model with the LoRA adapter disabled, on a stratified 180-image subset.
- It outputs per-class precision, recall and F1, a 9×9 confusion matrix, and a sample of full answers for checking the reasoning text.

The answer parser is unit-tested in CI ([`evaluation/test_eval_core.py`](evaluation/test_eval_core.py)) and maps all 1,051 ground-truth labels correctly.

### Accuracy

Measured on the 1,051 held-out validation images (164 to 31 per class). The zero-shot base model (the same model with the adapter turned off) is scored on a 180-image subset, 20 per class.

| Metric | Fine-tuned (LoRA) | Zero-shot base |
|---|---|---|
| Accuracy, all 9 classes | *being measured* | *being measured* |
| Macro F1 | *being measured* | *being measured* |
| Single-disease accuracy | *being measured* | *being measured* |
| Co-infection exact match | *being measured* | *being measured* |
| Healthy vs diseased | *being measured* | *being measured* |

These numbers will be filled in from the `RESULTS.md` file that the evaluation notebook writes. No accuracy is claimed until it has been measured. Per-class precision, recall and F1 and the 9×9 confusion matrix will also go in `results/`.

## Run the API

```bash
pip install -r requirements.txt
export ADAPTER_PATH=/path/to/lora_adapter       # folder containing adapter_config.json
cd app && uvicorn app:app --host 0.0.0.0 --port 8000
```

```bash
curl -F "file=@leaf.jpg" http://localhost:8000/diagnose
```

A GPU with about 8 GB of memory is enough for the 4-bit model. Set `INFERENCE_MODE=colab` and `COLAB_API_URL` to send images to a model hosted on a Colab GPU instead. The adapter weights (240 MB) are not stored in this repository.

## Repository structure

```
app/          FastAPI service: model loading, prompts, output parsing, annotated images
data/         dataset builder (raw folders -> SFT jsonl) and class counts
training/     LLaMA-Factory config and the Colab training notebook
evaluation/   evaluation notebook, answer parser + metrics, and their tests
results/      training logs and loss curve (measured results will be added here)
```

## Limitations and next steps

- **Template reasoning.** The reasoning and recommendations were trained from one fixed text per class, so they describe the class, not the specific leaf. The next step is image-specific annotations (lesion location, severity) so the explanation reflects what is actually visible.
- **Hallucinated details.** Generated text can include wrong specifics. The evaluation notebook saves full answers so they can be reviewed.
- **Single data source.** All images come from one dataset. Field photos with different lighting, backgrounds and cameras are needed to test robustness.
