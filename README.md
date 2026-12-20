# LLM Dialog Series (09 LLM對話系列)

A unified training + demo toolkit that ties together the Chinese-dialogue experiments in
[`llm-experiments`](https://github.com/Elainedu/llm-experiments). It compares the **same BLOOM-family
base model at three training stages** in one Gradio app.

| Mode | Description | Base model |
|---|---|---|
| `pretrained` | Original pretrained model, no fine-tuning | `YeungNLP/bloomz-396m-zh` |
| `sft` | Full-parameter SFT on 50K BELLE dialog samples | `Langboat/bloom-389m-zh` |
| `qlora` | QLoRA (4-bit NF4 + LoRA) on 100K samples, merged model | `YeungNLP/bloomz-396m-zh` |
| `qlora_adapter` | Same as above but loads the LoRA adapter instead of the merged weights | — |

## Files

| File | Purpose |
|---|---|
| `train_sft.py` | Full SFT (`--epochs`, `--output-dir`, `--preflight` to only validate data/model) |
| `train_qlora.py` | QLoRA training (`--lora-r`, `--lora-alpha`, `--merge-after-train`, `--preflight`) |
| `merge_lora.py` | Merge a LoRA adapter back into the base model |
| `demo.py` | Gradio chat demo with streaming, `--mode {pretrained,sft,qlora,qlora_adapter}` |
| `run_train_sft.bat`, `run_train_qlora.bat`, `run_demo.bat` | Windows one-click wrappers |

## Quick start

```bash
pip install -r requirements.txt

# 1) sanity-check data + model without training
python train_sft.py --preflight

# 2) train
python train_sft.py --epochs 3 --output-dir models/sft
python train_qlora.py --merge-after-train      # adapter -> models/qlora-adapter, merged -> models/qlora-merged

# 3) chat
python demo.py --mode sft
python demo.py --mode qlora --port 7861
```

## Not included

Datasets (`train_dataset_*`) and trained weights (`models/`) are large and are excluded via `.gitignore`.
Build the dataset with the notebooks in `llm-experiments/01-dialog-finetuning-50k` and
`04-qlora-dialog-100k`, or point `--dataset-root` to your own BELLE-format data.

## Tech stack

PyTorch · Transformers · PEFT · bitsandbytes · Datasets · Gradio
