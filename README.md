# LLM Dialog Series (09 LLM對話系列)

A unified training + demo toolkit that ties together the Chinese-dialogue experiments in
[`llm-experiments`](https://github.com/Elainedu/llm-experiments). It lets you chat with **BLOOM-family
models trained in different ways** (pretrained / full SFT / QLoRA) through the same Gradio interface.
One mode is loaded per launch (`--mode`); to compare side by side, start several instances on different `--port`s.

| Mode | Description | Base model |
|---|---|---|
| `pretrained` | Original pretrained model, no fine-tuning | `YeungNLP/bloomz-396m-zh` |
| `sft` | Full-parameter SFT on 50K BELLE dialog samples, 2 epochs | `Langboat/bloom-389m-zh` |
| `sft2` | Same as `sft`, 5 + 5 epochs (two-stage continued SFT) | `Langboat/bloom-389m-zh` |
| `qlora` | QLoRA (4-bit NF4 + LoRA) on 100K samples, merged model | `YeungNLP/bloomz-396m-zh` |
| `qlora_adapter` | Same as above but loads base + LoRA adapter instead of the merged weights | `YeungNLP/bloomz-396m-zh` |

The demo keeps the last 6 turns of conversation as context, streams replies token by token, and flags obviously low-quality replies.

## Files

| File | Purpose |
|---|---|
| `train_sft.py` | Full SFT (`--epochs`, `--output-dir`, `--preflight` to only validate data/model) |
| `train_qlora.py` | QLoRA training (`--lora-r`, `--lora-alpha`, `--merge-after-train`, `--preflight`) |
| `merge_lora.py` | Merge a LoRA adapter back into the base model |
| `demo.py` | Gradio chat demo with streaming, `--mode {pretrained,sft,sft2,qlora,qlora_adapter}`, `--model` to override the weights path |
| `run_train_sft.bat`, `run_train_qlora.bat`, `run_demo.bat` | Windows one-click wrappers |

## Quick start

```bash
pip install -r requirements.txt

# 1) sanity-check data + model without training
python train_sft.py --preflight

# 2) train
python train_sft.py --epochs 3 --output-dir models/sft
python train_qlora.py --merge-after-train      # adapter -> models/qlora-adapter, merged -> models/qlora-merged

# 3) chat with the models you just trained
python demo.py --mode sft   --model models/sft
python demo.py --mode qlora --model models/qlora-merged --port 7861
python demo.py --mode qlora_adapter --model models/qlora-adapter --port 7862
```

Without `--model`, `demo.py` falls back to the checkpoint folders of the original experiments
(`../04…`, `../05…`, `../07…`), so pass `--model` when using weights produced by the scripts above.

**QLoRA defaults:** `train_qlora.py` defaults to r=8, alpha=32, lr 5e-5 on `query_key_value`.
The original experiment in `llm-experiments/04` used r=64, alpha=16, lr 2e-4 on all linear layers —
reproduce it with `--lora-r 64 --lora-alpha 16 --lr 2e-4 --target-modules auto`.

## Not included

Datasets (`train_dataset_*`) and trained weights (`models/`) are large and are excluded via `.gitignore`.
Build the dataset with the notebooks in `llm-experiments/01-dialog-finetuning-50k` and
`04-qlora-dialog-100k`, or point `--dataset-root` to your own BELLE-format data.

## Tech stack

PyTorch · Transformers · PEFT · bitsandbytes · Datasets · Gradio
