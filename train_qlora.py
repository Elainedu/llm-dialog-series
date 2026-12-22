"""
QLoRA 微調（參數高效微調）

使用 4-bit NF4 量化 + LoRA adapter 微調 BLOOMZ-396M-ZH。
訓練資料來源：04進階-QLoRA微調100k/train_dataset_belle_100k_YeungNLP

用法:
    python train_qlora.py
    python train_qlora.py --epochs 1 --adapter-out models/qlora-adapter
    python train_qlora.py --merge-after-train   # 訓練後自動 merge adapter
    python train_qlora.py --preflight           # 只做檢查不訓練
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import List, Optional

import datasets
import torch
import transformers
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    Trainer,
    TrainingArguments,
)

DATASET_CANDIDATES = (
    "../04進階-QLoRA微調100k/train_dataset_belle_100k_YeungNLP",
    "train_dataset_belle_100k_YeungNLP",
    "train_dataset",
)


def resolve_dataset(dataset_root: Optional[str]) -> Path:
    if dataset_root:
        root = Path(dataset_root)
        if root.exists():
            return root
        raise FileNotFoundError(f"Dataset not found: {dataset_root}")
    for c in DATASET_CANDIDATES:
        root = Path(c)
        if (root / "data_train").exists():
            return root
    raise FileNotFoundError(f"找不到訓練資料，確認路徑之一存在：{DATASET_CANDIDATES}")


def load_datasets(root: Path):
    train = datasets.load_from_disk(str(root / "data_train"))
    val   = datasets.load_from_disk(str(root / "data_val"))
    return train, val


def ensure_labels(ds):
    if "labels" not in ds.column_names:
        ds = ds.map(lambda row: {"labels": row["input_ids"]})
    return ds


def find_lora_targets(model) -> List[str]:
    linear_types = [torch.nn.Linear]
    try:
        import bitsandbytes as bnb
        for name in ("Linear4bit", "Linear8bitLt"):
            cls = getattr(bnb.nn, name, None)
            if cls:
                linear_types.append(cls)
    except Exception:
        pass
    names = set()
    for name, module in model.named_modules():
        if isinstance(module, tuple(linear_types)):
            names.add(name.split(".")[-1])
    names.discard("lm_head")
    return sorted(names)


def parse_args():
    parser = argparse.ArgumentParser(description="QLoRA 微調")
    parser.add_argument("--base-model",    type=str, default="YeungNLP/bloomz-396m-zh")
    parser.add_argument("--dataset-root",  type=str, default=None)
    parser.add_argument("--output-dir",    type=str, default="models/qlora-checkpoints")
    parser.add_argument("--adapter-out",   type=str, default="models/qlora-adapter")
    parser.add_argument("--merged-out",    type=str, default="models/qlora-merged")
    parser.add_argument("--epochs",        type=int,   default=1)
    parser.add_argument("--micro-batch",   type=int,   default=4)
    parser.add_argument("--batch-size",    type=int,   default=16)
    parser.add_argument("--lr",            type=float, default=5e-5)  # 本腳本預設；llm-experiments/04 原始實驗用 2e-4
    parser.add_argument("--warmup-steps",  type=int,   default=100)
    parser.add_argument("--save-steps",    type=int,   default=500)
    parser.add_argument("--logging-steps", type=int,   default=20)
    parser.add_argument("--lora-r",        type=int,   default=8)    # 本腳本預設；原始實驗用 r=64
    parser.add_argument("--lora-alpha",    type=int,   default=32)   # 本腳本預設；原始實驗用 alpha=16（--target-modules auto = 全部線性層）
    parser.add_argument("--lora-dropout",  type=float, default=0.05)
    parser.add_argument("--target-modules", type=str,  default="query_key_value",
                        help="逗號分隔的 LoRA 目標層，預設 query_key_value（BLOOM 架構）")
    parser.add_argument("--disable-4bit",  action="store_true")
    parser.add_argument("--max-train",     type=int, default=None)
    parser.add_argument("--merge-after-train", action="store_true")
    parser.add_argument("--preflight",     action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    dataset_root = resolve_dataset(args.dataset_root)
    print(f"[INFO] 資料集：{dataset_root}")

    tok = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True, use_fast=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"

    train_data, val_data = load_datasets(dataset_root)
    train_data = ensure_labels(train_data)
    val_data   = ensure_labels(val_data)

    if args.max_train:
        train_data = train_data.select(range(min(args.max_train, len(train_data))))

    print(f"[INFO] 訓練：{len(train_data)} 筆，驗證：{len(val_data)} 筆")

    if args.preflight:
        print("[OK] Preflight 通過，未開始訓練（移除 --preflight 正式訓練）")
        return

    cuda = torch.cuda.is_available()
    base_kw = {"trust_remote_code": True, "torch_dtype": torch.float16 if cuda else torch.float32}
    if cuda:
        base_kw["device_map"] = "auto"
    else:
        base_kw["low_cpu_mem_usage"] = True

    if not args.disable_4bit and cuda:
        print("[INFO] 4-bit NF4 QLoRA 量化載入...")
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        model = AutoModelForCausalLM.from_pretrained(args.base_model, quantization_config=quant, **base_kw)
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.base_model, **base_kw)
        model.gradient_checkpointing_enable()

    if args.target_modules.strip().lower() == "auto":
        target_modules = find_lora_targets(model)
    else:
        target_modules = [m.strip() for m in args.target_modules.split(",") if m.strip()]
    print(f"[INFO] LoRA targets：{target_modules}")

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )
    model = get_peft_model(model, peft_config)
    model.config.use_cache = False
    model.print_trainable_parameters()

    grad_accum = max(1, args.batch_size // args.micro_batch)
    fp16 = cuda
    print(f"[INFO] 有效 batch：{args.micro_batch * grad_accum}，grad_accum：{grad_accum}")

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.micro_batch,
        per_device_eval_batch_size=args.micro_batch,
        gradient_accumulation_steps=grad_accum,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        evaluation_strategy="steps",
        eval_steps=args.save_steps,
        logging_steps=args.logging_steps,
        save_total_limit=2,
        fp16=fp16,
        report_to="none",
        remove_unused_columns=False,
        optim="adamw_torch",
    )

    collator = transformers.DataCollatorForSeq2Seq(
        tokenizer=tok, return_tensors="pt", padding=True,
        pad_to_multiple_of=8 if fp16 else None,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_data,
        eval_dataset=val_data,
        data_collator=collator,
    )

    print("[START] 訓練開始...")
    trainer.train()
    print("[OK] 訓練完成")

    adapter_out = Path(args.adapter_out)
    adapter_out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(adapter_out))
    tok.save_pretrained(str(adapter_out))
    print(f"[SAVE] Adapter 儲存至：{adapter_out}")

    if args.merge_after_train:
        from merge_lora import merge_lora_weights
        merge_lora_weights(args.base_model, str(adapter_out), args.merged_out)


if __name__ == "__main__":
    main()
