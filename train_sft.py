"""
全量 SFT 微調（Supervised Fine-Tuning）

使用 BELLE 格式對話資料對 BLOOM-389M-ZH 進行全量微調。
訓練資料來源：08進階-對話微調50k/train_dataset_belle_dialog_50k

用法:
    python train_sft.py
    python train_sft.py --epochs 3 --output-dir models/sft-3epochs
    python train_sft.py --preflight          # 只做資料/模型檢查，不實際訓練
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Optional

import datasets
import torch
import transformers
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)

DATASET_CANDIDATES = (
    "../08進階-對話微調50k/train_dataset_belle_dialog_50k",
    "train_dataset_belle_dialog_50k",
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


def parse_args():
    parser = argparse.ArgumentParser(description="全量 SFT 微調")
    parser.add_argument("--base-model",    type=str, default="Langboat/bloom-389m-zh")
    parser.add_argument("--dataset-root",  type=str, default=None)
    parser.add_argument("--output-dir",    type=str, default="models/sft")
    parser.add_argument("--epochs",        type=int, default=3)
    parser.add_argument("--batch-size",    type=int, default=4)
    parser.add_argument("--grad-accum",    type=int, default=4)
    parser.add_argument("--lr",            type=float, default=2e-5)
    parser.add_argument("--warmup-steps",  type=int, default=100)
    parser.add_argument("--save-steps",    type=int, default=500)
    parser.add_argument("--logging-steps", type=int, default=20)
    parser.add_argument("--max-train",     type=int, default=None, help="限制訓練樣本數（debug 用）")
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
    kw = {"trust_remote_code": True, "torch_dtype": torch.float16 if cuda else torch.float32}
    if cuda:
        kw["device_map"] = "auto"
    else:
        kw["low_cpu_mem_usage"] = True

    print(f"[LOAD] {args.base_model}")
    model = AutoModelForCausalLM.from_pretrained(args.base_model, **kw)

    effective_batch = args.batch_size * args.grad_accum
    total_steps = math.ceil(len(train_data) / args.batch_size) * args.epochs
    print(f"[INFO] 有效 batch size：{effective_batch}，預估 steps：{total_steps // args.grad_accum}")

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        overwrite_output_dir=True,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_steps=args.warmup_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        evaluation_strategy="steps",
        eval_steps=args.save_steps,
        logging_steps=args.logging_steps,
        save_total_limit=2,
        fp16=cuda,
        report_to="none",
        remove_unused_columns=False,
        optim="adamw_torch",
    )

    collator = transformers.DataCollatorForSeq2Seq(
        tokenizer=tok,
        return_tensors="pt",
        padding=True,
        pad_to_multiple_of=8 if cuda else None,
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

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    tok.save_pretrained(str(out))
    print(f"[SAVE] 模型儲存至：{out}")


if __name__ == "__main__":
    main()
