"""
將 LoRA adapter 合併回 base model

用法:
    python merge_lora.py
    python merge_lora.py --adapter-path models/qlora-adapter --output-path models/qlora-merged
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def merge_lora_weights(base_model: str, adapter_path: str, output_path: str) -> None:
    if not Path(adapter_path).exists():
        raise FileNotFoundError(f"Adapter 不存在：{adapter_path}")

    cuda = torch.cuda.is_available()
    kw = {
        "trust_remote_code": True,
        "torch_dtype": torch.float16 if cuda else torch.float32,
    }
    if cuda:
        kw["device_map"] = "auto"
    else:
        kw["low_cpu_mem_usage"] = True

    print(f"[LOAD] base model: {base_model}")
    base = AutoModelForCausalLM.from_pretrained(base_model, **kw)

    print(f"[LOAD] adapter: {adapter_path}")
    model = PeftModel.from_pretrained(base, adapter_path)

    print("[MERGE] 合併中...")
    merged = model.merge_and_unload()

    out = Path(output_path)
    out.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(out))

    tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True, use_fast=True)
    tok.save_pretrained(str(out))
    print(f"[OK] 合併完成，儲存至：{out}")


def main():
    parser = argparse.ArgumentParser(description="Merge LoRA adapter into base model")
    parser.add_argument("--base-model",    type=str, default="YeungNLP/bloomz-396m-zh")
    parser.add_argument("--adapter-path",  type=str, default="models/qlora-adapter")
    parser.add_argument("--output-path",   type=str, default="models/qlora-merged")
    args = parser.parse_args()
    merge_lora_weights(args.base_model, args.adapter_path, args.output_path)


if __name__ == "__main__":
    main()
