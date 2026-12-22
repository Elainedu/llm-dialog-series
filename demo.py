"""
LLM 對話系列統一展示 Demo

以同一介面測試 BLOOM 系列模型在不同訓練方式下的對話能力（每次啟動載入一種模式）：
  pretrained     — 原始預訓練模型（YeungNLP/bloomz-396m-zh，無微調）
  sft            — 全量 SFT 微調 50k（Langboat/bloom-389m-zh，2 epochs）
  sft2           — 全量 SFT 微調 50k（Langboat/bloom-389m-zh，5+5 epochs）
  qlora          — QLoRA 微調 100k，merged model（YeungNLP/bloomz-396m-zh）
  qlora_adapter  — 同上，改為 base + LoRA adapter 載入

用法:
    python demo.py
    python demo.py --mode sft
    python demo.py --mode qlora --port 7861
    python demo.py --mode qlora_adapter  # 使用 adapter 而非 merged
"""

from __future__ import annotations

import argparse
import os
import re
from pathlib import Path
from threading import Thread
from typing import Iterator, List, Optional

import gradio as gr
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    StoppingCriteria,
    StoppingCriteriaList,
    TextIteratorStreamer,
)

try:
    from peft import PeftModel
    PEFT_AVAILABLE = True
except ImportError:
    PEFT_AVAILABLE = False

try:
    from opencc import OpenCC
    T2S = OpenCC("t2s")
    S2T = OpenCC("s2tw")
except Exception:
    T2S = None
    S2T = None

# ── 預設模型路徑（相對於本腳本位置）────────────────────────────────────────
_HERE = Path(__file__).resolve().parent

DEFAULT_PATHS = {
    "pretrained":    str(_HERE / "../07進階-預訓練模型-Gradio展示"),
    "sft":           str(_HERE / "../05進階-多輪對話實驗-Gradio/my-pretrained-2epochs"),
    "sft2":          str(_HERE / "../05進階-多輪對話實驗-Gradio/my-pretrained-5+5epochs-Langboat-zh-cn"),
    "qlora":         str(_HERE / "../04進階-QLoRA微調100k/my-lora-merged-model-steps640-YeungNLP"),
    "qlora_adapter": str(_HERE / "../04進階-QLoRA微調100k/my-lora-model-1epoch-YeungNLP"),
}

BASE_MODEL_FOR_ADAPTER = "YeungNLP/bloomz-396m-zh"

STOP_STRINGS = ("\nHuman:", "\nAssistant:", "<Human>:", "<Assistant>:")
LOW_QUALITY = ("yes, i am a computer program", "what is your task", "???")

MODE_LABELS = {
    "pretrained":    "預訓練（未微調）",
    "sft":           "全量 SFT 微調 50k — Langboat 2epochs",
    "sft2":          "全量 SFT 微調 50k — Langboat 5+5epochs",
    "qlora":         "QLoRA 微調 100k（merged）",
    "qlora_adapter": "QLoRA 微調 100k（adapter）",
}


class StopOnTokens(StoppingCriteria):
    def __init__(self, eos_id: int):
        self.eos_id = eos_id

    def __call__(self, input_ids: torch.LongTensor, scores, **kwargs) -> bool:
        return input_ids[0][-1] == self.eos_id


def to_simp(text: str) -> str:
    return T2S.convert(text) if T2S else text

def to_trad(text: str) -> str:
    return S2T.convert(text) if S2T else text


def load_model(mode: str, model_path: Optional[str], base_model: str):
    path = model_path or DEFAULT_PATHS.get(mode, "")
    if not Path(path).exists():
        raise FileNotFoundError(f"找不到模型：{path}")

    cuda = torch.cuda.is_available()
    dtype = torch.float16 if cuda else torch.float32
    kw = {"torch_dtype": dtype, "trust_remote_code": True}
    if cuda:
        kw["device_map"] = "auto"
    else:
        kw["low_cpu_mem_usage"] = True

    if mode == "qlora_adapter":
        if not PEFT_AVAILABLE:
            raise ImportError("請安裝 peft：pip install peft")
        print(f"[LOAD] base model: {base_model}")
        tok = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True, use_fast=True)
        base = AutoModelForCausalLM.from_pretrained(base_model, **kw)
        print(f"[LOAD] adapter: {path}")
        model = PeftModel.from_pretrained(base, path)
    else:
        print(f"[LOAD] {MODE_LABELS[mode]}: {path}")
        tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True, use_fast=True)
        model = AutoModelForCausalLM.from_pretrained(path, **kw)

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model.eval()
    print("[OK] 模型載入完成")
    return model, tok


def build_prompt(history: List[dict], message: str) -> str:
    chunks = []
    for msg in history[-12:]:  # 最多 6 輪
        role, content = msg["role"], to_simp(str(msg["content"]))
        if role == "user":
            chunks.append(f"Human: \n{content}\n\nAssistant: \n")
        elif role == "assistant":
            chunks.append(content)
    chunks.append(f"Human: \n{to_simp(message)}\n\nAssistant: \n")
    return "".join(chunks)


def clean_output(text: str) -> str:
    text = text.replace("\x00", "")
    for marker in STOP_STRINGS:
        idx = text.find(marker)
        if idx >= 0:
            text = text[:idx]
    text = text.strip()
    for prefix in ("Assistant: \n", "Assistant:\n", "Assistant: ", "Assistant:"):
        if text.startswith(prefix):
            text = text[len(prefix):].strip()
            break
    return text


def is_low_quality(question: str, answer: str) -> bool:
    a = answer.strip()
    if len(a) < 8:
        return True
    low = a.lower()
    if any(p in low for p in LOW_QUALITY):
        return True
    q_cjk = len(re.findall(r"[一-鿿]", question)) / max(len(question), 1)
    a_cjk = len(re.findall(r"[一-鿿]", answer)) / max(len(answer), 1)
    if q_cjk > 0.2 and a_cjk < 0.1:
        return True
    return False


def stream_reply(
    model, tok, message: str, history: List[dict],
    max_new_tokens: int, temperature: float, top_p: float,
    top_k: int, repetition_penalty: float,
) -> Iterator[str]:
    prompt = build_prompt(history, message)
    inputs = tok([prompt], return_tensors="pt",
                 truncation=True, max_length=1024, add_special_tokens=False)
    device = next(model.parameters()).device
    inputs = {k: v.to(device) for k, v in inputs.items()}

    streamer = TextIteratorStreamer(tok, timeout=30.0, skip_prompt=True, skip_special_tokens=True)
    stop = StopOnTokens(tok.eos_token_id)
    do_sample = temperature > 1e-5
    gen_kw = dict(
        **inputs,
        streamer=streamer,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        repetition_penalty=repetition_penalty,
        no_repeat_ngram_size=4,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        stopping_criteria=StoppingCriteriaList([stop]),
    )
    if do_sample:
        gen_kw.update(temperature=max(temperature, 1e-5), top_p=top_p, top_k=top_k)

    Thread(target=model.generate, kwargs=gen_kw).start()

    partial = ""
    for token in streamer:
        partial += to_trad(token)
        yield clean_output(partial)


def create_demo(model, tok, mode: str) -> gr.Blocks:
    def infer(message, history, max_new_tokens, temperature, top_p, top_k, rep_penalty):
        if not message.strip():
            return "", history

        updated = history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": ""},
        ]
        yield "", updated

        last = ""
        for partial in stream_reply(model, tok, message, history,
                                    int(max_new_tokens), float(temperature),
                                    float(top_p), int(top_k), float(rep_penalty)):
            last = partial
            updated[-1]["content"] = last
            yield "", updated

        if is_low_quality(message, last):
            updated[-1]["content"] = last + "\n\n⚠️ 回覆品質可能不佳，可嘗試調低 temperature 或重新提問"
        yield "", updated

    label = MODE_LABELS.get(mode, mode)

    with gr.Blocks(theme=gr.themes.Soft(), title=f"LLM 對話 — {label}") as demo:
        gr.Markdown(
            f"## LLM 對話系列\n"
            f"**目前模式：** `{label}`\n\n"
            "切換模式：`python demo.py --mode pretrained|sft|sft2|qlora|qlora_adapter`（需重新啟動）"
        )

        chatbot = gr.Chatbot(label="對話", height=450, type="messages")
        msg = gr.Textbox(label="輸入訊息", placeholder="輸入問題後按 Enter...", lines=2)

        with gr.Row():
            send_btn = gr.Button("送出", variant="primary")
            clear_btn = gr.Button("清除")

        with gr.Accordion("生成參數", open=False):
            max_new_tokens  = gr.Slider(16, 512, value=200, step=16,  label="max_new_tokens")
            temperature     = gr.Slider(0.0, 1.5, value=0.0, step=0.05, label="temperature（0=確定性）")
            top_p           = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="top_p")
            top_k           = gr.Slider(0, 200,   value=40,  step=1,    label="top_k")
            rep_penalty     = gr.Slider(1.0, 2.0, value=1.15, step=0.05, label="repetition_penalty")

        gr.Examples(
            examples=[
                ["深度學習是什麼？"],
                ["請用 5 點介紹台灣。"],
                ["攝氏和華氏怎麼換算？"],
                ["你能幫我寫一首關於春天的短詩嗎？"],
            ],
            inputs=msg,
        )

        inputs_ = [msg, chatbot, max_new_tokens, temperature, top_p, top_k, rep_penalty]
        outputs_ = [msg, chatbot]

        send_btn.click(fn=infer, inputs=inputs_, outputs=outputs_)
        msg.submit(fn=infer, inputs=inputs_, outputs=outputs_)
        clear_btn.click(fn=lambda: [], outputs=chatbot, queue=False)

    return demo


def main():
    parser = argparse.ArgumentParser(description="LLM 對話系列 Demo")
    parser.add_argument("--mode", choices=list(MODE_LABELS), default="sft",
                        help="pretrained / sft / sft2 / qlora / qlora_adapter")
    parser.add_argument("--model", type=str, default=None, help="覆蓋預設模型路徑")
    parser.add_argument("--base-model", type=str, default=BASE_MODEL_FOR_ADAPTER)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    print(f"[INFO] 模式：{MODE_LABELS[args.mode]}")
    print(f"[INFO] CUDA：{torch.cuda.is_available()}")

    model, tok = load_model(args.mode, args.model, args.base_model)
    demo = create_demo(model, tok, args.mode)

    local_host = "127.0.0.1" if args.host == "0.0.0.0" else args.host
    print(f"[START] http://{local_host}:{args.port}")
    demo.launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
