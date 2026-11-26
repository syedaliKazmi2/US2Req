"""
llm.py — Loading the five open LLMs in 4-bit NF4 (optionally with a QLoRA adapter) and batched greedy generation.
"""
import os
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from prompts.templates import chat

MODELS = {"gemma": "google/gemma-2-2b-it", "qwen": "Qwen/Qwen2.5-3B-Instruct",
          "phi3": "microsoft/Phi-3-mini-4k-instruct", "smollm3": "HuggingFaceTB/SmolLM3-3B",
          "granite": "ibm-granite/granite-3.3-8b-instruct"}

# LoRA targets: Phi-3 fuses q/k/v and gate/up into single projections
LORA_TARGETS = {"phi3": ["qkv_proj", "o_proj", "gate_up_proj", "down_proj"]}
DEFAULT_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def dtype_for(name):
    # T4/P100 have no bf16. Gemma-2 overflows in fp16 (NaN loss), so it falls back to fp32 compute there.
    forced = os.environ.get("COMPUTE_DTYPE")  # "fp16" | "fp32"
    if forced:
        return {"fp16": torch.float16, "fp32": torch.float32}[forced]
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32 if name in ("gemma", "smollm3") else torch.float16  # SmolLM3 was trained in bf16: fp32 compute avoids fp16 overflow


def load_model(name, adapter=None):
    DTYPE = dtype_for(name)
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                           bnb_4bit_compute_dtype=DTYPE)
    tok = AutoTokenizer.from_pretrained(MODELS[name])
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODELS[name], quantization_config=q, device_map={"": 0},
                                                 dtype=DTYPE,
                                                 attn_implementation="eager" if name == "gemma" else "sdpa")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return tok, model


@torch.no_grad()
def generate(tok, model, prompts, bs=16, max_new=128):
    outs, t0 = [], time.time()
    for i in range(0, len(prompts), bs):
        batch = [chat(tok, p) for p in prompts[i:i + bs]]
        enc = tok(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        outs += tok.batch_decode(gen[:, enc.input_ids.shape[1]:], skip_special_tokens=True)
        print(f"  {min(i + bs, len(prompts))}/{len(prompts)}", flush=True)
    return outs, (time.time() - t0) / len(prompts)
