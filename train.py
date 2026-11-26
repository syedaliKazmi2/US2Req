"""
train.py — QLoRA fine-tuning (strategy N1) of a 4-bit LLM on user-story / requirement pairs,
followed by generation on the test sets with the trained adapter.

Usage example:
    python train.py --model qwen --size 1000 --sets gold in_source held_out
    python train.py --model granite --size full --seed 7
    python train.py --model granite --train_file train_multi_mixed.csv --tag_suffix -multi   # multi-source training

Hardware used in paper experiments:
    Training and inference : 1× NVIDIA Tesla T4 (16 GB VRAM), Kaggle
    Framework              : PyTorch, Transformers, PEFT, bitsandbytes (4-bit NF4)
"""
import argparse
import glob
import json
import os
import time

import pandas as pd
import torch

from models.llm import MODELS, LORA_TARGETS, DEFAULT_TARGETS, dtype_for, load_model
from prompts.templates import build_prompt, chat
from infer import TEST_FILES, run_inference


def train_qlora(name, size, data, out_dir, seed=42, lr=2e-4, lora_r=16, eff_bs=16, train_bs=8,
                smoke=False, train_file=None):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import Trainer, TrainingArguments, DataCollatorForSeq2Seq, EarlyStoppingCallback
    from datasets import Dataset

    if train_file:  # multi-source training sets (training source + part of one held-out group)
        tr = pd.read_csv(f"{data}/{train_file}")
    else:  # nested, source-stratified subsets 500 / 1000 / 1500 / full
        ids = json.load(open(f"{data}/train_subsets.json"))[str(size)]
        tr = pd.read_csv(f"{data}/train.csv").set_index("id").loc[ids].reset_index()
    va = pd.read_csv(f"{data}/val.csv")
    tok, model = load_model(name)
    tok.padding_side = "right"
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    model = get_peft_model(model, LoraConfig(r=lora_r, lora_alpha=2 * lora_r, lora_dropout=0.05, task_type="CAUSAL_LM",
                                             target_modules=LORA_TARGETS.get(name, DEFAULT_TARGETS)))
    model.print_trainable_parameters()

    def encode(r):
        p = chat(tok, build_prompt(r["user_story"], "qlora"))
        full = chat(tok, build_prompt(r["user_story"], "qlora"), r["system_requirement"])
        pi = tok(p, add_special_tokens=False).input_ids
        fi = tok(full, add_special_tokens=False).input_ids
        if len(fi) > 384 or len(pi) >= len(fi):  # overly long / malformed pair -> dropped below
            return {"input_ids": [], "attention_mask": [], "labels": []}
        return {"input_ids": fi, "attention_mask": [1] * len(fi),
                "labels": [-100] * len(pi) + fi[len(pi):]}  # loss only on the requirement

    cols = ["user_story", "system_requirement"]
    dtr = Dataset.from_pandas(tr[cols]).map(encode, remove_columns=cols).filter(lambda x: len(x["input_ids"]) > 0)
    dva = Dataset.from_pandas(va[cols]).map(encode, remove_columns=cols).filter(lambda x: len(x["input_ids"]) > 0)
    print(f"train pairs used: {len(dtr)}/{len(tr)}  val: {len(dva)}/{len(va)}")
    DTYPE = dtype_for(name)
    epochs = 5 if len(tr) <= 500 else 3  # equalise steps a little for small N
    lr_tag = "" if lr == 2e-4 else f"_lr{lr:g}"
    run = f"{name}_{size}_s{seed}_bs{eff_bs}_r{lora_r}{lr_tag}"
    args = TrainingArguments(
        output_dir=f"{out_dir}/ckpt_{run}", per_device_train_batch_size=train_bs,
        gradient_accumulation_steps=max(1, eff_bs // train_bs),
        per_device_eval_batch_size=train_bs, learning_rate=lr, num_train_epochs=epochs, lr_scheduler_type="cosine",
        warmup_ratio=0.05, logging_steps=10, eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        load_best_model_at_end=True, metric_for_best_model="eval_loss", greater_is_better=False,
        fp16=DTYPE == torch.float16, bf16=DTYPE == torch.bfloat16, optim="paged_adamw_8bit",
        report_to="none", seed=seed, gradient_checkpointing=True, max_steps=5 if smoke else -1,
    )
    trainer = Trainer(model=model, args=args, train_dataset=dtr, eval_dataset=dva,
                      data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100),
                      callbacks=[EarlyStoppingCallback(early_stopping_patience=1)])
    torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    # resume from the last saved epoch if the session disconnected
    ck = sorted(glob.glob(f"{out_dir}/ckpt_{run}/checkpoint-*"), key=lambda c: int(c.split("-")[-1]))
    if ck and not smoke:
        print("RESUMING from", ck[-1])
    trainer.train(resume_from_checkpoint=ck[-1] if ck and not smoke else None)
    train_min = (time.time() - t0) / 60
    adapter = f"{out_dir}/adapter_{run}"
    trainer.model.save_pretrained(adapter)
    stats = {"train_minutes": round(train_min, 2), "train_peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
             "n_train": len(dtr), "epochs_run": round(trainer.state.epoch, 2), "best_eval_loss": trainer.state.best_metric}
    del model, trainer
    torch.cuda.empty_cache()
    return adapter, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--size", default="full", help="training-set size: 500 | 1000 | 1500 | full")
    ap.add_argument("--train_file", default=None, help="alternative training CSV in data/ (multi-source sets)")
    ap.add_argument("--seed", type=int, default=42, help="training seed (paper: 42; robustness: 7, 123)")
    ap.add_argument("--lr", type=float, default=2e-4, help="learning rate")
    ap.add_argument("--lora_r", type=int, default=16, help="LoRA rank (alpha = 2 x rank)")
    ap.add_argument("--eff_bs", type=int, default=16, help="effective batch size")
    ap.add_argument("--train_bs", type=int, default=8, help="per-device batch size")
    ap.add_argument("--sets", nargs="+", default=["gold"], choices=list(TEST_FILES))
    ap.add_argument("--max_n", type=int, default=0, help="subsample in_source/held_out (0 = all)")
    ap.add_argument("--tag_suffix", default="", help="appended to the run name, e.g. -r8 or -multi")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--ckpt_dir", default="checkpoints")
    ap.add_argument("--bs", type=int, default=16, help="inference batch size")
    ap.add_argument("--smoke", action="store_true", help="quick check: 5 training steps, 8 stories")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.ckpt_dir, exist_ok=True)
    torch.manual_seed(a.seed)

    tag = f"N1-{a.size}" + ("" if a.seed == 42 else f"-s{a.seed}") + a.tag_suffix
    cost = {"model": a.model, "strategy": tag, "gpu": torch.cuda.get_device_name(0), "eff_bs": a.eff_bs,
            "lora_r": a.lora_r, "lr": a.lr, "seed": a.seed, "train_file": a.train_file}
    adapter, st = train_qlora(a.model, a.size, a.data, a.ckpt_dir, a.seed, a.lr, a.lora_r, a.eff_bs, a.train_bs,
                              a.smoke, a.train_file)
    cost.update(st)
    cost.update(run_inference(a.model, "qlora", tag, a.data, a.out, a.sets, adapter, a.max_n, a.bs, a.smoke))
    if not a.smoke:
        with open(f"{a.out}/costs.jsonl", "a") as f:
            f.write(json.dumps(cost) + "\n")
    print(cost)


if __name__ == "__main__":
    main()
