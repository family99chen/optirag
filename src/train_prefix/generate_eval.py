"""Generative evaluation for PrefixOptiRAG (Method B)."""

import os
import sys
import json
import argparse
import re
from pathlib import Path
from collections import Counter

import yaml
import torch
from tqdm import tqdm

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.model_prefix.prefix_model import PrefixOptiRAGModel
from src.data.dataset import OptiRAGDataset


def rouge_l_f1(prediction: str, reference: str) -> float:
    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()
    if not pred_tokens or not ref_tokens:
        return 0.0
    m, n = len(ref_tokens), len(pred_tokens)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if ref_tokens[i - 1] == pred_tokens[j - 1]:
                dp[i][j] = dp[i - 1][j - 1] + 1
            else:
                dp[i][j] = max(dp[i - 1][j], dp[i][j - 1])
    lcs = dp[m][n]
    if lcs == 0:
        return 0.0
    p = lcs / n
    r = lcs / m
    return 2 * p * r / (p + r)


def token_f1(prediction: str, reference: str) -> float:
    pt = prediction.lower().split()
    rt = reference.lower().split()
    if not pt and not rt:
        return 1.0
    if not pt or not rt:
        return 0.0
    common = Counter(pt) & Counter(rt)
    nc = sum(common.values())
    if nc == 0:
        return 0.0
    p = nc / len(pt)
    r = nc / len(rt)
    return 2 * p * r / (p + r)


def load_checkpoint(model: PrefixOptiRAGModel, path: str, ckpt_dir: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model.perceiver.load_state_dict(ckpt["perceiver"])
    model.visual_projector.load_state_dict(ckpt["visual_projector"])
    print(f"Loaded prefix checkpoint (step {ckpt.get('global_step', '?')})")


def main():
    parser = argparse.ArgumentParser(description="Evaluate PrefixOptiRAG (Method B)")
    parser.add_argument("--config", type=str, default=str(project_root / "configs" / "train_prefix_config.yaml"))
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--no-context", action="store_true")
    parser.add_argument("--no-images", action="store_true")
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument("--show", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    for key in ["llm_path", "siglip_path", "train_data", "val_data", "log_dir", "checkpoint_dir"]:
        if key in config and not os.path.isabs(config[key]):
            config[key] = str(project_root / config[key])

    print("Loading model...")
    model = PrefixOptiRAGModel(config)

    mode_label = "BASELINE (untrained)"
    if args.checkpoint and not args.baseline:
        ckpt_path = args.checkpoint if os.path.isabs(args.checkpoint) else str(project_root / args.checkpoint)
        load_checkpoint(model, ckpt_path, config["checkpoint_dir"])
        mode_label = f"checkpoint: {args.checkpoint}"

    model.eval()

    if args.no_context:
        mode_label += " | NO-CONTEXT"
    if args.no_images:
        mode_label += " | NO-IMAGES"
    print(f"Mode: {mode_label}")

    tokenizer = model.tokenizer
    vision_proc = model.vision_encoder.get_processor()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_dataset = OptiRAGDataset(
        data_path=config["val_data"],
        image_processor=vision_proc,
        tokenizer=tokenizer,
        max_text_len=config.get("max_text_len", 1024),
        max_sections=config.get("max_sections", 8),
        num_hard_negatives=config.get("num_hard_negatives", 2),
    )

    print(f"Val samples: {len(val_dataset)}  |  Evaluating up to {args.max_samples}\n")

    inner = model._get_inner_model()
    all_rouge, all_f1, results = [], [], []
    shown, evaluated = 0, 0

    for idx in tqdm(range(len(val_dataset)), desc="Generating"):
        if evaluated >= args.max_samples:
            break

        sample = val_dataset[idx]
        reference_text = sample["answer_text"]
        if re.match(r'^[\s,]*((BIBREF|FIGREF|TABREF|SECREF|FLOAT)\S*[\s,]*)+$', reference_text):
            continue

        evaluated += 1

        if args.no_context:
            prompt = (
                f"<|im_start|>system\nYou are a helpful assistant that answers questions about scientific papers. "
                f"Answer concisely.<|im_end|>\n"
                f"<|im_start|>user\n"
                f"Question: {sample['question']}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n</think>\n"
            )
            enc = tokenizer(prompt, truncation=True, max_length=256, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
        else:
            input_ids = sample["input_ids"].unsqueeze(0).to(device)

        text_embeds = inner.embed_tokens(input_ids)

        skip_visual = args.no_images or args.baseline
        if not skip_visual and sample["evidence_pixels"] is not None:
            pixels = sample["evidence_pixels"].to(device)
            vis_prefix = model.encode_images(pixels)
            vis_prefix = vis_prefix.mean(dim=0, keepdim=True)
            inputs_embeds = torch.cat([vis_prefix, text_embeds], dim=1)
        else:
            inputs_embeds = text_embeds

        attn_mask = torch.ones(inputs_embeds.shape[:2], dtype=torch.long, device=device)

        input_len = inputs_embeds.shape[1]

        with torch.no_grad():
            output_ids = model.llm.generate(
                inputs_embeds=inputs_embeds,
                attention_mask=attn_mask,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.3,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )

        gen_ids = output_ids[0]
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        if "</think>" in raw_text:
            generated_text = raw_text.split("</think>")[-1].strip()
        elif "<think>" in raw_text:
            generated_text = ""
        else:
            generated_text = raw_text

        if not generated_text and shown < args.show:
            print(f"\n  [DEBUG idx={idx}] output_ids shape: {output_ids.shape}")
            print(f"  [DEBUG] raw decoded: {raw_text[:200]}")

        r_l = rouge_l_f1(generated_text, reference_text)
        t_f1 = token_f1(generated_text, reference_text)
        all_rouge.append(r_l)
        all_f1.append(t_f1)

        result = {"idx": idx, "question": sample["question"],
                  "reference": reference_text, "generated": generated_text,
                  "rouge_l": r_l, "token_f1": t_f1}
        results.append(result)

        if shown < args.show:
            used_prompt = tokenizer.decode(input_ids[0], skip_special_tokens=True)
            num_imgs = sample["evidence_pixels"].shape[0] if sample["evidence_pixels"] is not None else 0
            has_vis = not args.no_images and num_imgs > 0

            raw = val_dataset.samples[idx]
            ev_indices = raw.get("evidence_section_indices", [])
            all_paths = raw.get("all_section_image_paths", [])
            ev_paths = [all_paths[i] for i in ev_indices if i < len(all_paths)]

            text_token_count = text_embeds.shape[1]
            vis_token_count = vis_prefix.shape[1] if (not skip_visual and sample["evidence_pixels"] is not None) else 0
            total_input_tokens = inputs_embeds.shape[1]

            print(f"\n{'='*70}")
            print(f"[Sample {evaluated} | idx {idx}]")
            print(f"--- INPUT TO LLM ---")
            print(f"  Token breakdown: [{vis_token_count} visual] + [{text_token_count} text] = {total_input_tokens} total tokens to LLM")
            print(f"  Visual prefix position: tokens 0..{vis_token_count-1}" if vis_token_count > 0 else "  Visual prefix: NONE")
            print(f"  Text position: tokens {vis_token_count}..{total_input_tokens-1}")
            print(f"  Images: {num_imgs}  |  Prefix active: {has_vis}")
            for p in ev_paths:
                print(f"    -> {p}")
            print(f"  Answer type: {sample['answer_type']}")
            print(f"  Prompt mode: {'question-only' if args.no_context else 'full-context'}")
            if len(used_prompt) > 400:
                print(f"  Prompt: {used_prompt[:200]}  [...truncated...]  {used_prompt[-200:]}")
            else:
                print(f"  Prompt: {used_prompt}")
            print(f"--- OUTPUT ---")
            print(f"  Reference: {reference_text}")
            if "<think>" in raw_text and "</think>" in raw_text:
                think_part = raw_text.split("</think>")[0].split("<think>")[-1].strip()
                print(f"  Thinking:  {think_part[:200]}{'...' if len(think_part) > 200 else ''}")
            print(f"  Answer:    {generated_text}")
            print(f"  ROUGE-L: {r_l:.4f}  |  Token-F1: {t_f1:.4f}")
            shown += 1

    avg_r = sum(all_rouge) / max(len(all_rouge), 1)
    avg_f = sum(all_f1) / max(len(all_f1), 1)
    print(f"\n{'='*70}")
    print(f"Results over {evaluated} samples:")
    print(f"  Avg ROUGE-L:  {avg_r:.4f}")
    print(f"  Avg Token-F1: {avg_f:.4f}")

    if args.output:
        out_path = args.output if os.path.isabs(args.output) else str(project_root / args.output)
        with open(out_path, "w") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.write(json.dumps({"avg_rouge_l": avg_r, "avg_token_f1": avg_f, "n": evaluated}) + "\n")
        print(f"Saved to {out_path}")


if __name__ == "__main__":
    main()
