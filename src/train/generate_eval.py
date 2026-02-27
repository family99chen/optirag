"""Generative evaluation: load checkpoint, generate answers with KV-cache, compute ROUGE-L/F1."""

import os
import sys
import json
import argparse
import re
from pathlib import Path
from collections import Counter
from functools import partial

import yaml
import torch
from tqdm import tqdm

project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from src.model.optirag_model import OptiRAGModel
from src.data.dataset import OptiRAGDataset
from src.data.collator import OptiRAGCollator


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
    precision = lcs / n
    recall = lcs / m
    return 2 * precision * recall / (precision + recall)


def token_f1(prediction: str, reference: str) -> float:
    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_common = sum(common.values())
    if num_common == 0:
        return 0.0
    precision = num_common / len(pred_tokens)
    recall = num_common / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def _make_xattn_hook(xattn_block, visual_tokens_holder):
    """Create a wrapper that runs cross-attention after the original decoder layer."""
    def hooked_forward(module, original_forward, *args, **kwargs):
        hidden_states = original_forward(*args, **kwargs)
        vt = visual_tokens_holder.get("vt")
        if vt is not None:
            if isinstance(hidden_states, tuple):
                h = hidden_states[0]
                h = xattn_block(h, vt)
                hidden_states = (h,) + hidden_states[1:]
            else:
                hidden_states = xattn_block(hidden_states, vt)
        return hidden_states
    return hooked_forward


def prepare_model_for_generation(model: OptiRAGModel) -> dict:
    """Merge LoRA, patch decoder layers with cross-attention, return visual_tokens_holder.

    After this, we can use the HF-native model.generate() with KV-cache.
    """
    print("Merging LoRA weights into base model...")
    model.llm = model.llm.merge_and_unload()

    base_model = model.llm
    if hasattr(base_model, "model"):
        inner_model = base_model.model
    else:
        inner_model = base_model

    visual_tokens_holder = {"vt": None}

    print("Patching decoder layers with cross-attention blocks...")
    for layer_idx, decoder_layer in enumerate(inner_model.layers):
        xattn_block = model.xattn_injector.get_block_for_layer(layer_idx)
        if xattn_block is not None:
            original_forward = decoder_layer.forward
            hooked = _make_xattn_hook(xattn_block, visual_tokens_holder)

            def make_patched(orig_fn, hook_fn):
                def patched(*args, **kwargs):
                    return hook_fn(None, orig_fn, *args, **kwargs)
                return patched

            decoder_layer.forward = make_patched(original_forward, hooked)

    return visual_tokens_holder


def load_checkpoint_into_model(model: OptiRAGModel, checkpoint_path: str, ckpt_dir: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.perceiver.load_state_dict(ckpt["perceiver"])
    model.visual_projection.load_state_dict(ckpt["visual_projection"])
    model.xattn_blocks.load_state_dict(ckpt["xattn_blocks"])

    tag = Path(checkpoint_path).stem.replace("checkpoint_", "")
    lora_path = os.path.join(ckpt_dir, f"lora_{tag}", "adapter_model.safetensors")
    if os.path.exists(lora_path):
        from safetensors.torch import load_file
        from peft import set_peft_model_state_dict
        lora_state = load_file(lora_path)
        set_peft_model_state_dict(model.llm, lora_state, adapter_name="default")
        print(f"Loaded LoRA from {lora_path}")

    print(f"Loaded checkpoint (step {ckpt.get('global_step', '?')})")


def main():
    parser = argparse.ArgumentParser(description="Generate answers and evaluate")
    parser.add_argument("--config", type=str, default=str(project_root / "configs" / "train_config.yaml"))
    parser.add_argument("--checkpoint", type=str, default=None, help="Checkpoint path. Omit for baseline (no training)")
    parser.add_argument("--baseline", action="store_true", help="Run with untrained base model (no checkpoint)")
    parser.add_argument("--no-context", action="store_true", help="Remove text context, only question + images (test if LLM can see images)")
    parser.add_argument("--no-images", action="store_true", help="Remove images, only text context + question (test text-only)")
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
    model = OptiRAGModel(config)

    if args.checkpoint and not args.baseline:
        ckpt_path = args.checkpoint if os.path.isabs(args.checkpoint) else str(project_root / args.checkpoint)
        load_checkpoint_into_model(model, ckpt_path, config["checkpoint_dir"])
        mode_label = f"checkpoint: {args.checkpoint}"
    else:
        mode_label = "BASELINE (untrained)"
        print("Running BASELINE evaluation (no checkpoint loaded)")

    vt_holder = prepare_model_for_generation(model)
    model.eval()

    if args.no_context:
        mode_label += " | NO-CONTEXT (vision only)"
    if args.no_images:
        mode_label += " | NO-IMAGES (text only)"
    print(f"Mode: {mode_label}")

    tokenizer = model.tokenizer
    vision_proc = model.vision_encoder.get_processor()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("Loading validation data...")
    val_dataset = OptiRAGDataset(
        data_path=config["val_data"],
        image_processor=vision_proc,
        tokenizer=tokenizer,
        max_text_len=config.get("max_text_len", 1024),
        max_sections=config.get("max_sections", 8),
        num_hard_negatives=config.get("num_hard_negatives", 2),
    )

    print(f"Total val samples: {len(val_dataset)}")
    print(f"Evaluating up to {args.max_samples} meaningful samples\n")

    all_rouge = []
    all_f1 = []
    results = []
    shown = 0
    evaluated = 0

    for idx in tqdm(range(len(val_dataset)), desc="Generating"):
        if evaluated >= args.max_samples:
            break

        sample = val_dataset[idx]
        reference_text = sample["answer_text"]

        if re.match(r'^[\s,]*((BIBREF|FIGREF|TABREF|SECREF|FLOAT)\S*[\s,]*)+$', reference_text):
            continue

        evaluated += 1

        if args.no_context:
            question = sample["question"]
            prompt_only = (
                f"<|im_start|>system\nYou are a helpful assistant that answers questions about scientific papers. "
                f"Answer concisely.<|im_end|>\n"
                f"<|im_start|>user\n"
                f"Question: {question}<|im_end|>\n"
                f"<|im_start|>assistant\n<think>\n</think>\n"
            )
            enc = tokenizer(prompt_only, truncation=True, max_length=256, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
        else:
            input_ids = sample["input_ids"].unsqueeze(0).to(device)

        skip_visual = args.no_images or args.baseline
        visual_tokens = None
        if not skip_visual and sample["evidence_pixels"] is not None:
            pixels = sample["evidence_pixels"].to(device)
            visual_tokens = model.encode_images(pixels)
            visual_tokens = visual_tokens.mean(dim=0, keepdim=True)

        vt_holder["vt"] = visual_tokens

        with torch.no_grad():
            output_ids = model.llm.generate(
                input_ids=input_ids,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                repetition_penalty=1.3,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )

        gen_ids = output_ids[0, input_ids.shape[1]:]
        raw_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()

        if "</think>" in raw_text:
            generated_text = raw_text.split("</think>")[-1].strip()
        elif "<think>" in raw_text:
            generated_text = ""
        else:
            generated_text = raw_text

        r_l = rouge_l_f1(generated_text, reference_text)
        t_f1 = token_f1(generated_text, reference_text)
        all_rouge.append(r_l)
        all_f1.append(t_f1)

        result = {
            "idx": idx,
            "question": sample["question"],
            "reference": reference_text,
            "generated": generated_text,
            "rouge_l": r_l,
            "token_f1": t_f1,
        }
        results.append(result)

        if shown < args.show:
            used_prompt_ids = input_ids[0].detach().cpu()
            prompt_text = tokenizer.decode(used_prompt_ids, skip_special_tokens=True)
            num_ev_imgs = sample["evidence_pixels"].shape[0] if sample["evidence_pixels"] is not None else 0
            has_visual = visual_tokens is not None

            raw_sample = val_dataset.samples[idx]
            ev_indices = raw_sample.get("evidence_section_indices", [])
            all_img_paths = raw_sample.get("all_section_image_paths", [])
            ev_img_paths = [all_img_paths[i] for i in ev_indices if i < len(all_img_paths)]

            print(f"\n{'='*70}")
            print(f"[Sample {evaluated} | dataset idx {idx}]")
            print(f"--- INPUT ---")
            print(f"  Evidence images: {num_ev_imgs} section(s)")
            for p in ev_img_paths:
                print(f"    -> {p}")
            print(f"  Visual tokens active: {has_visual} (shape: {visual_tokens.shape if has_visual else 'N/A'})")
            print(f"  Answer type: {sample['answer_type']}")
            print(f"  Highlighted evidence: {raw_sample.get('highlighted_evidence', [])[:2]}{'...' if len(raw_sample.get('highlighted_evidence', [])) > 2 else ''}")
            print(f"  Prompt mode: {'question-only (no-context)' if args.no_context else 'full-context'}")
            print(f"  Prompt ({len(used_prompt_ids)} tokens):")
            if len(prompt_text) > 600:
                print(f"    {prompt_text[:300]}")
                print(f"    [...{len(prompt_text) - 600} chars truncated...]")
                print(f"    {prompt_text[-300:]}")
            else:
                print(f"    {prompt_text}")
            print(f"--- OUTPUT ---")
            print(f"  Reference: {reference_text}")
            print(f"  Generated: {generated_text}")
            print(f"  ROUGE-L: {r_l:.4f}  |  Token-F1: {t_f1:.4f}")
            shown += 1

    vt_holder["vt"] = None

    avg_rouge = sum(all_rouge) / max(len(all_rouge), 1)
    avg_f1 = sum(all_f1) / max(len(all_f1), 1)

    print(f"\n{'='*70}")
    print(f"Results over {evaluated} samples (skipped BIBREF-only refs):")
    print(f"  Avg ROUGE-L:  {avg_rouge:.4f}")
    print(f"  Avg Token-F1: {avg_f1:.4f}")

    if args.output:
        out_path = args.output if os.path.isabs(args.output) else str(project_root / args.output)
        with open(out_path, "w") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            summary = {"avg_rouge_l": avg_rouge, "avg_token_f1": avg_f1, "num_samples": evaluated}
            f.write(json.dumps(summary, ensure_ascii=False) + "\n")
        print(f"Results saved to {out_path}")


if __name__ == "__main__":
    main()
