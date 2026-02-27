"""Build training samples from QASPER dataset with evidence mapping."""

import json
import os
from pathlib import Path

from datasets import load_dataset
from tqdm import tqdm


def _find_evidence_section_indices(
    evidence_texts: list[str],
    section_names: list[str],
    paragraphs_list: list[list[str]],
) -> list[int]:
    """Map evidence paragraphs back to section indices via substring matching."""
    indices = set()
    for ev in evidence_texts:
        ev_stripped = ev.strip()
        if not ev_stripped:
            continue
        for sec_idx, paras in enumerate(paragraphs_list):
            for para in paras:
                if ev_stripped in para or para in ev_stripped:
                    indices.add(sec_idx)
                    break
    return sorted(indices)


def _get_answer_text(answer_obj: dict) -> tuple[str, str]:
    """Extract answer text and type from a QASPER answer annotation."""
    if answer_obj.get("unanswerable", False):
        return "", "unanswerable"
    if answer_obj.get("extractive_spans"):
        spans = answer_obj["extractive_spans"]
        return " ".join(spans), "extractive"
    if answer_obj.get("yes_no") is not None:
        return "yes" if answer_obj["yes_no"] else "no", "yes_no"
    if answer_obj.get("free_form_answer", ""):
        return answer_obj["free_form_answer"], "free_form"
    return "", "unanswerable"


def build_samples_from_paper(
    row: dict,
    image_dir: str,
) -> list[dict]:
    """Build training samples for one paper."""
    paper_id = row["id"]
    title = row.get("title", "")
    abstract = row.get("abstract", "")
    full_text = row["full_text"]
    section_names = full_text["section_name"]
    paragraphs_list = full_text["paragraphs"]

    paper_img_dir = os.path.join(image_dir, paper_id)
    all_section_paths = []
    for i in range(len(section_names)):
        p = os.path.join(paper_img_dir, f"section_{i:03d}.png")
        all_section_paths.append(p)

    section_texts = []
    for sec_name, paras in zip(section_names, paragraphs_list):
        combined = f"{sec_name}\n" + "\n".join(paras) if sec_name else "\n".join(paras)
        section_texts.append(combined)

    samples = []

    qas = row["qas"]
    questions = qas["question"]
    question_ids = qas["question_id"]
    answers_list = qas["answers"]
    num_questions = len(questions)

    for q_idx in range(num_questions):
        question = questions[q_idx]
        question_id = question_ids[q_idx]
        qa_answers = answers_list[q_idx]

        answer_objs = qa_answers["answer"]
        num_annotations = len(answer_objs)

        for ann_idx in range(num_annotations):
            answer_obj = answer_objs[ann_idx]
            answer_text, answer_type = _get_answer_text(answer_obj)

            if answer_type == "unanswerable" or not answer_text:
                continue

            highlighted = answer_obj.get("highlighted_evidence", [])
            if highlighted is None:
                highlighted = []
            evidence = answer_obj.get("evidence", [])
            if evidence is None:
                evidence = []

            all_evidence_texts = list(set(highlighted + evidence))
            evidence_indices = _find_evidence_section_indices(
                all_evidence_texts, section_names, paragraphs_list
            )

            if not evidence_indices:
                continue

            sample = {
                "paper_id": paper_id,
                "question_id": f"{question_id}_ann{ann_idx}",
                "title": title,
                "abstract": abstract,
                "question": question,
                "answer": answer_text,
                "answer_type": answer_type,
                "evidence_section_indices": evidence_indices,
                "highlighted_evidence": highlighted,
                "all_section_image_paths": all_section_paths,
                "section_texts": section_texts,
                "num_sections": len(section_names),
            }
            samples.append(sample)

    return samples


def build_all_samples(
    output_dir: str = "data/processed",
    image_dir: str = "data/rendered_images",
    cache_dir: str = "data/raw",
) -> None:
    """Build train and val sample files from QASPER."""
    os.makedirs(output_dir, exist_ok=True)

    print("Loading QASPER dataset...")
    ds = load_dataset(
        "allenai/qasper",
        revision="refs/convert/parquet",
        cache_dir=cache_dir,
    )

    split_map = {"train": "train", "validation": "val"}

    for split_name, out_name in split_map.items():
        split = ds[split_name]
        all_samples = []

        print(f"Building {out_name} samples from {len(split)} papers...")
        for row in tqdm(split, desc=f"Processing {out_name}"):
            samples = build_samples_from_paper(row, image_dir)
            all_samples.extend(samples)

        out_path = os.path.join(output_dir, f"{out_name}.jsonl")
        with open(out_path, "w") as f:
            for s in all_samples:
                f.write(json.dumps(s, ensure_ascii=False) + "\n")

        print(f"  Saved {len(all_samples)} samples to {out_path}")


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parent.parent.parent
    build_all_samples(
        output_dir=str(project_root / "data" / "processed"),
        image_dir=str(project_root / "data" / "rendered_images"),
        cache_dir=str(project_root / "data" / "raw"),
    )
