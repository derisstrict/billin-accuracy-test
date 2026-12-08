#!/usr/bin/env python3
"""Accuracy evaluation script for the BillIn receipt vision model."""

from __future__ import annotations

import argparse
import base64
import copy
import json
import mimetypes
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from rapidfuzz.distance import Levenshtein

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
TOP_TEXT_FIELDS = ("merchant_name", "date")
TOP_NUMERIC_FIELDS = ("subtotal", "tax", "service_charge", "discounts", "grand_total")
ITEM_NUMERIC_FIELDS = ("qty", "price", "total")


@dataclass
class TextScore:
    similarity: float
    edit_distance: int
    max_len: int


@dataclass
class FieldResult:
    name: str
    truth: Any
    pred: Any
    char_score: TextScore
    relative_score: float | None = None


def normalize_text(
    value: Any, *, ignore_whitespace: bool = False, case_sensitive: bool = False
) -> str:
    text = "" if value is None else str(value).strip()
    if not case_sensitive:
        text = text.lower()
    if ignore_whitespace:
        text = re.sub(r"\s+", "", text)
    else:
        text = re.sub(r"\s+", " ", text)
    return text


def normalize_num(value: Any) -> float:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    if value is None:
        return 0.0
    text = re.sub(r"[^0-9.,\-]", "", str(value).strip())
    if not text:
        return 0.0
    has_comma = "," in text
    has_dot = "." in text
    if has_comma and has_dot:
        text = text.replace(".", "").replace(",", ".")
    elif has_comma:
        text = text.replace(",", ".")
    elif has_dot and re.match(r"^\d{1,3}(\.\d{3})+$", text):
        text = text.replace(".", "")
    try:
        return float(text)
    except ValueError:
        return 0.0


def format_num_str(value: Any) -> str:
    num = normalize_num(value)
    if num.is_integer():
        return str(int(num))
    return f"{num:g}"


def char_similarity(
    truth: Any,
    pred: Any,
    *,
    ignore_whitespace: bool = False,
    case_sensitive: bool = False,
) -> TextScore:
    t = normalize_text(
        truth, ignore_whitespace=ignore_whitespace, case_sensitive=case_sensitive
    )
    p = normalize_text(
        pred, ignore_whitespace=ignore_whitespace, case_sensitive=case_sensitive
    )
    max_len = max(len(t), len(p))
    if max_len == 0:
        return TextScore(similarity=1.0, edit_distance=0, max_len=0)
    dist = Levenshtein.distance(t, p)
    return TextScore(
        similarity=max(0.0, 1.0 - dist / max_len),
        edit_distance=dist,
        max_len=max_len,
    )


def relative_numeric_score(truth: Any, pred: Any) -> float:
    t = normalize_num(truth)
    p = normalize_num(pred)
    if t == 0.0 and p == 0.0:
        return 1.0
    if t == 0.0:
        return 0.0
    return max(0.0, 1.0 - abs(p - t) / abs(t))


def replace_image_url(node: Any, data_url: str) -> bool:
    replaced = False
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "url" and value == "{{receipt_image}}":
                node[key] = data_url
                replaced = True
            else:
                replaced = replace_image_url(value, data_url) or replaced
    elif isinstance(node, list):
        for item in node:
            replaced = replace_image_url(item, data_url) or replaced
    return replaced


def decode_model_content(content: str) -> dict[str, Any]:
    cleaned = content.strip()
    fenced = re.match(r"^```(?:json)?\s*([\s\S]*?)\s*```$", cleaned, re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start >= 0 and end > start:
        cleaned = cleaned[start : end + 1]
    parsed = json.loads(cleaned)
    if not isinstance(parsed, dict):
        raise ValueError("Model output JSON is not an object.")
    return parsed


def call_vision_model(
    image_path: Path, prompt_template: dict[str, Any], base_url: str, timeout: int
) -> dict[str, Any]:
    mime_type, _ = mimetypes.guess_type(image_path.name)
    if not mime_type:
        mime_type = "image/jpeg"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    data_url = f"data:{mime_type};base64,{b64}"

    payload = copy.deepcopy(prompt_template)
    if not replace_image_url(payload, data_url):
        raise ValueError("Placeholder {{receipt_image}} not found in prompt template.")

    url = f"{base_url.rstrip('/')}/v1/chat/completions"
    resp = requests.post(url, json=payload, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()

    choices = data.get("choices") or []
    if not choices:
        raise ValueError("Model returned empty choices.")
    content = choices[0].get("message", {}).get("content", "")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("Model returned empty message content.")
    return decode_model_content(content)


def align_items(
    truth_items: list[dict[str, Any]],
    pred_items: list[dict[str, Any]],
    *,
    ignore_whitespace: bool,
    case_sensitive: bool,
) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Greedily aligns predicted items to ground-truth items by item name."""
    candidates: list[tuple[float, int, int]] = []
    for ti, t_item in enumerate(truth_items):
        for pi, p_item in enumerate(pred_items):
            score = char_similarity(
                t_item.get("name", ""),
                p_item.get("name", ""),
                ignore_whitespace=ignore_whitespace,
                case_sensitive=case_sensitive,
            ).similarity
            candidates.append((score, ti, pi))

    candidates.sort(key=lambda x: x[0], reverse=True)
    used_t: set[int] = set()
    used_p: set[int] = set()
    matched: list[tuple[int, int]] = []

    for _, ti, pi in candidates:
        if ti not in used_t and pi not in used_p:
            used_t.add(ti)
            used_p.add(pi)
            matched.append((ti, pi))

    matched.sort(key=lambda pair: pair[0])
    missed = [i for i in range(len(truth_items)) if i not in used_t]
    extra = [i for i in range(len(pred_items)) if i not in used_p]
    return matched, missed, extra


def evaluate_receipt(
    truth: dict[str, Any],
    pred: dict[str, Any],
    *,
    ignore_whitespace: bool,
    case_sensitive: bool,
) -> dict[str, Any]:
    field_results: list[FieldResult] = []

    for field in TOP_TEXT_FIELDS:
        t_val = truth.get(field, "")
        p_val = pred.get(field, "")
        field_results.append(
            FieldResult(
                name=field,
                truth=t_val,
                pred=p_val,
                char_score=char_similarity(
                    t_val,
                    p_val,
                    ignore_whitespace=ignore_whitespace,
                    case_sensitive=case_sensitive,
                ),
            )
        )

    for field in TOP_NUMERIC_FIELDS:
        t_val = truth.get(field, 0)
        p_val = pred.get(field, 0)
        field_results.append(
            FieldResult(
                name=field,
                truth=format_num_str(t_val),
                pred=format_num_str(p_val),
                char_score=char_similarity(
                    format_num_str(t_val),
                    format_num_str(p_val),
                    ignore_whitespace=True,
                    case_sensitive=True,
                ),
                relative_score=relative_numeric_score(t_val, p_val),
            )
        )

    truth_items = truth.get("items") if isinstance(truth.get("items"), list) else []
    pred_items = pred.get("items") if isinstance(pred.get("items"), list) else []
    matched, missed, extra = align_items(
        truth_items,
        pred_items,
        ignore_whitespace=ignore_whitespace,
        case_sensitive=case_sensitive,
    )

    item_details: list[dict[str, Any]] = []
    pair_char_scores: list[float] = []
    pair_rel_scores: list[float] = []

    for ti, pi in matched:
        t_item = truth_items[ti]
        p_item = pred_items[pi]
        name_score = char_similarity(
            t_item.get("name", ""),
            p_item.get("name", ""),
            ignore_whitespace=ignore_whitespace,
            case_sensitive=case_sensitive,
        )
        num_chars: list[float] = []
        num_rels: list[float] = []
        num_fields: dict[str, dict[str, Any]] = {}
        for nf in ITEM_NUMERIC_FIELDS:
            t_num = t_item.get(nf, 0)
            p_num = p_item.get(nf, 0)
            cs = char_similarity(
                format_num_str(t_num),
                format_num_str(p_num),
                ignore_whitespace=True,
                case_sensitive=True,
            )
            rs = relative_numeric_score(t_num, p_num)
            num_chars.append(cs.similarity)
            num_rels.append(rs)
            num_fields[nf] = {
                "truth": format_num_str(t_num),
                "pred": format_num_str(p_num),
                "char_sim": cs.similarity,
                "edit_dist": cs.edit_distance,
                "rel_sim": rs,
            }

        item_char_avg = (name_score.similarity + sum(num_chars)) / (1 + len(num_chars))
        item_rel_avg = (name_score.similarity + sum(num_rels)) / (1 + len(num_rels))
        pair_char_scores.append(item_char_avg)
        pair_rel_scores.append(item_rel_avg)

        item_details.append(
            {
                "truth_name": t_item.get("name", ""),
                "pred_name": p_item.get("name", ""),
                "name_char_sim": name_score.similarity,
                "name_edit_dist": name_score.edit_distance,
                "fields": num_fields,
                "char_avg": item_char_avg,
                "rel_avg": item_rel_avg,
            }
        )

    total_slots = max(len(truth_items), len(pred_items))
    if total_slots == 0:
        items_char_score = 1.0
        items_rel_score = 1.0
    else:
        items_char_score = sum(pair_char_scores) / total_slots
        items_rel_score = sum(pair_rel_scores) / total_slots

    top_char_scores = [f.char_score.similarity for f in field_results]
    top_rel_scores = [
        f.relative_score if f.relative_score is not None else f.char_score.similarity
        for f in field_results
    ]

    overall_char = (sum(top_char_scores) + items_char_score) / (len(top_char_scores) + 1)
    overall_rel = (sum(top_rel_scores) + items_rel_score) / (len(top_rel_scores) + 1)

    return {
        "fields": field_results,
        "items": {
            "truth_count": len(truth_items),
            "pred_count": len(pred_items),
            "matched": item_details,
            "missed": [truth_items[i].get("name", "") for i in missed],
            "extra": [pred_items[i].get("name", "") for i in extra],
            "char_score": items_char_score,
            "rel_score": items_rel_score,
        },
        "overall_char": overall_char,
        "overall_rel": overall_rel,
    }


def format_pct(score: float) -> str:
    return f"{score * 100:5.1f}%"


def format_case_report(name: str, result: dict[str, Any], numeric_mode: str) -> str:
    lines: list[str] = [f"=== {name} ==="]
    for fr in result["fields"]:
        cs = fr.char_score
        if fr.relative_score is None:
            score_str = f"char {format_pct(cs.similarity)} (wrong={cs.edit_distance})"
        elif numeric_mode == "char":
            score_str = f"char {format_pct(cs.similarity)} (wrong={cs.edit_distance})"
        elif numeric_mode == "relative":
            score_str = f"rel  {format_pct(fr.relative_score)}"
        else:
            score_str = (
                f"char {format_pct(cs.similarity)} (wrong={cs.edit_distance}) | "
                f"rel {format_pct(fr.relative_score)}"
            )
        lines.append(f"  {fr.name:<15} {score_str} | truth={fr.truth!r} | pred={fr.pred!r}")

    items_info = result["items"]
    lines.append(
        f"  items ({items_info['pred_count']}/{items_info['truth_count']}): "
        f"char {format_pct(items_info['char_score'])}"
        + (
            f" | rel {format_pct(items_info['rel_score'])}"
            if numeric_mode in ("relative", "both")
            else ""
        )
    )
    for item in items_info["matched"]:
        qty_f = item["fields"]["qty"]
        price_f = item["fields"]["price"]
        tot_f = item["fields"]["total"]
        lines.append(
            f"    - {item['truth_name']!r} -> {item['pred_name']!r} "
            f"[name={format_pct(item['name_char_sim'])}, wrong={item['name_edit_dist']}] | "
            f"qty:{qty_f['pred']}/{qty_f['truth']} "
            f"price:{price_f['pred']}/{price_f['truth']} "
            f"total:{tot_f['pred']}/{tot_f['truth']}"
        )
    if items_info["missed"]:
        lines.append(f"    ! missed items: {items_info['missed']}")
    if items_info["extra"]:
        lines.append(f"    ! extra items:  {items_info['extra']}")

    if numeric_mode == "char":
        lines.append(f"  OVERALL (char):     {format_pct(result['overall_char'])}")
    elif numeric_mode == "relative":
        lines.append(f"  OVERALL (relative): {format_pct(result['overall_rel'])}")
    else:
        lines.append(
            f"  OVERALL: char={format_pct(result['overall_char'])} | "
            f"rel={format_pct(result['overall_rel'])}"
        )
    return "\n".join(lines)


def format_summary_report(
    case_results: list[tuple[str, dict[str, Any]]],
    total_cases: int,
    numeric_mode: str,
) -> str:
    avg_char = sum(r["overall_char"] for _, r in case_results) / len(case_results)
    avg_rel = sum(r["overall_rel"] for _, r in case_results) / len(case_results)
    lines: list[str] = [
        "=== SUMMARY ===",
        f"  Cases evaluated: {len(case_results)}/{total_cases}",
    ]
    for stem, res in case_results:
        if numeric_mode == "char":
            lines.append(f"  - {stem}: char={format_pct(res['overall_char'])}")
        elif numeric_mode == "relative":
            lines.append(f"  - {stem}: rel={format_pct(res['overall_rel'])}")
        else:
            lines.append(
                f"  - {stem}: char={format_pct(res['overall_char'])} | "
                f"rel={format_pct(res['overall_rel'])}"
            )

    if numeric_mode == "char":
        lines.append(f"  Mean accuracy (char):     {format_pct(avg_char)}")
    elif numeric_mode == "relative":
        lines.append(f"  Mean accuracy (relative): {format_pct(avg_rel)}")
    else:
        lines.append(
            f"  Mean accuracy: char={format_pct(avg_char)} | "
            f"rel={format_pct(avg_rel)}"
        )
    return "\n".join(lines)


def discover_cases(cases_dir: Path) -> list[tuple[str, Path, Path]]:
    json_files = {p.stem: p for p in sorted(cases_dir.glob("*.json"))}
    cases: list[tuple[str, Path, Path]] = []
    for stem, json_path in json_files.items():
        img_path = next(
            (
                p
                for p in sorted(cases_dir.glob(f"{stem}.*"))
                if p.suffix.lower() in IMAGE_EXTENSIONS
            ),
            None,
        )
        if img_path is not None:
            cases.append((stem, img_path, json_path))
    return cases


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    default_prompt = script_dir.parent / "billin" / "assets" / "prompts" / "receipt_extraction.json"

    parser = argparse.ArgumentParser(description="Evaluate BillIn vision model accuracy.")
    parser.add_argument(
        "--cases-dir",
        type=Path,
        default=script_dir / "cases",
        help="Folder with <name>.<img_ext> and <name>.json pairs (default: accuracy_test/cases).",
    )
    parser.add_argument(
        "--base-url",
        default="http://localhost:9931",
        help="llama.cpp server base URL (default: http://localhost:9931).",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        default=default_prompt,
        help="Path to receipt_extraction.json prompt template.",
    )
    parser.add_argument(
        "--numeric-mode",
        choices=("char", "relative", "both"),
        default="char",
        help="How numeric fields are scored: char (default), relative, or both.",
    )
    parser.add_argument(
        "--ignore-whitespace",
        action="store_true",
        help="Strip all whitespace before comparing text characters.",
    )
    parser.add_argument(
        "--case-sensitive",
        action="store_true",
        help="Make text character comparison case-sensitive.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=script_dir / "results",
        help="Directory to save per-case <name>.txt and overall.txt (default: accuracy_test/results).",
    )
    parser.add_argument(
        "--no-save-results",
        action="store_true",
        help="Do not write .txt result files.",
    )
    parser.add_argument(
        "--save-predictions",
        type=Path,
        default=None,
        help="Optional directory to save raw model JSON outputs per case.",
    )
    parser.add_argument(
        "--from-predictions",
        type=Path,
        default=None,
        help="Score saved prediction JSONs from this directory instead of calling the model.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=300,
        help="HTTP request timeout in seconds (default: 300).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if not args.cases_dir.exists():
        print(f"Cases directory not found: {args.cases_dir}", file=sys.stderr)
        return 1

    cases = discover_cases(args.cases_dir)
    if not cases:
        print(
            f"No image + JSON pairs found in {args.cases_dir}. "
            "Add e.g. receipt1.jpg and receipt1.json.",
            file=sys.stderr,
        )
        return 1

    prompt_template: dict[str, Any] | None = None
    if args.from_predictions is None:
        if not args.prompt_file.exists():
            print(f"Prompt file not found: {args.prompt_file}", file=sys.stderr)
            return 1
        prompt_template = json.loads(args.prompt_file.read_text(encoding="utf-8"))

    if args.save_predictions:
        args.save_predictions.mkdir(parents=True, exist_ok=True)
    if not args.no_save_results:
        args.results_dir.mkdir(parents=True, exist_ok=True)

    case_results: list[tuple[str, dict[str, Any]]] = []
    for stem, img_path, truth_path in cases:
        truth = json.loads(truth_path.read_text(encoding="utf-8"))
        try:
            if args.from_predictions is not None:
                pred_path = args.from_predictions / f"{stem}.json"
                pred = json.loads(pred_path.read_text(encoding="utf-8"))
            else:
                assert prompt_template is not None
                pred = call_vision_model(img_path, prompt_template, args.base_url, args.timeout)
                if args.save_predictions is not None:
                    (args.save_predictions / f"{stem}.json").write_text(
                        json.dumps(pred, indent=2, ensure_ascii=False), encoding="utf-8"
                    )
        except Exception as exc:
            err_text = f"=== {stem} ===\n  ERROR: {exc}\n"
            print(f"\n{err_text}", file=sys.stderr, end="")
            if not args.no_save_results:
                (args.results_dir / f"{stem}.txt").write_text(err_text, encoding="utf-8")
            continue

        res = evaluate_receipt(
            truth,
            pred,
            ignore_whitespace=args.ignore_whitespace,
            case_sensitive=args.case_sensitive,
        )
        case_results.append((stem, res))
        report_text = format_case_report(stem, res, args.numeric_mode)
        print(f"\n{report_text}")
        if not args.no_save_results:
            (args.results_dir / f"{stem}.txt").write_text(report_text + "\n", encoding="utf-8")

    if not case_results:
        return 1

    summary_text = format_summary_report(case_results, len(cases), args.numeric_mode)
    print(f"\n{summary_text}")
    if not args.no_save_results:
        (args.results_dir / "overall.txt").write_text(summary_text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
