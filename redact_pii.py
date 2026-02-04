#!/usr/bin/env python3
"""
PII Redactor for interview transcripts (regex + optional Stanza NER + LLM audit).

Key behaviors:
- Line-first chunking (robust for transcripts)
- Regex redaction (EMAIL/SSN/DOB/IP/URL/PHONE)
- Optional Stanza NER redaction (PERSON/ORG/LOC/GPE/FAC)
- LLM audit pass ENABLED BY DEFAULT (disable via --no-audit)
- Writes redacted text + per-sentence JSON to output directory
- Never prints raw leaked PII values to logs
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


# ----------------------------
# Core span primitives
# ----------------------------


@dataclass(frozen=True)
class Span:
    start: int
    end: int
    repl: str


def merge_and_dedupe_spans(spans: List[Span]) -> List[Span]:
    """Sort, merge overlaps, and keep deterministic replacements (earliest wins)."""
    if not spans:
        return []

    spans_sorted = sorted(spans, key=lambda s: (s.start, s.end))
    out: List[Span] = []
    cur = spans_sorted[0]

    for sp in spans_sorted[1:]:
        if sp.start <= cur.end:  # overlap or touch
            # extend the current span to cover overlap; keep cur.repl
            cur = Span(cur.start, max(cur.end, sp.end), cur.repl)
        else:
            out.append(cur)
            cur = sp

    out.append(cur)
    return out


def apply_spans(text: str, spans: List[Span]) -> str:
    """Apply spans safely (must apply from end to start)."""
    if not spans:
        return text

    spans = merge_and_dedupe_spans(spans)

    # Apply from end -> start to preserve offsets
    out = text
    for sp in sorted(spans, key=lambda s: (s.start, s.end), reverse=True):
        if sp.start < 0 or sp.end > len(out) or sp.start >= sp.end:
            continue
        out = out[: sp.start] + sp.repl + out[sp.end :]
    return out


# ----------------------------
# Regex patterns (structured PII)
# ----------------------------

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
DOB_RE = re.compile(
    r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}[/-]\d{1,2}[/-]\d{1,2})\b"
)
IP_RE = re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")
URL_RE = re.compile(r"\bhttps?://[^\s]+|\bwww\.[^\s]+\b")
PHONE_RE = re.compile(
    r"""
    (?:
        (?:\+?1\s*(?:[.-]\s*)?)?
        (?:\(\s*\d{3}\s*\)|\d{3})
        \s*(?:[.-]\s*)?
        \d{3}
        \s*(?:[.-]\s*)?
        \d{4}
    )
    """,
    re.VERBOSE,
)

PLACEHOLDER_RE = re.compile(r"\[\[[A-Z0-9_]+\]\]")


# ----------------------------
# Line-first chunking (robust for transcripts)
# ----------------------------


def split_into_units(text: str) -> List[Tuple[str, str]]:
    """Split into (unit, delimiter) pairs preserving '\\n' delimiters (line-first)."""
    parts = re.split(r"(\n)", text)
    units: List[Tuple[str, str]] = []
    i = 0
    while i < len(parts):
        content = parts[i]
        delim = parts[i + 1] if i + 1 < len(parts) else ""
        units.append((content, delim))
        i += 2
    return units


def force_split_unit(unit: Tuple[str, str], max_chars: int) -> List[Tuple[str, str]]:
    """Hard-split a single unit if it exceeds max_chars, preserving delimiter on last segment."""
    content, delim = unit
    if len(content) + len(delim) <= max_chars:
        return [unit]

    pieces: List[Tuple[str, str]] = []
    start = 0
    while start < len(content):
        end = min(start + max_chars, len(content))
        pieces.append((content[start:end], ""))  # delimiter applied only on last piece
        start = end

    last_content, _ = pieces[-1]
    pieces[-1] = (last_content, delim)
    return pieces


def pack_units_into_chunks(
    units: List[Tuple[str, str]], max_chars: int
) -> List[List[Tuple[str, str]]]:
    chunks: List[List[Tuple[str, str]]] = []
    cur: List[Tuple[str, str]] = []
    cur_size = 0

    for unit in units:
        for sub in force_split_unit(unit, max_chars):
            u, d = sub
            size = len(u) + len(d)

            if not cur:
                cur = [sub]
                cur_size = size
                continue

            if cur_size + size > max_chars:
                chunks.append(cur)
                cur = [sub]
                cur_size = size
            else:
                cur.append(sub)
                cur_size += size

    if cur:
        chunks.append(cur)

    return chunks


def assemble_chunk(chunk: List[Tuple[str, str]]) -> str:
    return "".join(u + d for u, d in chunk)


# ----------------------------
# Regex-based redaction (structured PII)
# ----------------------------


def regex_spans(text: str) -> List[Span]:
    spans: List[Span] = []

    for m in EMAIL_RE.finditer(text):
        spans.append(Span(m.start(), m.end(), "[[EMAIL]]"))

    for m in SSN_RE.finditer(text):
        spans.append(Span(m.start(), m.end(), "[[SSN]]"))

    for m in DOB_RE.finditer(text):
        spans.append(Span(m.start(), m.end(), "[[DOB]]"))

    for m in IP_RE.finditer(text):
        spans.append(Span(m.start(), m.end(), "[[IP]]"))

    for m in URL_RE.finditer(text):
        spans.append(Span(m.start(), m.end(), "[[URL]]"))

    # Phone last to reduce collisions
    for m in PHONE_RE.finditer(text):
        if (m.end() - m.start()) >= 10:
            spans.append(Span(m.start(), m.end(), "[[PHONE]]"))

    return merge_and_dedupe_spans(spans)


# ----------------------------
# Stanza NER redaction (semantic PII)
# ----------------------------

NER_TO_BASE = {
    "PERSON": "NAME",
    "ORG": "ORG",
    "GPE": "LOCATION",
    "LOC": "LOCATION",
    "FAC": "LOCATION",
}


def build_stanza_pipeline(use_gpu: bool = False):
    import stanza

    # Avoid always downloading; try pipeline first, download only if needed.
    try:
        _ = stanza.Pipeline(
            lang="en",
            processors="tokenize,ner",
            use_gpu=use_gpu,
            verbose=False,
        )
    except Exception:
        stanza.download("en", processors="tokenize,ner", verbose=False)

    return stanza.Pipeline(
        lang="en",
        processors="tokenize,ner",
        use_gpu=use_gpu,
        verbose=False,
    )


def filter_overlapping_with_placeholders(spans: List[Span], text: str) -> List[Span]:
    protected = [(m.start(), m.end()) for m in PLACEHOLDER_RE.finditer(text)]

    def overlaps(sp: Span) -> bool:
        for s, e in protected:
            if not (sp.end <= s or sp.start >= e):
                return True
        return False

    return [sp for sp in spans if not overlaps(sp)]


def stanza_spans(text: str, nlp) -> List[Span]:
    doc = nlp(text)
    spans: List[Span] = []
    for ent in doc.ents:
        base = NER_TO_BASE.get(ent.type)
        if not base:
            continue
        spans.append(Span(ent.start_char, ent.end_char, f"[[{base}]]"))
    return merge_and_dedupe_spans(spans)


# ----------------------------
# Optional: consistent placeholder mapping per file (chunk-local unless you persist mapping)
# ----------------------------


def _base_of_placeholder(ph: str) -> str:
    # expects [[NAME]] / [[ORG]] / [[LOCATION]] ...
    if ph.startswith("[[") and ph.endswith("]]") and len(ph) >= 5:
        return ph[2:-2]
    return ph


def apply_consistent_mapping(original_text: str, spans: List[Span]) -> List[Span]:
    """Convert [[NAME]] -> [[NAME_1]] consistently per unique entity string (within this text/chunk)."""
    counters: Dict[str, int] = {}
    mapping: Dict[Tuple[str, str], str] = {}

    out: List[Span] = []
    for sp in spans:
        base = _base_of_placeholder(sp.repl)
        if base not in ("NAME", "ORG", "LOCATION"):
            out.append(sp)
            continue

        surface = original_text[sp.start : sp.end]
        key = (base, surface)

        if key not in mapping:
            counters[base] = counters.get(base, 0) + 1
            mapping[key] = f"[[{base}_{counters[base]}]]"

        out.append(Span(sp.start, sp.end, mapping[key]))

    return out


# ----------------------------
# Chunk redaction pipeline
# ----------------------------


def redact_chunk(chunk_text: str, nlp, consistent_ids: bool) -> str:
    # 1) Regex redaction first
    rx = regex_spans(chunk_text)
    text2 = apply_spans(chunk_text, rx)

    # 2) NER spans on already scrubbed text
    ner = stanza_spans(text2, nlp)
    ner = filter_overlapping_with_placeholders(ner, text2)

    # 3) Optional consistent IDs (computed from text2 because spans refer to text2 indices)
    if consistent_ids:
        ner = apply_consistent_mapping(text2, ner)

    # 4) Apply NER spans
    return apply_spans(text2, ner)


def redact_text_local(
    text: str,
    nlp,
    chunk_size: int = 4000,
    consistent_ids: bool = False,
) -> str:
    units = split_into_units(text)
    chunks = pack_units_into_chunks(units, max_chars=chunk_size)
    out: List[str] = []
    for ch in chunks:
        out.append(redact_chunk(assemble_chunk(ch), nlp, consistent_ids))
    return "".join(out)


# ----------------------------
# Selective audit (span-based, safe)
# ----------------------------


@dataclass
class PIIFixSpan:
    pii_type: str
    value: str
    start: int
    end: int
    replacement: str


ADDRESS_RE = re.compile(
    r"\b\d{1,5}\s+[A-Z][a-zA-Z]*(?:\s+[A-Z][a-zA-Z]*)*\s+"
    r"(?:Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Drive|Dr|Lane|Ln|Way|Court|Ct|Terrace|Ter|Place|Pl)\b",
    re.IGNORECASE,
)

MEDICAL_HINT_RE = re.compile(
    r"\b(diagnosed|diagnosis|medication|prescription|mg\b|doctor|clinic|hospital|therapy|ssri|opioid)\b",
    re.IGNORECASE,
)


def looks_like_potential_leak(text: str) -> bool:
    """Heuristic: audit if any potential PII patterns remain after redaction."""
    if (
        EMAIL_RE.search(text)
        or SSN_RE.search(text)
        or DOB_RE.search(text)
        or IP_RE.search(text)
        or URL_RE.search(text)
        or PHONE_RE.search(text)
    ):
        return True

    if ADDRESS_RE.search(text):
        return True

    if MEDICAL_HINT_RE.search(text):
        return True

    name_indicators = re.search(
        r"(?:Dr\.?|Mr\.?|Mrs\.?|Ms\.?|my\s+(?:sister|brother|wife|husband|mother|father|son|daughter))\s+[A-Z][a-z]+",
        text,
    )
    if name_indicators:
        return True

    if re.search(r"\b[A-Z]{1,4}[-]?\d{4,}\b", text):
        return True

    if re.search(r"\b\d{9}\b", text):  # 9-digit routing numbers
        return True

    return False


def audit_and_fix_pii_selective_span(
    text: str,
    chunk_size: int = 2000,
    model: str = "gpt-4.1-mini",
) -> Tuple[str, List[PIIFixSpan], int]:
    """Audit only suspicious chunks. Returns fixed_text, fixes, audited_chunks."""
    try:
        from openai import OpenAI
    except Exception as e:
        raise RuntimeError(
            "OpenAI SDK not available. Install `openai` to use audit."
        ) from e

    client = OpenAI()
    fixes: List[PIIFixSpan] = []
    audited_chunks = 0

    units = split_into_units(text)
    chunks = pack_units_into_chunks(units, max_chars=chunk_size)

    system_msg = """You are a PII auditor. You will be given a REDACTED transcript chunk.

Task:
- Identify any leaked/missed PII still present in the chunk.
- Return span-based fixes ONLY (character offsets within THIS CHUNK), so fixes can be applied deterministically.

The text may contain placeholders like [[NAME]], [[EMAIL]], [[PHONE]], [[SSN]], [[DOB]], [[ORG]], [[LOCATION]], [[ID]], [[ACCOUNT]], [[MEDICAL]].

PII TYPES TO DETECT (be thorough!):
- Names of people (even partial, nicknames, or informal references like "my wife Jenny")
- Driver's license numbers (e.g., D-1234-5678-9012)
- Employee IDs (e.g., HVS-1234, EMP-5678)
- Bank account numbers (full or partial, e.g., "ends in 7743")
- Routing numbers (9-digit numbers like 021000021)
- Credit card numbers (full or partial)
- Medical conditions, medications, doctor names
- Passport numbers, national ID numbers
- Street addresses (e.g., 742 Evergreen Terrace)
- Any other identifying numbers or codes

If NO leaked PII is found, output NOTHING (empty response).

If leaked PII IS found, output a JSON array of objects, each containing:
- "type": PII category (NAME, PHONE, EMAIL, ADDRESS, SSN, DOB, DRIVERS_LICENSE, EMPLOYEE_ID, BANK_ACCOUNT, ROUTING_NUMBER, MEDICAL, ORG, LOCATION, ID)
- "value": the leaked PII value as it appears
- "start": integer start char offset (0-based, inclusive) in THIS CHUNK
- "end": integer end char offset (0-based, exclusive) in THIS CHUNK
- "replacement": placeholder like [[NAME]], [[DRIVERS_LICENSE]], [[EMPLOYEE_ID]], [[BANK_ACCOUNT]], [[ROUTING_NUMBER]], [[MEDICAL]], [[ADDRESS]], etc.

Rules:
- Offsets must match EXACTLY the leaked substring in the chunk.
- Do not rewrite text beyond replacing the leaked span with replacement.
- Be aggressive about flagging potential PII - it's better to over-redact than miss something.
"""

    fixed_chunks: List[str] = []

    for ch in chunks:
        chunk_text = assemble_chunk(ch)

        if not looks_like_potential_leak(chunk_text):
            fixed_chunks.append(chunk_text)
            continue

        audited_chunks += 1

        resp = client.chat.completions.create(
            model=model,
            temperature=0,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": chunk_text},
            ],
        )

        content = (resp.choices[0].message.content or "").strip()
        if not content:
            fixed_chunks.append(chunk_text)
            continue

        # Parse fixes
        try:
            arr = json.loads(content)
        except json.JSONDecodeError:
            fixed_chunks.append(chunk_text)
            continue

        if not isinstance(arr, list):
            fixed_chunks.append(chunk_text)
            continue

        span_fixes: List[Span] = []
        for item in arr:
            if not isinstance(item, dict):
                continue
            try:
                fx = PIIFixSpan(
                    pii_type=str(item.get("type", "PII")),
                    value=str(item.get("value", "")),
                    start=int(item.get("start")),
                    end=int(item.get("end")),
                    replacement=str(item.get("replacement", "[[PII]]")),
                )
            except Exception:
                continue

            # Validate span correctness against chunk text (must match value)
            if fx.start < 0 or fx.end > len(chunk_text) or fx.start >= fx.end:
                continue
            if fx.value and chunk_text[fx.start : fx.end] != fx.value:
                continue

            fixes.append(fx)
            span_fixes.append(Span(fx.start, fx.end, fx.replacement))

        fixed_chunks.append(apply_spans(chunk_text, span_fixes))

    return "".join(fixed_chunks), fixes, audited_chunks


# ----------------------------
# Sentence export
# ----------------------------


def split_into_sentences(text: str, nlp) -> List[str]:
    """Split text into sentences using Stanza tokenizer (if available)."""
    if nlp is None:
        sentences = re.split(r"(?<=[.!?])\s+", text)
        return [s.strip() for s in sentences if s.strip()]

    doc = nlp(text)
    sentences: List[str] = []
    for sent in doc.sentences:
        sentences.append(sent.text)
    return sentences


def write_sentences_json(
    sentences: List[str],
    output_dir: str,
    base_name: str,
    audit_fixes: Optional[List[PIIFixSpan]] = None,
) -> str:
    """Write each sentence as JSON. If audit_fixes provided, mark sentences containing replacements."""
    os.makedirs(output_dir, exist_ok=True)

    audit_replacements: Dict[str, List[str]] = {}
    if audit_fixes:
        for fix in audit_fixes:
            audit_replacements.setdefault(fix.replacement, []).append(fix.pii_type)

    output_data = []
    flagged_sentences = []

    for idx, sentence in enumerate(sentences):
        entry = {"index": idx, "sentence": sentence}

        if audit_replacements:
            found_types: List[str] = []
            for replacement, pii_types in audit_replacements.items():
                if replacement in sentence:
                    found_types.extend(pii_types)
            if found_types:
                entry["flagged"] = True
                entry["flagged_pii_types"] = sorted(set(found_types))
                flagged_sentences.append(entry.copy())

        output_data.append(entry)

    json_path = os.path.join(output_dir, f"{base_name}_sentences.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)

    if flagged_sentences:
        flagged_path = os.path.join(output_dir, f"{base_name}_flagged.json")
        with open(flagged_path, "w", encoding="utf-8") as f:
            json.dump(flagged_sentences, f, indent=2, ensure_ascii=False)
        print(f"Flagged sentences log: {flagged_path}", file=sys.stderr)

    return json_path


# ----------------------------
# LLM Final Check (per-sentence)
# ----------------------------


def llm_final_check_sentence(
    sentence: str,
    index: int,
    client,
    model: str = "gpt-4.1-mini",
) -> Optional[Dict]:
    """Send a single sentence to the LLM for final PII check."""
    system_msg = """You are a PII auditor performing a FINAL CHECK on individual sentences.

The sentence has already been through redaction. Placeholders like [[NAME]], [[EMAIL]], [[PHONE]], [[SSN]], [[DOB]], [[ORG]], [[LOCATION]] indicate already-redacted PII.

Your task: Find ANY remaining (leaked) PII that was NOT redacted.

PII to look for:
- Names of people (even partial names, nicknames, titles like "Dr. Smith")
- Dates of birth (in any format: "January 14, 1986", "1/14/86", etc.)
- Driver's license numbers (e.g., D-4829-1156-3302)
- Employee IDs (e.g., HVS-8842, EMP-1234)
- Bank account numbers (full or partial, e.g., "ends in 7743")
- Routing numbers (9-digit numbers like 021000021)
- Credit card numbers
- Medical conditions, medications, diagnoses
- Street addresses
- Any other identifying numbers or codes

If NO leaked PII found, respond with exactly: CLEAN

If leaked PII IS found, respond with JSON:
{"issues": [{"type": "PII_TYPE", "value": "the leaked value", "replacement": "[[PLACEHOLDER]]"}]}

Be thorough but avoid false positives on generic words."""

    try:
        resp = client.chat.completions.create(
            model=model,
            temperature=0,
            messages=[
                {"role": "system", "content": system_msg},
                {"role": "user", "content": f"Sentence #{index}: {sentence}"},
            ],
        )
        content = (resp.choices[0].message.content or "").strip()

        if content == "CLEAN":
            return None

        # Try to parse JSON response
        try:
            result = json.loads(content)
            if isinstance(result, dict) and "issues" in result:
                return {"index": index, "sentence": sentence, "issues": result["issues"]}
        except json.JSONDecodeError:
            # If not valid JSON but not CLEAN, flag for review
            if content and content != "CLEAN":
                return {"index": index, "sentence": sentence, "raw_response": content}
    except Exception as e:
        return {"index": index, "sentence": sentence, "error": str(e)}

    return None


def run_llm_final_check(
    json_path: str,
    output_path: Optional[str] = None,
    model: str = "gpt-4.1-mini",
) -> Tuple[List[Dict], int, int]:
    """
    Run LLM final check on each sentence in the JSON file.
    Returns: (issues_found, total_sentences, clean_sentences)
    """
    try:
        from openai import OpenAI
    except ImportError as e:
        raise RuntimeError("OpenAI SDK not available. Install `openai` to use final check.") from e

    client = OpenAI()

    with open(json_path, "r", encoding="utf-8") as f:
        sentences = json.load(f)

    issues_found: List[Dict] = []
    clean_count = 0
    total = len(sentences)

    print(f"Running LLM final check on {total} sentences...", file=sys.stderr)

    for item in sentences:
        idx = item.get("index", 0)
        sentence = item.get("sentence", "")

        print(f"  Checking sentence {idx + 1}/{total}...", file=sys.stderr, end="\r")

        result = llm_final_check_sentence(sentence, idx, client, model)

        if result:
            issues_found.append(result)
            print(f"  ⚠️  Issue found in sentence {idx}", file=sys.stderr)
        else:
            clean_count += 1

    print(f"\nFinal check complete: {clean_count}/{total} clean, {len(issues_found)} with issues", file=sys.stderr)

    if output_path and issues_found:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(issues_found, f, indent=2, ensure_ascii=False)
        print(f"Issues written to: {output_path}", file=sys.stderr)

    return issues_found, total, clean_count


def merge_final_redacted(
    sentences_path: str,
    issues_path: str,
    output_path: str,
) -> None:
    """
    Merge original sentences with LLM-detected issues to create fully redacted final output.
    """
    with open(sentences_path, "r", encoding="utf-8") as f:
        sentences = json.load(f)

    with open(issues_path, "r", encoding="utf-8") as f:
        issues = json.load(f)

    # Build a map of index -> list of (value, replacement)
    fixes_by_index: Dict[int, List[Tuple[str, str]]] = {}
    for issue in issues:
        idx = issue.get("index")
        if idx is None:
            continue
        if "issues" in issue:
            for iss in issue["issues"]:
                value = iss.get("value", "")
                replacement = iss.get("replacement", "[[PII]]")
                if value:
                    fixes_by_index.setdefault(idx, []).append((value, replacement))

    # Apply fixes to sentences
    merged = []
    for item in sentences:
        idx = item.get("index", 0)
        sentence = item.get("sentence", "")

        if idx in fixes_by_index:
            for value, replacement in fixes_by_index[idx]:
                sentence = sentence.replace(value, replacement)

        merged.append({"index": idx, "sentence": sentence})

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)

    print(f"Merged final written to: {output_path}", file=sys.stderr)
    print(f"  Total sentences: {len(merged)}", file=sys.stderr)
    print(f"  Sentences with additional redactions: {len(fixes_by_index)}", file=sys.stderr)


# ----------------------------
# File processing / CLI
# ----------------------------


def process_file(
    input_path: str,
    output_path: Optional[str],
    sentences_dir: str,
    nlp,
    regex_only: bool,
    chunk_size: int,
    consistent_ids: bool,
    audit_enabled: bool,
    audit_chunk_size: int,
    audit_model: str,
) -> Tuple[bool, List[str], int]:
    try:
        with open(input_path, "r", encoding="utf-8") as f:
            text = f.read()
    except (FileNotFoundError, IOError) as e:
        print(f"Error reading {input_path}: {e}", file=sys.stderr)
        return False, [], 0

    if regex_only:
        redacted = apply_spans(text, regex_spans(text))
    else:
        redacted = redact_text_local(
            text, nlp, chunk_size=chunk_size, consistent_ids=consistent_ids
        )

    findings: List[str] = []
    audited_chunks = 0
    audit_fixes: List[PIIFixSpan] = []

    if audit_enabled:
        redacted, audit_fixes, audited_chunks = audit_and_fix_pii_selective_span(
            redacted,
            chunk_size=audit_chunk_size,
            model=audit_model,
        )
        # IMPORTANT: do NOT log raw PII values
        findings = [
            f"{fx.pii_type} -> {fx.replacement} (len={fx.end - fx.start})"
            for fx in audit_fixes
        ]

    # Write redacted output
    if output_path:
        try:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(redacted)
        except IOError as e:
            print(f"Error writing {output_path}: {e}", file=sys.stderr)
            return False, findings, audited_chunks
    else:
        print(redacted)

    # Write sentences JSON next to outputs (or in provided sentences_dir)
    base_name = os.path.splitext(os.path.basename(input_path))[0]
    sentences = split_into_sentences(redacted, nlp)
    json_path = write_sentences_json(
        sentences,
        sentences_dir,
        base_name,
        audit_fixes=audit_fixes if audit_enabled else None,
    )
    print(f"Sentences JSON: {json_path}", file=sys.stderr)

    return True, findings, audited_chunks


def main():
    parser = argparse.ArgumentParser(
        description="Redact PII from interview transcripts (regex + Stanza NER + LLM audit by default)."
    )
    parser.add_argument("input_files", nargs="*", help="Input transcript file(s)")

    # Final check mode
    parser.add_argument(
        "--final-check",
        metavar="JSON_FILE",
        help="Run LLM final check on each sentence in the specified JSON file (e.g., out/interview_sentences.json)",
    )
    parser.add_argument(
        "--final-check-output",
        metavar="OUTPUT_FILE",
        help="Output file for final check issues (default: prints to stderr)",
    )
    parser.add_argument(
        "--merge-final",
        nargs=3,
        metavar=("SENTENCES_JSON", "ISSUES_JSON", "OUTPUT_JSON"),
        help="Merge sentences with LLM issues to create fully redacted final output",
    )

    parser.add_argument(
        "-o",
        "--output-dir",
        default=None,
        help="Output directory for redacted files (default: stdout for single file; otherwise writes alongside inputs)",
    )
    parser.add_argument(
        "--suffix",
        default="_redacted",
        help="Suffix for output filenames (default: _redacted)",
    )

    parser.add_argument(
        "--regex-only",
        action="store_true",
        help="Use only regex-based redaction (fastest, no NER)",
    )
    parser.add_argument("--gpu", action="store_true", help="Use GPU for Stanza NER")
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=4000,
        help="Max characters per chunk for local NER processing (default: 4000)",
    )
    parser.add_argument(
        "--consistent-ids",
        action="store_true",
        help="Use consistent entity placeholders within a chunk (e.g., [[NAME_1]]) for NER entities.",
    )

    # Audit: ENABLED BY DEFAULT; disable with --no-audit
    parser.add_argument(
        "--no-audit",
        action="store_true",
        help="Disable the LLM audit pass (default: audit enabled).",
    )
    parser.add_argument(
        "--audit-model",
        default="gpt-4.1-mini",
        help="Model to use for the audit pass (default: gpt-4.1-mini).",
    )
    parser.add_argument(
        "--audit-chunk-size",
        type=int,
        default=2000,
        help="Max characters per chunk for audit pass (default: 2000).",
    )

    parser.add_argument(
        "--sentences-dir",
        default=None,
        help="Directory for sentence JSON outputs (default: <output-dir>/out or ./out)",
    )

    args = parser.parse_args()

    # Handle merge-final mode
    if args.merge_final:
        sentences_json, issues_json, output_json = args.merge_final
        merge_final_redacted(sentences_json, issues_json, output_json)
        return

    # Handle final check mode
    if args.final_check:
        issues, total, clean = run_llm_final_check(
            args.final_check,
            output_path=args.final_check_output,
            model=args.audit_model,
        )
        if issues:
            print("\n=== ISSUES FOUND ===", file=sys.stderr)
            for issue in issues:
                print(f"\nSentence {issue['index']}:", file=sys.stderr)
                print(f"  Text: {issue['sentence'][:100]}...", file=sys.stderr)
                if "issues" in issue:
                    for iss in issue["issues"]:
                        print(f"  - {iss.get('type', 'PII')}: \"{iss.get('value', '')}\" -> {iss.get('replacement', '[[PII]]')}", file=sys.stderr)
                elif "raw_response" in issue:
                    print(f"  Raw: {issue['raw_response']}", file=sys.stderr)
                elif "error" in issue:
                    print(f"  Error: {issue['error']}", file=sys.stderr)
        return

    # Require input files for normal mode
    if not args.input_files:
        parser.error("input_files required unless using --final-check")

    audit_enabled = not args.no_audit
    if audit_enabled:
        print(
            f"Audit: ENABLED (model={args.audit_model}, chunk={args.audit_chunk_size})",
            file=sys.stderr,
        )
    else:
        print("Audit: DISABLED (--no-audit)", file=sys.stderr)

    nlp = None
    if not args.regex_only:
        print("Loading Stanza NER model...", file=sys.stderr)
        nlp = build_stanza_pipeline(use_gpu=args.gpu)
        print("Model loaded.", file=sys.stderr)

    # Determine sentences output directory
    if args.sentences_dir:
        sentences_dir = args.sentences_dir
    else:
        # If output-dir provided, place sentence JSON under output-dir/out
        # Else default to ./out
        if args.output_dir:
            sentences_dir = os.path.join(args.output_dir, "out")
        else:
            sentences_dir = "out"

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        os.makedirs(sentences_dir, exist_ok=True)

    total = len(args.input_files)
    success_count = 0

    for input_path in args.input_files:
        if args.output_dir:
            base = os.path.basename(input_path)
            name, ext = os.path.splitext(base)
            output_path = os.path.join(args.output_dir, f"{name}{args.suffix}{ext}")
        elif total == 1:
            output_path = None
        else:
            name, ext = os.path.splitext(input_path)
            output_path = f"{name}{args.suffix}{ext}"

        ok, findings, audited_chunks = process_file(
            input_path=input_path,
            output_path=output_path,
            sentences_dir=sentences_dir,
            nlp=nlp,
            regex_only=args.regex_only,
            chunk_size=args.chunk_size,
            consistent_ids=args.consistent_ids,
            audit_enabled=audit_enabled,
            audit_chunk_size=args.audit_chunk_size,
            audit_model=args.audit_model,
        )

        if not ok:
            continue

        success_count += 1
        if output_path:
            print(f"Redacted: {input_path} -> {output_path}", file=sys.stderr)

        if audit_enabled:
            print(f"Audit ran on {audited_chunks} chunk(s).", file=sys.stderr)
            if findings:
                print(f"⚠️  AUDIT FIXES for {input_path}:", file=sys.stderr)
                for fnd in findings:
                    print(f"   {fnd}", file=sys.stderr)
            else:
                print(f"✓ Audit passed (no leaks found): {input_path}", file=sys.stderr)
        else:
            print(f"Audit skipped: {input_path}", file=sys.stderr)

    if total > 1:
        print(f"\nProcessed {success_count}/{total} files", file=sys.stderr)


if __name__ == "__main__":
    main()
