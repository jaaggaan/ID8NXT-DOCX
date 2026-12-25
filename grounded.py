#!/usr/bin/env python3
"""Grounded or not? A small, deterministic claim checker.

Given a reference document and an AI-generated answer, split the answer into
claims (sentences) and label each one:
  - supported:    the reference backs the claim's content, numbers and polarity
  - in-between:   partially backed, or the reference is related but incomplete
  - not supported: no good evidence, a number mismatch, or a polarity flip

No API key, no network, no dependencies. The point is a transparent baseline:
every verdict shows the evidence sentence and the signals behind it, so a
human can audit *why* the checker decided what it decided.
"""
import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, asdict

STOP = set("""a an the and or but if then else of at by for with about into through
after over between out against during without before under around among is are was
were be been being have has had do does did will would shall should can could may
might must i you he she it we they this that these those as to in on from""".split())

NEGATIONS = {"not", "no", "never", "none", "cannot", "can't", "won't", "isn't",
             "aren't", "wasn't", "weren't", "doesn't", "don't", "didn't",
             "without", "unable", "fails", "failed", "refuses", "refused"}

HEDGES = {"may", "might", "could", "possibly", "probably", "likely", "perhaps",
          "sometimes", "often", "usually", "generally", "around", "about",
          "approximately", "roughly", "nearly", "almost"}


def split_sentences(text):
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])", text)
    return [p.strip() for p in parts if len(p.strip()) > 2]


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
            if t not in STOP and len(t) > 1]


def numbers(text):
    """Numbers with simple normalisation: 1,000 -> 1000, 25% -> 25, ₹9 -> 9."""
    out = []
    for raw in re.findall(r"\d[\d,]*(?:\.\d+)?", text):
        value = float(raw.replace(",", ""))
        out.append(int(value) if value == int(value) else value)
    return out


def numbers_with_units(text):
    """Pair each number with the word right after it: "5 books" -> (5, "book").

    The unit is what stops "14 books" from matching "14 days". A number with no
    following word (e.g. at the end of a sentence) gets unit None.
    """
    out = []
    for m in re.finditer(r"(\d[\d,]*(?:\.\d+)?)\s*%?\s*([A-Za-z]+)?", text):
        value = float(m.group(1).replace(",", ""))
        value = int(value) if value == int(value) else value
        unit = m.group(2).lower() if m.group(2) else None
        if unit is not None:
            unit = stem(SYNONYMS.get(unit, unit))
        out.append((value, unit))
    return out


def number_supported(value, unit, evidence_pairs):
    for ev_value, ev_unit in evidence_pairs:
        if ev_value == value and (unit is None or ev_unit is None or unit == ev_unit):
            return True
    return False


def stem(word):
    for suffix in ("ing", "edly", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    return word


SYNONYMS = {"every": "each", "carries": "has", "carry": "has", "opens": "open",
            "closes": "close", "simulates": "tests", "predicts": "scores"}

def content_set(text):
    words = [SYNONYMS.get(t, t) for t in tokens(text)]
    return {stem(t) for t in words
            if t not in STOP and not t.replace(".", "").isdigit()}


@dataclass
class ClaimResult:
    claim: str
    verdict: str            # supported | in-between | not supported
    score: float            # evidence overlap, 0..1
    evidence: str           # best-matching reference sentence ("" if none)
    reasons: list


def check_claim(claim, ref_sentences, ref_sets):
    claim_set = content_set(claim)
    claim_numbers = numbers(claim)
    claim_negated = bool(set(re.findall(r"[a-z']+", claim.lower())) & NEGATIONS)
    claim_hedged = bool(set(re.findall(r"[a-z']+", claim.lower())) & HEDGES)

    best_idx, best_score = -1, 0.0
    for i, ref_set in enumerate(ref_sets):
        if not claim_set or not ref_set:
            continue
        overlap = len(claim_set & ref_set) / len(claim_set)
        if overlap > best_score:
            best_idx, best_score = i, overlap

    evidence = ref_sentences[best_idx] if best_idx >= 0 else ""
    reasons = [f"content overlap with best evidence: {best_score:.0%}"]

    # Number check: every number in the claim must appear in the *evidence*
    # sentence, not just anywhere in the reference.
    # The unit after the number must match too, so "14 books" does not match
    # "14 days" even though both sit in the same evidence sentence.
    evidence_pairs = numbers_with_units(evidence)
    missing_numbers = [f"{n} {u}" if u else n
                       for n, u in numbers_with_units(claim)
                       if not number_supported(n, u, evidence_pairs)]
    if claim_numbers and not missing_numbers:
        reasons.append("all numbers in the claim appear in the evidence sentence")
    elif missing_numbers:
        reasons.append(f"numbers not found in the evidence sentence: {missing_numbers}")

    # Polarity check against the evidence sentence.
    evidence_negated = bool(
        set(re.findall(r"[a-z']+", evidence.lower())) & NEGATIONS)
    polarity_flip = claim_negated != evidence_negated and best_score >= 0.4
    if polarity_flip:
        reasons.append("negation differs from the evidence sentence (polarity flip)")

    if claim_hedged:
        reasons.append("claim is hedged, so it asserts less than a flat statement")

    # Verdict rules, in order of severity.
    if best_score < 0.25:
        verdict = "not supported"
        reasons.append("no reference sentence covers this claim")
    elif missing_numbers:
        verdict = "not supported"
        reasons.append("a figure in the claim contradicts or is absent from the reference")
    elif polarity_flip:
        verdict = "not supported"
    elif best_score >= 0.65 and not missing_numbers:
        verdict = "supported"
    elif best_score >= 0.4:
        verdict = "in-between"
        reasons.append("reference is related but does not cover the whole claim")
    else:
        verdict = "in-between" if claim_hedged else "not supported"
        reasons.append("evidence covers too little of the claim")

    return ClaimResult(claim=claim, verdict=verdict, score=round(best_score, 3),
                       evidence=evidence, reasons=reasons)


def check(reference_text, answer_text):
    ref_sentences = split_sentences(reference_text)
    ref_sets = [content_set(s) for s in ref_sentences]
    claims = split_sentences(answer_text)
    results = [check_claim(c, ref_sentences, ref_sets) for c in claims]
    counts = {"supported": 0, "in-between": 0, "not supported": 0}
    for r in results:
        counts[r.verdict] += 1
    total = len(results) or 1
    return {
        "summary": {
            "claims": len(results),
            **counts,
            "groundedness": round(counts["supported"] / total, 3),
        },
        "claims": [asdict(r) for r in results],
    }


def render_markdown(report):
    s = report["summary"]
    lines = [
        "# Grounded or not?",
        "",
        f"**{s['supported']}/{s['claims']} claims supported** "
        f"({s['in-between']} in-between, {s['not supported']} not supported) "
        f"— groundedness {s['groundedness']:.0%}",
        "",
    ]
    icon = {"supported": "✅", "in-between": "🟡", "not supported": "❌"}
    for r in report["claims"]:
        lines.append(f"## {icon[r['verdict']]} {r['verdict']} — {r['claim']}")
        if r["evidence"]:
            lines.append(f"- Evidence: “{r['evidence']}”")
        for reason in r["reasons"]:
            lines.append(f"- {reason}")
        lines.append("")
    return "\n".join(lines)


def looks_like_path(value):
    """A single token with a slash or a file extension is meant as a path."""
    return (not re.search(r"\s", value)
            and ("/" in value or "\\" in value
                 or re.search(r"\.[A-Za-z0-9]{1,5}$", value) is not None))


def read_input(value):
    if value == "-":
        return sys.stdin.read()
    if os.path.isfile(value):
        with open(value, encoding="utf-8") as fh:
            return fh.read()
    if looks_like_path(value):
        # Fail loudly: silently checking a mistyped filename as literal text
        # would produce a confident but meaningless verdict.
        raise FileNotFoundError(f"input file not found: {value}")
    return value  # treat as literal text


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Check whether an AI answer is grounded in a reference document.")
    parser.add_argument("--reference", required=True,
                        help="reference document: file path, '-' for stdin, or literal text")
    parser.add_argument("--answer", required=True,
                        help="AI answer to check: file path, '-' for stdin, or literal text")
    parser.add_argument("--format", choices=["markdown", "json"], default="markdown")
    args = parser.parse_args(argv)

    try:
        reference, answer = read_input(args.reference), read_input(args.answer)
    except FileNotFoundError as err:
        parser.error(str(err))  # exits with code 2, distinct from "not supported"
    report = check(reference, answer)
    if args.format == "json":
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(render_markdown(report))
    # Exit non-zero when anything is unsupported, so it can gate a pipeline.
    return 1 if report["summary"]["not supported"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
