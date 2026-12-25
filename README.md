# Grounded or not?

A small checker that answers one question: **is this AI-generated answer actually
supported by the reference document, claim by claim?**

Give it a reference and an answer. It splits the answer into claims (sentences)
and labels each one:

- ✅ **supported** — the reference backs the claim's content, numbers and polarity
- 🟡 **in-between** — related evidence exists, but it does not cover the whole claim
- ❌ **not supported** — no good evidence, a wrong/absent figure, or a negation flip

Every verdict shows the best-matching evidence sentence and the signals behind
the decision, so a human can audit *why* — not just trust a score.

## Run it

No dependencies, no API key, Python 3.9+.

```bash
python3 grounded.py --reference examples/1-reference.txt --answer examples/1-answer.txt
python3 grounded.py --reference examples/2-reference.txt --answer examples/2-answer.txt --format json
```

Inputs can be file paths, `-` for stdin, or literal text (a path-like input that
does not exist is an error, exit code `2`). Exit code is `1` when
any claim is not supported, so it can gate a pipeline or CI step.

## Examples

Three self-written examples live in `examples/` (reference + answer pairs):

1. **Library rules** — catches a wrong borrow limit (10 vs 5 books), a negation
   flip (late fees), and an invented cafe.
2. **Field inspection app** (fictional product) — paraphrases pass; "photos are
   shared across all clients" is caught, because the reference says photos are
   stored separately per client.
3. **Train travel** — hedged claims ("roughly", "may") that match the reference
   pass; an unsupported student-freebie claim lands in-between.

## How it decides

1. Split the answer into sentence-level claims.
2. For each claim, find the reference sentence with the highest content-word
   overlap (stop-words removed, light stemming, a few synonyms normalised).
3. Check every number in the claim appears in that evidence sentence with the
   same unit after it, so "14 books" does not match "14 days" (not just
   anywhere in the document).
4. Check negation polarity against the evidence sentence.
5. Combine: high overlap + numbers present + same polarity → supported;
   partial overlap → in-between; low overlap, missing figures, or a polarity
   flip → not supported.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

## Limitations (honest ones)

- Sentence = claim is crude; a sentence with two facts gets one verdict.
- Lexical overlap misses deep paraphrase and world knowledge; synonyms are a
  small hand-written map, not embeddings.
- Negation detection is keyword-based and can misfire on complex sentences.
- Numbers must match exactly and appear in the matched evidence sentence;
  "about 2 hours" vs "110 minutes" would fail, and a fact whose figure sits in
  a neighbouring sentence can be under-credited.

The natural next step is swapping the overlap scorer for embedding similarity
plus an LLM judge for the in-between band, keeping this deterministic layer as
the cheap, auditable first pass.

## Notes

Built as the ID8NXT Generative AI Engineer take-home. Design choice: a
transparent, dependency-free baseline over a black-box LLM call, because a
groundedness checker should itself be checkable.
