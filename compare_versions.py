"""Clause-level diff of consecutive policy versions (comparison stage).

Input: data/clean/text_versions.csv (from `fetch_text.py dedup`) and the
extracted texts in data/pages/text/. For every document, each version is
compared with the one before it:

  1. Segment each text into clauses. Lines are re-joined into paragraphs (some
     sites hard-wrap text mid-sentence); short lines without end punctuation
     are kept as headings; very long paragraphs are split into sentences.
  2. Align the two clause lists (difflib on normalized clauses). Inside each
     replaced block, clauses are paired by word overlap: a pair above
     MODIFIED_MIN_SIMILARITY is "modified", the rest are "removed"/"added".
  3. A clause removed in one place and added unchanged elsewhere is "moved":
     counted per pair but not emitted as a change.
  4. For modified clauses, only the sentences that changed are extracted into
     removed_text / added_text (what the LLM labeler should read).
  5. Each change is flagged:
       ai_relevant  AI terms in the changed text (removed_text/added_text)
       ai_context   AI terms anywhere in the old or new clause
       ai_weak      only weak terms (GDPR "automated decision-making", "bots",
                    "algorithm"): review separately, mostly not about AI
       volatile     a short change that is only dates/copyright/"last updated"
       pair_rewrite the pair changed >= 90% of its clauses (a rewrite or a
                    layout swap): count it as one event, label it per document

Outputs (data/clean/):
  clause_changes.csv.gz  one row per clause change (gzipped: it is large;
                         pandas.read_csv reads it directly)
  version_pairs.csv      one row per compared pair: counts and status
  diff_report.json       totals

Usage:
  python compare_versions.py
  python compare_versions.py --workers 8
  python compare_versions.py --doc anthropic.com/legal/aup   # one document, for checking
"""

import argparse
import csv
import gzip
import json
import os
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

HERE = Path(__file__).parent
CLEAN_DIR = HERE / "data" / "clean"
PAGES_DIR = HERE / "data" / "pages"

# Pairing old/new clauses: share of the shorter clause's words found in the other
# (overlap coefficient). Jaccard alone splits "clause + one new sentence" into a
# removal and an addition; candidates are still ranked by Jaccard.
MODIFIED_MIN_SIMILARITY = 0.5
HEADING_MAX_WORDS = 12          # a line this short without end punctuation is a heading
LONG_CLAUSE_WORDS = 150         # paragraphs longer than this are split into sentences
VOLATILE_MAX_WORDS = 25
REWRITE_MIN_SHARE = 0.9         # pair is a "rewrite" if changes >= 90% of clauses
REWRITE_MIN_CLAUSES = 10        # ... and the document has at least this many clauses

END_PUNCT_RE = re.compile(r"[.!?:;。！？：；][\"'”’)\]]*$")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?。！？])[\"'”’)\]]*\s+(?=[\"'“‘(\[]?[A-Z0-9À-ÖØ-Þ])")

# --------------------------------------------------------------------------- flags

# Case-sensitive: "AI" not inside a Latin word (matches "AI-generated", "生成AI";
# not "SAID", "OpenAI"), German "KI".
AI_CASED_RE = re.compile(r"(?<![A-Za-z])AI(?![A-Za-z])|(?<![A-Za-z])KI(?![A-Za-z])|GenAI|OpenAI|ChatGPT|\bGPT\b")
AI_TERMS_RE = re.compile(
    r"artificial intelligence|machine[- ]learning|deep[- ]learning|neural net\w*|"
    r"(?:large )?language models?|\bLLMs?\b|generative|foundation models?|chatbots?|"
    r"\btrain(?:s|ed|ing)? (?:on|of|with|our|its|their|ai|artificial|machine|models?|algorithms?)\b|"
    r"training data|model training|\bscrap(?:e|es|ed|er|ers|ing)\b|\bcrawl(?:s|ed|er|ers|ing)?\b|"
    r"(?:text and )?data mining|\bTDM\b|robots\.txt|"
    r"automated (?:tools|access|collection|queries)|"
    r"synthetic (?:media|content|data)|deepfakes?|\bcopilot\b|"
    # other languages
    r"künstliche\w* intelligenz|intelligence artificielle|inteligencia artificial|"
    r"intelligenza artificiale|inteligência artificial|kunstmatige intelligentie|"
    r"sztuczn\w+ inteligencj\w+|искусственн\w+ интеллект\w*|нейросет\w*|"
    r"人工知能|人工智能|機械学習|机器学习|生成式|인공지능|yapay zeka|kecerdasan buatan|"
    r"trí tuệ nhân tạo",
    re.I)
# Weak signals, flagged separately (ai_weak): mostly GDPR Art. 22 boilerplate
# ("automated decision-making and profiling") or "tell humans from bots".
AI_WEAK_RE = re.compile(
    r"automated (?:decision\w*|processing|systems|means)|profiling|\bbots?\b|algorithm\w*", re.I)
VOLATILE_RE = re.compile(
    r"©|copyright|all rights reserved|last (?:updated|modified|revised|built)|"
    r"effective (?:date|as of|on)|updated (?:on|as of)?|revised|version \d|"
    r"\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? \d{1,2},? \d{4}\b|"
    r"\b\d{1,2} (?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]* \d{4}\b|"
    r"\b\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\b|\b\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}\b", re.I)


def ai_terms(text):
    found = {m.group(0) for m in AI_CASED_RE.finditer(text)}
    found |= {m.group(0).lower() for m in AI_TERMS_RE.finditer(text)}
    return sorted(found)


def is_volatile(removed, added):
    changed = f"{removed} {added}".strip()
    return int(bool(changed) and len(changed.split()) <= VOLATILE_MAX_WORDS
               and bool(VOLATILE_RE.search(changed)))


# --------------------------------------------------------------------------- segmentation

def normalize(text):
    text = text.replace("’", "'").replace("‘", "'").replace("“", '"').replace("”", '"')
    text = text.replace("–", "-").replace("—", "-").replace(" ", " ")
    return re.sub(r"\s+", " ", text).strip().casefold()


def split_sentences(text):
    return [s.strip() for s in SENTENCE_SPLIT_RE.split(text) if s.strip()]


def segment(text):
    """Text -> list of clauses (paragraphs, headings, or sentences of long paragraphs)."""
    blocks = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if blocks:
            prev = blocks[-1]
            prev_is_heading = len(prev.split()) <= HEADING_MAX_WORDS
            # A long block without end punctuation was cut mid-sentence: continue it.
            if not END_PUNCT_RE.search(prev) and (not prev_is_heading or line[:1].islower()):
                blocks[-1] = f"{prev} {line}"
                continue
        blocks.append(line)
    clauses = []
    for b in blocks:
        if len(b.split()) > LONG_CLAUSE_WORDS:
            clauses.extend(split_sentences(b))
        else:
            clauses.append(b)
    return clauses


# --------------------------------------------------------------------------- diff

def similarity(a, b):
    """(overlap coefficient, Jaccard) of the two clauses' word sets."""
    sa, sb = set(a.split()), set(b.split())
    if not sa or not sb:
        return (1.0, 1.0) if sa == sb else (0.0, 0.0)
    inter = len(sa & sb)
    return inter / min(len(sa), len(sb)), inter / len(sa | sb)


def changed_sentences(old, new):
    """The sentences of a modified clause that differ: (removed_text, added_text)."""
    so, sn = split_sentences(old), split_sentences(new)
    sm = SequenceMatcher(None, [normalize(s) for s in so], [normalize(s) for s in sn], autojunk=False)
    rem, add = [], []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag != "equal":
            rem.extend(so[i1:i2])
            add.extend(sn[j1:j2])
    return " ".join(rem), " ".join(add)


def pair_block(old, new, old_norm, new_norm):
    """Greedily pair clauses of a replaced block by similarity.

    Returns (pairs [(i, j, sim)], unmatched old indices, unmatched new indices),
    indices relative to the block.
    """
    cands = []
    for i, a in enumerate(old_norm):
        for j, b in enumerate(new_norm):
            overlap, jac = similarity(a, b)
            if overlap >= MODIFIED_MIN_SIMILARITY:
                cands.append((jac, overlap, i, j))
    cands.sort(reverse=True)
    used_i, used_j, pairs = set(), set(), []
    for _, s, i, j in cands:
        if i not in used_i and j not in used_j:
            used_i.add(i)
            used_j.add(j)
            pairs.append((i, j, s))
    return (sorted(pairs, key=lambda p: p[1]),
            [i for i in range(len(old)) if i not in used_i],
            [j for j in range(len(new)) if j not in used_j])


def diff_texts(old_text, new_text):
    """Return (changes, n_moved) between two texts."""
    old, new = segment(old_text), segment(new_text)
    old_norm, new_norm = [normalize(c) for c in old], [normalize(c) for c in new]
    sm = SequenceMatcher(None, old_norm, new_norm, autojunk=False)
    raw = []  # (type, old_idx, new_idx, similarity)
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            continue
        pairs, rem, add = pair_block(old[i1:i2], new[j1:j2], old_norm[i1:i2], new_norm[j1:j2])
        raw += [("modified", i1 + i, j1 + j, s) for i, j, s in pairs]
        raw += [("removed", i1 + i, None, None) for i in rem]
        raw += [("added", None, j1 + j, None) for j in add]

    # Moves: the same normalized clause removed in one place and added in another.
    removed_norm = Counter(old_norm[i] for t, i, _, _ in raw if t == "removed")
    added_norm = Counter(new_norm[j] for t, _, j, _ in raw if t == "added")
    moved = removed_norm & added_norm
    n_moved = sum(moved.values())
    left_rem, left_add = Counter(moved), Counter(moved)

    changes = []
    for t, i, j, s in sorted(raw, key=lambda r: (r[2] if r[2] is not None else r[1], r[1] or 0)):
        if t == "removed" and left_rem[old_norm[i]] > 0:
            left_rem[old_norm[i]] -= 1
            continue
        if t == "added" and left_add[new_norm[j]] > 0:
            left_add[new_norm[j]] -= 1
            continue
        old_c = old[i] if i is not None else ""
        new_c = new[j] if j is not None else ""
        if t == "modified":
            rem_t, add_t = changed_sentences(old_c, new_c)
        else:
            rem_t, add_t = old_c, new_c
        changed_terms = ai_terms(f"{rem_t}\n{add_t}")
        context_terms = ai_terms(f"{old_c}\n{new_c}")
        weak_terms = sorted({m.group(0).lower() for m in AI_WEAK_RE.finditer(f"{rem_t}\n{add_t}")})
        changes.append({
            "change_type": t, "old_index": "" if i is None else i, "new_index": "" if j is None else j,
            "similarity": "" if s is None else round(s, 3),
            "old_clause": old_c, "new_clause": new_c,
            "removed_text": rem_t, "added_text": add_t,
            "words_removed": len(rem_t.split()), "words_added": len(add_t.split()),
            "ai_relevant": int(bool(changed_terms)), "ai_terms": "|".join(changed_terms),
            "ai_context": int(bool(context_terms)),
            "ai_weak": int(bool(weak_terms) and not changed_terms), "ai_weak_terms": "|".join(weak_terms),
            "volatile": is_volatile(rem_t, add_t),
        })
    return changes, n_moved, len(old), len(new)


# --------------------------------------------------------------------------- driver

def read_text(pages_dir, key):
    path = pages_dir / "text" / key[:2] / f"{key}.txt.gz"
    if not path.exists():
        return None
    with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
        # NUL bytes (from partly binary pages) break CSV readers downstream.
        return f.read().replace("\x00", "")


def process_document(args):
    """Diff all consecutive versions of one document. Runs in a worker process."""
    doc_id, versions, pages_dir = args
    pairs, changes = [], []
    prev_v, prev_text = None, None
    for v in versions:
        text = read_text(pages_dir, v["text_key"])
        if prev_v is not None:
            pair = {"doc_id": doc_id, "layer": v["layer"], "label": v["label"],
                    "from_version": prev_v["version"], "to_version": v["version"],
                    "observed_after": prev_v["last_seen"], "observed_by": v["first_seen"],
                    "is_revert": v["is_revert"]}
            if prev_text is None or text is None:
                pair["status"] = "missing_text"
            else:
                ch, n_moved, n_old, n_new = diff_texts(prev_text, text)
                c = Counter(x["change_type"] for x in ch)
                # Nearly every clause changed: a rewrite or a page-layout swap. Count
                # it as one event in analysis; label it at document level, not per clause.
                rewrite = (max(n_old, n_new) >= REWRITE_MIN_CLAUSES
                           and len(ch) >= REWRITE_MIN_SHARE * max(n_old, n_new))
                pair.update(status="rewrite" if rewrite else "ok" if ch else "no_clause_change",
                            clauses_old=n_old, clauses_new=n_new,
                            n_added=c["added"], n_removed=c["removed"], n_modified=c["modified"],
                            n_moved=n_moved, n_ai_relevant=sum(x["ai_relevant"] for x in ch),
                            n_volatile=sum(x["volatile"] for x in ch))
                for k, x in enumerate(ch):
                    changes.append({
                        "change_id": f"{doc_id}#{prev_v['version']}-{v['version']}#{k}",
                        **{f: pair[f] for f in ("doc_id", "layer", "label", "from_version",
                                                "to_version", "observed_after", "observed_by")},
                        "pair_rewrite": int(rewrite), **x})
            pairs.append(pair)
        prev_v, prev_text = v, text
    return pairs, changes


PAIR_FIELDS = ["doc_id", "layer", "label", "from_version", "to_version", "observed_after",
               "observed_by", "is_revert", "status", "clauses_old", "clauses_new", "n_added",
               "n_removed", "n_modified", "n_moved", "n_ai_relevant", "n_volatile"]
CHANGE_FIELDS = ["change_id", "doc_id", "layer", "label", "from_version", "to_version",
                 "observed_after", "observed_by", "pair_rewrite", "change_type", "old_index",
                 "new_index", "similarity", "ai_relevant", "ai_terms", "ai_context", "ai_weak",
                 "ai_weak_terms", "volatile",
                 "words_removed", "words_added", "removed_text", "added_text",
                 "old_clause", "new_clause"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean-dir", type=Path, default=CLEAN_DIR)
    ap.add_argument("--pages-dir", type=Path, default=PAGES_DIR)
    ap.add_argument("--out-dir", type=Path, help="default: --clean-dir")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 2)
    ap.add_argument("--doc", action="append", help="only these doc_ids (repeatable)")
    args = ap.parse_args()
    out = args.out_dir or args.clean_dir
    out.mkdir(parents=True, exist_ok=True)

    by_doc = defaultdict(list)
    with open(args.clean_dir / "text_versions.csv", newline="", encoding="utf-8") as f:
        for v in csv.DictReader(f):
            by_doc[v["doc_id"]].append(v)
    if args.doc:
        by_doc = {d: by_doc[d] for d in args.doc if d in by_doc}
    jobs = [(d, sorted(vs, key=lambda v: int(v["version"])), args.pages_dir)
            for d, vs in sorted(by_doc.items()) if len(vs) > 1]
    print(f"{len(by_doc)} documents, {len(jobs)} with more than one version, "
          f"{sum(len(j[1]) - 1 for j in jobs)} version pairs; {args.workers} workers")

    all_pairs, n_changes, totals = [], 0, Counter()
    with gzip.open(out / "clause_changes.csv.gz", "wt", newline="", encoding="utf-8") as gz, \
            ProcessPoolExecutor(max_workers=args.workers) as pool:
        w = csv.DictWriter(gz, fieldnames=CHANGE_FIELDS)
        w.writeheader()
        for k, (pairs, changes) in enumerate(pool.map(process_document, jobs, chunksize=4), 1):
            all_pairs += pairs
            w.writerows(changes)
            n_changes += len(changes)
            for c in changes:
                totals[f"{c['layer']}_{c['change_type']}"] += 1
                totals[f"{c['layer']}_ai_relevant"] += c["ai_relevant"]
                totals[f"{c['layer']}_ai_relevant_outside_rewrites"] += c["ai_relevant"] and not c["pair_rewrite"]
                totals[f"{c['layer']}_ai_weak"] += c["ai_weak"]
                totals[f"{c['layer']}_volatile"] += c["volatile"]
                totals[f"{c['layer']}_in_rewrites"] += c["pair_rewrite"]
            if k % 100 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} documents, {n_changes} clause changes", flush=True)

    with open(out / "version_pairs.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=PAIR_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_pairs)

    report = {}
    for layer in ("tranco", "provider"):
        lp = [p for p in all_pairs if p["layer"] == layer]
        report[layer] = {
            "version_pairs": len(lp),
            "pair_status": dict(Counter(p["status"] for p in lp)),
            "clause_changes": sum(totals[f"{layer}_{t}"] for t in ("added", "removed", "modified")),
            "added": totals[f"{layer}_added"], "removed": totals[f"{layer}_removed"],
            "modified": totals[f"{layer}_modified"],
            "moved_not_counted": sum(p.get("n_moved", 0) for p in lp),
            "in_rewrite_pairs": totals[f"{layer}_in_rewrites"],
            "outside_rewrite_pairs": sum(totals[f"{layer}_{t}"] for t in ("added", "removed", "modified"))
                                     - totals[f"{layer}_in_rewrites"],
            "volatile": totals[f"{layer}_volatile"],
            "ai_relevant": totals[f"{layer}_ai_relevant"],
            "ai_relevant_outside_rewrites": totals[f"{layer}_ai_relevant_outside_rewrites"],
            "ai_weak_only": totals[f"{layer}_ai_weak"],
            "documents_with_ai_change": len({p["doc_id"] for p in lp if p.get("n_ai_relevant")}),
        }
    (out / "diff_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
