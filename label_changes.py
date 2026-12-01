"""LLM labeling of AI-relevant clause changes (labeling stage).

Reads data/clean/clause_changes.csv.gz (from compare_versions.py), labels each
AI-relevant change with Claude through the Message Batches API (50% price),
and evaluates the labels against the team's hand labels.

Labels (one JSON object per change, schema-enforced):
  ai_related           is the change really about AI / automated data collection
  mentions_ai          does the changed text name AI/ML explicitly
                       (false for generic anti-scraping/crawling clauses)
  change_type          new_restriction | loosened_rule | clarification | wording_change
  favors               users | company | neither  -- who gains from the change
  ai_topic             training_on_user_data | scraping_and_crawling |
                       ai_generated_content | prohibited_ai_uses |
                       ai_features_and_disclosure | automated_decisions |
                       other_ai | not_applicable
  confidence           low | medium | high
  rationale            one sentence

Subcommands (all state lives in data/labels/):
  prepare    select the changes to label -> items.jsonl; prints a cost estimate
  submit     send unlabeled items as one batch                    [API, costs money]
  collect    wait for batches, store labels -> llm_labels.csv     [API]
  retry      relabel failed/refused items one by one, with
             server-side refusal fallback                         [API, costs money]
  sample     stratified sample -> hand_labels_<coder>.csv sheets, with an
             overlap subset labeled by two coders
  evaluate   inter-coder agreement + LLM accuracy against the hand labels

Typical run:
  python label_changes.py prepare                 # 4,366 items by default
  python label_changes.py prepare --limit 100     # pilot first
  python label_changes.py submit
  python label_changes.py collect --wait
  python label_changes.py retry                   # only if collect reports failures
  python label_changes.py sample --n 300 --overlap 60
  (everyone fills in their sheet)
  python label_changes.py evaluate

The API subcommands need `pip install anthropic` (Python 3.10+) and credentials
(ANTHROPIC_API_KEY, or a profile from `ant auth login`). prepare, sample and
evaluate need only the standard library.
"""

import argparse
import csv
import gzip
import json
import random
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).parent
CLEAN_DIR = HERE / "data" / "clean"
LABEL_DIR = HERE / "data" / "labels"

MODEL = "claude-opus-5-5"
EFFORT = "medium"        # low | medium | high; classification rarely needs more
MAX_TOKENS = 8000        # thinking counts toward this; the JSON itself is ~150 tokens
PRICE_IN, PRICE_OUT = 4.00, 20.00  # $ per 1M tokens for MODEL; the Batches API halves both
PRICE_CACHE_READ = 0.20  # $ per 1M cached input tokens
EST_OUTPUT_TOKENS = 250  # per-item output incl. thinking; the 100-item pilot averaged ~190

CODERS = ["Tyler", "Philip", "David", "Finn"]

CHANGE_TYPES = ["new_restriction", "loosened_rule", "clarification", "wording_change"]
FAVORS = ["users", "company", "neither"]
TOPICS = ["training_on_user_data", "scraping_and_crawling", "ai_generated_content",
          "prohibited_ai_uses", "ai_features_and_disclosure", "automated_decisions",
          "other_ai", "not_applicable"]
CONFIDENCE = ["low", "medium", "high"]
LABEL_FIELDS = ["ai_related", "mentions_ai", "change_type", "favors", "ai_topic",
                "confidence", "rationale"]

SCHEMA = {
    "type": "object",
    "properties": {
        "ai_related": {"type": "boolean"},
        "mentions_ai": {"type": "boolean"},
        "change_type": {"type": "string", "enum": CHANGE_TYPES},
        "favors": {"type": "string", "enum": FAVORS},
        "ai_topic": {"type": "string", "enum": TOPICS},
        "confidence": {"type": "string", "enum": CONFIDENCE},
        "rationale": {"type": "string"},
    },
    "required": LABEL_FIELDS,
    "additionalProperties": False,
}

SYSTEM_PROMPT = """You label changes to website legal documents for a research project on how AI-related language in terms of service, privacy policies and AI providers' usage policies changed between 2022 and 2026.

Each item is one clause-level change between two archived versions of a document, found automatically: a clause was added, removed, or modified. A keyword filter flagged it as possibly about AI, so some items are false hits (for example "bot" in a security context, a product name, or a news teaser that ended up in the page text). Judge the change itself: the removed and added text. Use the full clauses only as context.

Fields:

ai_related: true if the change concerns artificial intelligence or machine learning (models, training, AI features, AI-generated content, automated decision-making by AI) or automated collection of the site's data (scraping, crawling, data mining), since such clauses govern data used to train AI. False for keyword false hits.

mentions_ai: true only if the changed text explicitly names AI, machine learning, models, training of models, or a named AI product. A generic anti-scraping clause that does not mention AI is ai_related true, mentions_ai false.

change_type, judged by what the change does to the rules, not by whether text was added or removed:
- new_restriction: adds or strengthens a prohibition, limit, obligation or condition. Examples: banning scraping for AI training; requiring users to label AI-generated content; the company committing not to train on user data.
- loosened_rule: removes or weakens a prohibition or limit, or grants a new permission or right. Examples: the company granting itself the right to use user content to train AI; allowing a use that was banned before; deleting a restriction.
- clarification: explains, defines, gives examples, or discloses a practice without changing what is permitted. Example: "We use AI chatbots to answer support requests."
- wording_change: rephrasing, renaming, reformatting or moving text with no change in meaning.

favors: who gains from the change. users: users get more protection, control or freedom. company: the company gets more rights or protection (including restrictions it imposes on users or scrapers). neither: neutral, mixed, or not applicable.

ai_topic: the main AI topic. training_on_user_data (using user data or content to train or improve models), scraping_and_crawling (bots, crawlers, data mining, robots.txt), ai_generated_content (ownership, labeling or responsibility for AI outputs), prohibited_ai_uses (what users may not do with AI services), ai_features_and_disclosure (describing AI features or the company's use of AI), automated_decisions (automated decision-making and profiling), other_ai. Use not_applicable when ai_related is false.

If ai_related is false, set mentions_ai false, ai_topic not_applicable and favors neither, and give change_type for the change as a whole.

confidence: how sure you are of change_type and ai_topic. rationale: one short sentence citing the decisive wording."""


# --------------------------------------------------------------------------- data

def label_dir(args):
    d = args.label_dir
    d.mkdir(parents=True, exist_ok=True)
    return d


def read_jsonl(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_csv(path, fields, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_labels(d):
    """Latest label per item id."""
    return {r["id"]: r for r in read_csv(d / "llm_labels.csv")}


def enforce_rules(row):
    """Apply the codebook's rule for non-AI changes (the model occasionally keeps
    mentions_ai=1 on a false hit). Records the fix in `rule_fixed`."""
    if row.get("status") == "ok" and str(row.get("ai_related")) == "0":
        target = {"mentions_ai": 0, "ai_topic": "not_applicable", "favors": "neither"}
        changed = [k for k, v in target.items() if str(row.get(k)) != str(v)]
        row.update(target)
        row["rule_fixed"] = "|".join(changed) or row.get("rule_fixed", "")
    return row


def save_labels(d, labels):
    for row in labels.values():
        enforce_rules(row)
    fields = ["id", "change_id", "status"] + LABEL_FIELDS + ["rule_fixed"] + [
        "input_tokens", "output_tokens", "cache_read_tokens", "model", "batch_id"]
    write_csv(d / "llm_labels.csv", fields, sorted(labels.values(), key=lambda r: r["id"]))


def item_prompt(it):
    """The per-item user message. Changed text is given in full, never truncated."""
    doc = it["label"] if it["layer"] == "tranco" else f"{it['label']} AI usage policy"
    parts = [
        f"<document>{it['doc_id']} ({doc})</document>",
        f"<observed>between {it['observed_after'][:8]} and {it['observed_by'][:8]}</observed>",
        f"<diff_type>{it['change_type']}</diff_type>",
    ]
    if it["removed_text"]:
        parts.append(f"<removed_text>\n{it['removed_text']}\n</removed_text>")
    if it["added_text"]:
        parts.append(f"<added_text>\n{it['added_text']}\n</added_text>")
    # Full clauses add context only when the change is part of a longer clause.
    if it["change_type"] == "modified" and (it["old_clause"] != it["removed_text"]
                                            or it["new_clause"] != it["added_text"]):
        parts.append(f"<old_clause>\n{it['old_clause']}\n</old_clause>")
        parts.append(f"<new_clause>\n{it['new_clause']}\n</new_clause>")
    return "\n".join(parts)


def request_params(it):
    return {
        "model": MODEL,
        "max_tokens": MAX_TOKENS,
        # The codebook is identical for every item; caching it saves input cost
        # once the shared prefix is long enough for the model's cache minimum.
        "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        "messages": [{"role": "user", "content": item_prompt(it)}],
        "output_config": {"effort": EFFORT, "format": {"type": "json_schema", "schema": SCHEMA}},
    }


# --------------------------------------------------------------------------- prepare

ITEM_FIELDS = ["doc_id", "layer", "label", "from_version", "to_version", "observed_after",
               "observed_by", "change_type", "ai_terms", "ai_weak_terms", "pair_rewrite",
               "removed_text", "added_text", "old_clause", "new_clause"]


def cmd_prepare(args):
    d = label_dir(args)
    picked = []
    with gzip.open(args.clean_dir / "clause_changes.csv.gz", "rt", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            strong = r["ai_relevant"] == "1"
            weak = args.include_weak and r["ai_weak"] == "1"
            if not (strong or weak):
                continue
            if r["pair_rewrite"] == "1" and not args.include_rewrites:
                continue
            if r["volatile"] == "1":
                continue
            picked.append({"change_id": r["change_id"], **{k: r[k] for k in ITEM_FIELDS}})
    if args.limit and args.limit < len(picked):
        random.Random(args.seed).shuffle(picked)
        picked = sorted(picked[:args.limit], key=lambda x: x["change_id"])
    # custom_id must match ^[a-zA-Z0-9_-]{1,64}$, so items get short stable ids.
    for n, it in enumerate(picked):
        it["id"] = f"c{n:06d}"
    with open(d / "items.jsonl", "w", encoding="utf-8") as f:
        for it in picked:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")

    sys_tokens = len(SYSTEM_PROMPT) / 3.5
    in_tokens = sum(sys_tokens + len(item_prompt(it)) / 3.5 for it in picked)
    out_tokens = EST_OUTPUT_TOKENS * len(picked)
    cost = (in_tokens * PRICE_IN + out_tokens * PRICE_OUT) / 1e6 / 2
    print(f"{len(picked)} items -> {d / 'items.jsonl'}")
    print("  by layer:", dict(Counter(it["layer"] for it in picked)))
    print("  by diff type:", dict(Counter(it["change_type"] for it in picked)))
    print(f"Rough batch cost on {MODEL} at effort {EFFORT}: ~${cost:.0f} "
          f"(~{in_tokens / 1e6:.1f}M input, ~{out_tokens / 1e6:.1f}M output tokens, "
          f"Batches API = half price; output estimate includes thinking and is approximate)")


# --------------------------------------------------------------------------- API

def client():
    try:
        import anthropic
    except ImportError:
        sys.exit("This subcommand needs the Anthropic SDK: pip install anthropic (Python 3.10+)")
    return anthropic, anthropic.Anthropic()


def parse_message(msg):
    """Message -> (status, labels dict or None)."""
    if msg.stop_reason == "refusal":
        return "refused", None
    if msg.stop_reason == "max_tokens":
        return "max_tokens", None
    text = next((b.text for b in msg.content if b.type == "text"), "")
    try:
        data = json.loads(text)
    except ValueError:
        return "bad_json", None
    return "ok", data


def label_row(it, status, data, msg, batch_id=""):
    row = {"id": it["id"], "change_id": it["change_id"], "status": status, "batch_id": batch_id}
    if data:
        row.update({k: data.get(k, "") for k in LABEL_FIELDS})
        for k in ("ai_related", "mentions_ai"):
            row[k] = int(bool(row[k]))
    if msg is not None:
        u = msg.usage
        row.update(input_tokens=u.input_tokens, output_tokens=u.output_tokens,
                   cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
                   model=msg.model)
    return row


def cmd_submit(args):
    d = label_dir(args)
    items = read_jsonl(d / "items.jsonl")
    if not items:
        sys.exit("No items.jsonl - run prepare first")
    labels = load_labels(d)
    todo = [it for it in items if labels.get(it["id"], {}).get("status") != "ok"]
    pending = [b for b in json.loads((d / "batches.json").read_text())] if (d / "batches.json").exists() else []
    in_flight = {i for b in pending if b["status"] != "collected" for i in b["ids"]}
    todo = [it for it in todo if it["id"] not in in_flight]
    if not todo:
        sys.exit("Nothing to submit: every item is labeled or in a batch not yet collected")
    _, cl = client()
    batch = cl.messages.batches.create(
        requests=[{"custom_id": it["id"], "params": request_params(it)} for it in todo])
    pending.append({"batch_id": batch.id, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
                    "n": len(todo), "status": "submitted", "ids": [it["id"] for it in todo]})
    (d / "batches.json").write_text(json.dumps(pending, indent=1))
    print(f"Submitted batch {batch.id} with {len(todo)} items. "
          f"Run `python label_changes.py collect --wait` to fetch results.")


def cmd_collect(args):
    d = label_dir(args)
    path = d / "batches.json"
    batches = json.loads(path.read_text()) if path.exists() else []
    open_batches = [b for b in batches if b["status"] != "collected"]
    if not open_batches:
        sys.exit("No uncollected batches")
    _, cl = client()
    items = {it["id"]: it for it in read_jsonl(d / "items.jsonl")}
    labels = load_labels(d)
    for b in open_batches:
        while True:
            info = cl.messages.batches.retrieve(b["batch_id"])
            if info.processing_status == "ended" or not args.wait:
                break
            print(f"  {b['batch_id']}: {info.processing_status}, "
                  f"{info.request_counts.processing} processing; checking again in 60s", flush=True)
            time.sleep(60)
        if info.processing_status != "ended":
            print(f"{b['batch_id']} still {info.processing_status}; re-run collect later")
            continue
        counts = Counter()
        for res in cl.messages.batches.results(b["batch_id"]):
            it = items.get(res.custom_id)
            if it is None:
                continue
            if res.result.type == "succeeded":
                status, data = parse_message(res.result.message)
                labels[it["id"]] = label_row(it, status, data, res.result.message, b["batch_id"])
            else:  # errored / canceled / expired
                status = res.result.type
                if status == "errored":
                    status = f"errored:{res.result.error.type}"
                labels[it["id"]] = label_row(it, status, None, None, b["batch_id"])
            counts[labels[it["id"]]["status"]] += 1
        b["status"] = "collected"
        print(f"{b['batch_id']}: {dict(counts)}")
    save_labels(d, labels)
    path.write_text(json.dumps(batches, indent=1))
    report_usage(labels)


def report_usage(labels):
    tin = sum(int(r.get("input_tokens") or 0) for r in labels.values())
    tout = sum(int(r.get("output_tokens") or 0) for r in labels.values())
    tcache = sum(int(r.get("cache_read_tokens") or 0) for r in labels.values())
    st = Counter(r["status"] for r in labels.values())
    cost = (tin * PRICE_IN + tcache * PRICE_CACHE_READ + tout * PRICE_OUT) / 1e6 / 2
    print(f"Labels: {dict(st)}; tokens in {tin:,} + cached {tcache:,} / out {tout:,} "
          f"(~${cost:.2f} at batch prices; cache writes and sync retries not included)")
    if any(s != "ok" for s in st):
        print("Some items failed: run `python label_changes.py retry`")


def cmd_retry(args):
    """Relabel non-ok items synchronously, with server-side refusal fallback
    (not available on the Batches API). Billed at full, not batch, price."""
    d = label_dir(args)
    labels = load_labels(d)
    items = {it["id"]: it for it in read_jsonl(d / "items.jsonl")}
    todo = [items[i] for i, r in labels.items() if r["status"] != "ok" and i in items]
    if not todo:
        sys.exit("No failed items")
    anthropic, cl = client()
    print(f"Retrying {len(todo)} items one by one (standard pricing)")

    def one(it):
        try:
            msg = cl.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default",
                **request_params(it))
        except anthropic.BadRequestError as e:
            return label_row(it, f"bad_request:{e.message[:80]}", None, None)
        except anthropic.APIStatusError as e:  # SDK already retried 429/5xx
            return label_row(it, f"api_error:{e.status_code}", None, None)
        except anthropic.APIConnectionError:
            return label_row(it, "connection_error", None, None)
        status, data = parse_message(msg)
        return label_row(it, status, data, msg, "sync")

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(one, todo):
            labels[row["id"]] = row
    save_labels(d, labels)
    report_usage(labels)


# --------------------------------------------------------------------------- hand labels

# `diff_type` (added/removed/modified, from the diff) is context; the label
# columns after the texts start blank for the coder to fill in.
HAND_FIELDS = ["id", "coder", "doc_id", "observed_by", "diff_type", "removed_text",
               "added_text", "old_clause", "new_clause"] + LABEL_FIELDS[:-2] + ["notes"]


def cmd_sample(args):
    d = label_dir(args)
    items = read_jsonl(d / "items.jsonl")
    if not items:
        sys.exit("No items.jsonl - run prepare first")
    rng = random.Random(args.seed)
    # Stratify by layer x diff type x year, proportional with at least one per stratum.
    strata = defaultdict(list)
    for it in items:
        strata[(it["layer"], it["change_type"], it["observed_by"][:4])].append(it)
    sample = []
    for key, group in sorted(strata.items()):
        k = max(1, round(args.n * len(group) / len(items)))
        sample += rng.sample(group, min(k, len(group)))
    rng.shuffle(sample)
    sample = sample[:args.n]
    coders = args.coders.split(",")
    sheets = defaultdict(list)
    for n, it in enumerate(sample):
        first = coders[n % len(coders)]
        sheets[first].append(it)
        if n < args.overlap:  # double-labeled subset for inter-coder agreement
            sheets[coders[(n + 1) % len(coders)]].append(it)
    for coder, rows in sheets.items():
        out = d / f"hand_labels_{coder}.csv"
        if out.exists() and not args.force:
            sys.exit(f"{out} exists; pass --force to overwrite (it may hold finished labels)")
        context = ("id", "doc_id", "observed_by", "removed_text", "added_text",
                   "old_clause", "new_clause")
        write_csv(out, HAND_FIELDS, [{**{k: it[k] for k in context}, "coder": coder,
                                      "diff_type": it["change_type"]} for it in rows])
        print(f"{out}: {len(rows)} items")
    print(f"{len(sample)} sampled items, {min(args.overlap, len(sample))} labeled by two coders.\n"
          "Fill in: ai_related/mentions_ai as 1 or 0; change_type, favors, ai_topic with the "
          "values listed in this script's docstring. Leave notes for anything unclear.")


# --------------------------------------------------------------------------- evaluate

def kappa(pairs):
    """Cohen's kappa for a list of (label_a, label_b)."""
    n = len(pairs)
    if not n:
        return None
    po = sum(a == b for a, b in pairs) / n
    ca, cb = Counter(a for a, _ in pairs), Counter(b for _, b in pairs)
    pe = sum(ca[k] * cb[k] for k in set(ca) | set(cb)) / n / n
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def per_class(pairs):
    """{class: precision, recall, f1, support} for (gold, predicted) pairs."""
    out = {}
    for c in sorted({g for g, _ in pairs} | {p for _, p in pairs}):
        tp = sum(g == c and p == c for g, p in pairs)
        fp = sum(g != c and p == c for g, p in pairs)
        fn = sum(g == c and p != c for g, p in pairs)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        out[c] = {"precision": round(prec, 3), "recall": round(rec, 3),
                  "f1": round(2 * prec * rec / (prec + rec), 3) if prec + rec else 0.0,
                  "support": tp + fn}
    return out


EVAL_FIELDS = ["ai_related", "mentions_ai", "change_type", "favors", "ai_topic"]
# Fields only meaningful when the change is AI-related.
AI_ONLY = {"mentions_ai", "favors", "ai_topic"}


BOOL_WORDS = {"1": "1", "true": "1", "yes": "1", "y": "1", "0": "0", "false": "0", "no": "0", "n": "0"}


def norm(v):
    """Normalize a label value; coders may write booleans as 1/true/yes."""
    v = str(v).strip().lower()
    return BOOL_WORDS.get(v, v)


def cmd_evaluate(args):
    d = label_dir(args)
    by_item = defaultdict(dict)  # id -> coder -> row
    for path in sorted(d.glob("hand_labels_*.csv")):
        if path.stem == "hand_labels_adjudicated":
            continue
        for r in read_csv(path):
            # A row counts as labeled only when its label columns hold valid values.
            if norm(r.get("ai_related", "")) in ("0", "1") and norm(r.get("change_type", "")) in CHANGE_TYPES:
                by_item[r["id"]][r["coder"]] = r
    adjudicated = {r["id"]: r for r in read_csv(d / "hand_labels_adjudicated.csv")}
    if not by_item:
        sys.exit("No filled-in hand_labels_*.csv found")

    report = {"hand_labeled_items": len(by_item), "agreement": {}, "llm_vs_gold": {}}
    # Inter-coder agreement on items with two coders.
    double = {i: list(c.values())[:2] for i, c in by_item.items() if len(c) >= 2}
    disagreements = []
    for f in EVAL_FIELDS:
        pairs = [(norm(a[f]), norm(b[f])) for a, b in double.values()]
        if f in AI_ONLY:
            pairs = [(x, y) for (x, y), (a, b) in zip(pairs, double.values())
                     if norm(a["ai_related"]) == "1" and norm(b["ai_related"]) == "1"]
        report["agreement"][f] = {"n": len(pairs), "percent": round(
            sum(x == y for x, y in pairs) / len(pairs), 3) if pairs else None,
            "cohen_kappa": round(kappa(pairs), 3) if pairs else None}
    for i, (a, b) in double.items():
        diff = [f for f in EVAL_FIELDS if norm(a[f]) != norm(b[f])]
        if diff and i not in adjudicated:
            disagreements.append({"id": i, "fields": "|".join(diff), "coder_a": a["coder"],
                                  "coder_b": b["coder"], **{f"a_{f}": a[f] for f in diff},
                                  **{f"b_{f}": b[f] for f in diff}})

    # Gold: adjudicated row, else the single coder, else the coders' agreed value.
    gold = {}
    for i, coders in by_item.items():
        if i in adjudicated:
            gold[i] = adjudicated[i]
        elif len(coders) == 1:
            gold[i] = next(iter(coders.values()))
        elif i not in {x["id"] for x in disagreements}:
            gold[i] = next(iter(coders.values()))
    llm = load_labels(d)
    scored = [i for i in gold if llm.get(i, {}).get("status") == "ok"]
    report["gold_items"] = len(gold)
    report["gold_items_with_llm_label"] = len(scored)
    report["excluded_unadjudicated_disagreements"] = len(disagreements)
    for f in EVAL_FIELDS:
        ids = scored
        if f in AI_ONLY:
            ids = [i for i in scored if norm(gold[i]["ai_related"]) == "1"]
        pairs = [(norm(gold[i][f]), norm(llm[i][f])) for i in ids]
        report["llm_vs_gold"][f] = {
            "n": len(pairs),
            "accuracy": round(sum(g == p for g, p in pairs) / len(pairs), 3) if pairs else None,
            "cohen_kappa": round(kappa(pairs), 3) if pairs else None,
            "per_class": per_class(pairs)}
    (d / "eval_report.json").write_text(json.dumps(report, indent=2) + "\n")
    if disagreements:
        fields = sorted({k for r in disagreements for k in r}, key=lambda k: (k != "id", k))
        write_csv(d / "disagreements.csv", fields, disagreements)
        print(f"{len(disagreements)} coder disagreements -> disagreements.csv. Resolve them in "
              "hand_labels_adjudicated.csv (same columns as a coder sheet) and re-run.")
    summary = {f: (v["accuracy"], v["cohen_kappa"], v["n"]) for f, v in report["llm_vs_gold"].items()}
    print("LLM vs gold (accuracy, kappa, n):", json.dumps(summary))
    print("Coder agreement (percent, kappa, n):", json.dumps(
        {f: (v["percent"], v["cohen_kappa"], v["n"]) for f, v in report["agreement"].items()}))
    print(f"Full report -> {d / 'eval_report.json'}")


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clean-dir", type=Path, default=CLEAN_DIR)
    ap.add_argument("--label-dir", type=Path, default=LABEL_DIR)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--limit", type=int, help="random subset of this size (pilot runs)")
    p.add_argument("--seed", type=int, default=545)
    p.add_argument("--include-weak", action="store_true",
                   help="also label weak-only changes (GDPR automated decisions, bots)")
    p.add_argument("--include-rewrites", action="store_true",
                   help="also label changes inside rewrite pairs")
    sub.add_parser("submit")
    p = sub.add_parser("collect")
    p.add_argument("--wait", action="store_true", help="poll every 60s until batches end")
    p = sub.add_parser("retry")
    p.add_argument("--workers", type=int, default=4)
    p = sub.add_parser("sample")
    p.add_argument("--n", type=int, default=300)
    p.add_argument("--overlap", type=int, default=60, help="items labeled by two coders")
    p.add_argument("--coders", default=",".join(CODERS))
    p.add_argument("--seed", type=int, default=545)
    p.add_argument("--force", action="store_true")
    sub.add_parser("evaluate")
    args = ap.parse_args()
    {"prepare": cmd_prepare, "submit": cmd_submit, "collect": cmd_collect, "retry": cmd_retry,
     "sample": cmd_sample, "evaluate": cmd_evaluate}[args.cmd](args)


if __name__ == "__main__":
    main()
