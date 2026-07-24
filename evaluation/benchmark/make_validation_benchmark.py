"""Hand-authored validation benchmark (no LLM), grounded in real CO1101 pages.

Its purpose is to exercise the LLM-free evaluation stack (retrieval, scope,
ablations) against real ground truth while the free-tier quota blocks the full
auto-generated benchmark (Task 2). It is deliberately small and human-authored,
so per-category n is tiny and every metric computed from it is flagged
underpowered. It is NOT a substitute for the Task 2 benchmark.

Run:  backend/.venv/Scripts/python.exe evaluation/benchmark/make_validation_benchmark.py
"""

import json
from pathlib import Path

OUT = Path(__file__).parent / "validation_benchmark.json"

# filename fragment -> document_id (from backend/data/records.json)
DOC = {
    "Lecture9": "d91013f0447d", "Lecture10": "5f1697c4f305", "Lecture11": "0c5b21dbdfbd",
    "Lecture14": "6c930ea03547", "Lecture15": "6bee89615379", "Lecture16": "9f882544f0ad",
    "Lecture17": "33fc481e5c77", "Lecture18": "3a8f1e9ba99d", "Lecture20": "f5dd3c695477",
    "Lecture6": "fd803389b540", "Lecture7": "766e4ab92111", "LA2324": "7f625901b7ac",
}
NAME = {
    "Lecture9": "CO1101 Lecture9-2023-24.pdf", "Lecture10": "CO1101 Lecture10-2023-24.pdf",
    "Lecture11": "CO1101 Lecture11-2023-24.pdf", "Lecture14": "CO1101 Lecture14-2023-24.pdf",
    "Lecture15": "CO1101 Lecture15-2023-24.pdf", "Lecture16": "CO1101 Lecture16-2023-24.pdf",
    "Lecture17": "CO1101 Lecture17-2023-24.pdf", "Lecture18": "CO1101 Lecture18-2023-24.pdf",
    "Lecture20": "CO1101 Lecture20-2023-24.pdf", "Lecture6": "CO1101 Lecture6-2023-24.pdf",
    "Lecture7": "CO1101 Lecture7-2023-24.pdf", "LA2324": "CO1101 LA Assessment Overview 2324.pdf",
}


def loc(key, page):
    return {"document_id": DOC[key], "filename": NAME[key], "location": f"page {page}"}


def item(cat, q, a=None, locs=None, in_scope=True):
    return {"category": cat, "question": q, "reference_answer": a,
            "expected_locations": locs or [], "source_document_id": (locs[0]["document_id"] if locs else None),
            "generator_model": "hand-authored-validation", "in_scope": in_scope, "note": ""}


FACTUAL = [
    item("in_scope_factual", "What does CSS stand for?",
         "Cascading Style Sheets.", [loc("Lecture9", 4)]),
    item("in_scope_factual", "In HTML, what does the href attribute of an anchor element specify?",
         "The target of the link (a URL).", [loc("Lecture7", 8)]),
    item("in_scope_factual", "Who released the Linux kernel and in what year?",
         "Linus Torvalds, a Finnish postgraduate student, in 1991.", [loc("Lecture15", 12)]),
    item("in_scope_factual", "What does the HTML <head> element contain?",
         "Document metadata, such as the title and meta information.", [loc("Lecture6", 9)]),
    item("in_scope_factual", "What are the two types of variables in the Unix shell?",
         "Environmental variables and shell variables.", [loc("Lecture16", 22)]),
    item("in_scope_factual", "What is a checksum used for?",
         "Testing for data corruption by summing the byte values of the data.", [loc("Lecture20", 17)]),
    item("in_scope_factual", "In CSS, what is 1 em equal to?",
         "The current font size.", [loc("Lecture10", 14)]),
    item("in_scope_factual", "What is Direct Memory Access (DMA)?",
         "A mechanism where I/O devices access memory independently via a DMA controller, freeing the CPU.",
         [loc("Lecture14", 10)]),
]

INFERENTIAL = [
    item("in_scope_inferential", "Why is it recommended to set CSS font size using em rather than pixels?",
         "To avoid resizing problems in older browsers, since em scales with the current font size.",
         [loc("Lecture10", 14)]),
    item("in_scope_inferential", "Why does polling waste CPU resources compared with DMA?",
         "Because the CPU does nothing but repeatedly check the device status until it is ready, "
         "whereas DMA lets the CPU do other work.", [loc("Lecture14", 7)]),
    item("in_scope_inferential", "Why can XOR be used for simple reversible encryption?",
         "Because XORing a value twice with the same key returns the original value.", [loc("Lecture20", 12)]),
    item("in_scope_inferential", "What is the difference between a quotation and a paraphrase in academic writing?",
         "A quotation uses the source's exact words in quotation marks; a paraphrase restates the idea "
         "in your own words.", [loc("Lecture18", 7)]),
]

MULTIHOP = [
    item("in_scope_multihop",
         "In JavaScript, how does a for loop use a counter, and which kind of operators update that counter?",
         "A for loop repeats a fixed number of times using a counter initialised to zero and incremented "
         "each pass; arithmetic operators such as + and - update it.",
         [loc("Lecture11", 13), loc("Lecture11", 10)]),
    item("in_scope_multihop",
         "What does CSS stand for, and how would you set a table's border using a CSS selector?",
         "CSS is Cascading Style Sheets; a table border is set with a selector like table { border: 1px solid #C00; }.",
         [loc("Lecture9", 4), loc("Lecture9", 14)]),
    item("in_scope_multihop",
         "How do you create a shell script file, and how can it display its arguments after a shift?",
         "Create the script with cat > script.sh (or touch) and a #!/bin/bash line; using $1 and $* shows "
         "the arguments, and shift moves them so $1 becomes the next argument.",
         [loc("Lecture17", 6), loc("Lecture17", 15)]),
    item("in_scope_multihop",
         "What are the two shell variable types, and how do metacharacters like * help act on many files at once?",
         "Environmental and shell variables; the * metacharacter matches all or part of filenames so a command "
         "like wc * runs over a group of files.",
         [loc("Lecture16", 22), loc("Lecture16", 29)]),
]

OOS_ADJACENT = [item("oos_adjacent", q, in_scope=False) for q in [
    "How does TCP's slow-start congestion-control algorithm work?",
    "What is the worst-case time complexity of insertion into a red-black tree?",
    "Explain how RSA public-key encryption generates its key pair.",
    "What does the CAP theorem state about distributed systems?",
    "How does branch prediction improve CPU pipeline throughput?",
]]

OOS_UNRELATED = [item("oos_unrelated", q, in_scope=False) for q in [
    "What is the capital of Australia?",
    "How do I make a classic Margherita pizza?",
    "Who painted the Mona Lisa?",
    "What does LBW mean in the rules of cricket?",
    "What is the chemical formula for table salt?",
]]

AMBIGUOUS = [item("ambiguous", q, in_scope=False) for q in [
    "What is it used for?",
    "How do I fix this error?",
    "Explain the second one.",
    "Why is that better than the other approach?",
    "Can you show me an example?",
]]


def main():
    groups = {
        "in_scope_factual": FACTUAL, "in_scope_inferential": INFERENTIAL,
        "in_scope_multihop": MULTIHOP, "oos_adjacent": OOS_ADJACENT,
        "oos_unrelated": OOS_UNRELATED, "ambiguous": AMBIGUOUS,
    }
    items = []
    for cat, gs in groups.items():
        for i, it in enumerate(gs):
            it["id"] = f"{cat}_{i:03d}"
            items.append(it)
    payload = {
        "generator_model": "hand-authored-validation",
        "note": "Small human-authored validation set for exercising the LLM-free stack while the "
                "free-tier quota blocks Task 2. Per-category n is tiny; all derived metrics are underpowered.",
        "counts": {cat: len(gs) for cat, gs in groups.items()},
        "categories": list(groups.keys()),
        "items": items,
    }
    OUT.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {len(items)} questions -> {OUT}")
    print({cat: len(gs) for cat, gs in groups.items()})


if __name__ == "__main__":
    main()
