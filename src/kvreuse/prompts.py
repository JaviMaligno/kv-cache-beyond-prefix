"""Prompt segmentation: [prefix][chunk_1]...[chunk_n][suffix] as token-id lists.

The chat template is rendered once with a sentinel as the user message and split
around it, so every arm (including ``full``) sees exactly the same token ids: the
concatenation of the separately tokenized segments.
"""

from __future__ import annotations

from dataclasses import dataclass, field

SENTINEL = "⁣KVREUSE_SPLIT⁣"
SYSTEM = "You are a helpful assistant."


@dataclass
class Parts:
    prefix: list
    chunks: list  # list[list[int]]
    suffix: list
    meta: dict = field(default_factory=dict)

    @property
    def starts(self):
        s, out = len(self.prefix), []
        for c in self.chunks:
            out.append(s)
            s += len(c)
        return out

    @property
    def ctx_end(self):
        return len(self.prefix) + sum(len(c) for c in self.chunks)

    def all_ids(self):
        out = list(self.prefix)
        for c in self.chunks:
            out += c
        return out + list(self.suffix)


_template_cache: dict = {}


def template_halves(tok):
    key = id(tok)
    if key not in _template_cache:
        msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": SENTINEL}]
        kw = {}
        if "date_string" in (getattr(tok, "chat_template", "") or ""):
            kw["date_string"] = "01 Dec 2026"  # Llama-3 templates embed today's date
        text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, **kw)
        head, tail = text.split(SENTINEL)
        _template_cache[key] = (head, tail)
    return _template_cache[key]


def enc(tok, text):
    return tok(text, add_special_tokens=False)["input_ids"]


def build_parts(tok, instr_head: str, chunk_texts: list, question_tail: str, meta=None) -> Parts:
    head, tail = template_halves(tok)
    return Parts(
        prefix=enc(tok, head + instr_head),
        chunks=[enc(tok, t) for t in chunk_texts],
        suffix=enc(tok, question_tail + tail),
        meta=meta or {},
    )


# LongBench prompt for hotpotqa / 2wikimqa (dataset2prompt.json), split around context.
QA_HEAD = (
    "Answer the question based on the given passages. Only give me the answer and do not "
    "output any other words.\n\nThe following are given passages.\n"
)
QA_TAIL = (
    "\nAnswer the question based on the given passages. Only give me the answer and do not "
    "output any other words.\n\nQuestion: {q}\nAnswer:"
)

TREC_LABELS = {
    "ABBR": "abbreviation",
    "DESC": "description",
    "ENTY": "entity",
    "HUM": "human",
    "LOC": "location",
    "NUM": "number",
}
TREC_HEAD = (
    "Classify the type of answer each question asks for. Possible types: abbreviation, "
    "description, entity, human, location, number. Answer with the type only.\n\n"
)
TREC_DEMO = "Question: {q}\nType: {a}\n\n"
TREC_TAIL = "Question: {q}\nType:"
