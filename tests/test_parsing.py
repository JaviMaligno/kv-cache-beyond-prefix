"""Pure-Python checks of the scorers and data helpers (no model)."""

from kvreuse.data import contains_words, is_yes_no
from kvreuse.metrics import normalize_answer, parse_trec

L = ["abbreviation", "description", "entity", "human", "location", "number"]


def test_parse_trec_first_line_only_and_word_boundary():
    assert parse_trec("number", L) == {"strict": "number", "lenient": "number", "well_formed": True, "line": "number"}
    assert parse_trec("Type: location", L)["strict"] == "location"
    assert parse_trec("  Location.\n", L)["strict"] == "location"
    # substrings are not labels
    for s in ("identity", "allocation", "the humanities"):
        r = parse_trec(s, L)
        assert r["strict"] == r["lenient"] == "" and not r["well_formed"]
    # rambling: only the first line is read
    r = parse_trec("type: number\n\nQuestion: What is the location of ...", L)
    assert r["strict"] == "number"
    r = parse_trec("Type: description\n\nType: type\n\nType: abbreviation\n", L)
    assert r["strict"] == "description"
    # two distinct labels on the first line: wrong under both scorers
    r = parse_trec("location or human", L)
    assert r["strict"] == "" and r["lenient"] == ""
    # lenient accepts one label in a sentence, strict does not
    r = parse_trec("The type is human.", L)
    assert r["strict"] == "" and r["lenient"] == "human" and not r["well_formed"]


def test_contains_words_and_yes_no():
    assert not contains_words(normalize_answer("He was well known"), "no")
    assert contains_words(normalize_answer("No, he was not."), "no")
    assert contains_words(normalize_answer("Born in October 1922 in Paris"), normalize_answer("October 1922"))
    assert not contains_words("x", "")
    assert is_yes_no(["Yes"]) and is_yes_no(["no"]) and not is_yes_no(["Norway"])
