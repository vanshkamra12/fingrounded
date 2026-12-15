from fingrounded.data import Page, Question
from fingrounded.generate import parse_json
from fingrounded.glossary import expand
from fingrounded.metrics import full_recall_at_k, hit_at_k, reciprocal_rank
from fingrounded.retrieval import BM25, rrf
from fingrounded.router import aliases, type_cues, years_in
from fingrounded.score import numeric_gold, numeric_match
from fingrounded.unanswerable import shift_years


def test_years_and_cues():
    assert years_in("As of FY2023Q1 vs FY22") == [2023, 2022]
    assert years_in("Q22023 revenue") == [2023]
    assert years_in("sold 2,019 units") == []
    assert "10q" in type_cues("in Q2 of FY2023")
    assert "jnj" in aliases("Johnson & Johnson")


def test_glossary_expands_capex():
    assert "purchases of property plant and equipment" in expand("What was FY2018 capex for 3M?")
    assert expand("Who is the CEO?") == "Who is the CEO?"


def test_bm25_prefers_matching_page():
    pages = [Page("D", 0, "net sales cost of sales gross profit"),
             Page("D", 1, "purchases of property plant and equipment investing activities"),
             Page("D", 2, "board of directors and executive officers")]
    s = BM25(pages).scores("purchases of property plant equipment")
    assert s.argmax() == 1


def test_metrics_and_rrf():
    ranked = ["a", "b", "c"]
    assert hit_at_k(ranked, {"b"}, 1) == 0 and hit_at_k(ranked, {"b"}, 2) == 1
    assert full_recall_at_k(ranked, {"a", "c"}, 2) == 0
    assert reciprocal_rank(ranked, {"c"}) == 1 / 3
    assert rrf([["x", "y"], ["y", "z"]])[0] == "y"


def test_numeric_scoring():
    assert numeric_gold("$1577.00") == 1577.0
    assert numeric_gold("Yes, margins rose 2%") is None
    assert numeric_match(1577.0, "$1.577 billion")
    assert numeric_match(24.26, "0.2426")
    assert not numeric_match(1577.0, "1,600")
    from fingrounded.score import gold_decimals
    assert numeric_match(0.01, "1.46%", gold_decimals=gold_decimals("0.01"))
    assert not numeric_match(24.26, "24.62", gold_decimals=gold_decimals("24.26"))


def test_shift_years():
    assert shift_years("FY2018 vs FY 2017 and FY'17", 3) == "FY2021 vs FY 2020 and FY'20"


def test_parse_json_variants():
    d = parse_json('Sure! {"answer": "$1,577m", "citations": ["Source 2", 3], "answerable": true}')
    assert d["citations"] == [2, 3] and d["answerable"]
    d = parse_json('{"answer": "", "citations": [], "answerable": false}')
    assert d["answerable"] is False
    assert parse_json("no json here")["parse_error"]
