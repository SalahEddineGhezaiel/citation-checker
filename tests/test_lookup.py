import http.client
import json
from datetime import date
from urllib.error import HTTPError, URLError

import pytest
from conftest import make_work

from citecheck import lookup
from citecheck.lookup import LookupFailed, rebuild_abstract, search

WORK = make_work("A study of X", ["Ann Smith"], 2020)


def test_abstract_is_rebuilt_in_order():
    index = {"we": [3, 0], "fast": [5], "ran": [1], "and": [2], "were": [4]}
    assert rebuild_abstract(index) == "we ran and we were fast"


@pytest.mark.parametrize("index", [None, {}])
def test_missing_abstract_is_none(index):
    assert rebuild_abstract(index) is None


def test_second_search_makes_no_network_call(openalex):
    asked = openalex([WORK])
    first = search("search.title", "A study of X")
    assert search("search.title", "A study of X") == first
    assert first[0].abstract == "We study X."
    assert len(asked) == 1
    [saved] = lookup.CACHE_DIR.iterdir()
    assert json.loads(saved.read_text(encoding="utf-8"))["date"] == date.today().isoformat()


def test_query_has_no_operators(openalex):
    asked = openalex([])
    search("search", "Is it NOT X? A* & B")
    assert "search=is+it+not+x+a+and+b&" in asked[0]


@pytest.mark.parametrize(
    "bad",
    [
        URLError("no connection"),
        TimeoutError(),
        HTTPError("url", 429, "Too Many Requests", None, None),
        http.client.IncompleteRead(b""),
        {"error": "something"},
        {"meta": {}, "results": [{"title": "no other field"}]},
        {"meta": {"timed_out": True}, "results": []},
        "not an object",
    ],
)
def test_failure_is_raised_and_not_saved(openalex, bad):
    asked = openalex(bad, [WORK])
    with pytest.raises(LookupFailed):
        search("search.title", "A study of X")
    assert len(search("search.title", "A study of X")) == 1  # asked again, and it works
    assert len(asked) == 2
