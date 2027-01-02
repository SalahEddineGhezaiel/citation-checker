import http.client
import json
import traceback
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


def test_title_search_needs_every_word_and_has_no_operators(openalex):
    asked = openalex([])
    search("search.title", "Is it NOT X? A* & B")
    assert "?search.title=is+it+not+x+a+and+b&" in asked[0].full_url


def test_general_search_needs_any_word(openalex):
    asked = openalex([])
    search("search", "The cat & the NOT-hat?")
    assert "?search=the+OR+cat+OR+and+OR+not+OR+hat&" in asked[0].full_url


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


def test_key_is_sent_in_a_header_and_never_saved(openalex):
    lookup.KEY_FILE.write_text("\ufeff SECRET \n", encoding="utf-8")
    asked = openalex([WORK])
    search("search.title", "A study of X")
    [request] = asked
    assert request.get_header("Authorization") == "Bearer SECRET"
    assert "SECRET" not in request.full_url
    [saved] = lookup.CACHE_DIR.iterdir()
    assert "SECRET" not in saved.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "error",
    [ValueError("bad header: Bearer SECRET"), HTTPError("url", 401, "Unauthorized", None, None)],
)
def test_key_is_not_in_error_messages(openalex, error):
    lookup.KEY_FILE.write_text("SECRET", encoding="utf-8")
    openalex(error)
    with pytest.raises(LookupFailed) as caught:
        search("search.title", "A study of X")
    assert "SECRET" not in "".join(traceback.format_exception(caught.value))


def test_unreadable_key_file_is_a_failed_lookup(openalex):
    lookup.KEY_FILE.write_text("SECRET", encoding="utf-16")
    openalex()
    with pytest.raises(LookupFailed, match="cannot read key"):
        search("search.title", "A study of X")
