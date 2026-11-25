from dataclasses import replace

import pytest

from llm_tooling_lab import (
    CachingClient,
    FakeModel,
    Message,
    Request,
    TransientModelError,
    canonical_key,
    text_reply,
)
from llm_tooling_lab.types import ToolSpec

BASE = Request(
    model="m",
    messages=(Message("user", "hi"),),
    system="s",
    tools=(ToolSpec("t", "d", {"type": "object"}),),
    temperature=0.0,
    max_tokens=100,
)


def test_key_is_stable_and_independent_of_dict_order() -> None:
    a = replace(BASE, tools=(ToolSpec("t", "d", {"a": 1, "b": 2}),))
    b = replace(BASE, tools=(ToolSpec("t", "d", {"b": 2, "a": 1}),))
    assert canonical_key(a) == canonical_key(b) == canonical_key(a)


def test_key_changes_with_temperature() -> None:
    assert canonical_key(BASE) != canonical_key(replace(BASE, temperature=0.7))


@pytest.mark.parametrize(
    "change",
    [
        {"model": "other"},
        {"system": "other"},
        {"max_tokens": 101},
        {"messages": (Message("user", "bye"),)},
        {"tools": ()},
    ],
)
def test_key_changes_with_every_other_field(change: dict[str, object]) -> None:
    assert canonical_key(BASE) != canonical_key(replace(BASE, **change))  # type: ignore[arg-type]


def test_hit_miss_accounting_and_cached_flag() -> None:
    inner = FakeModel([text_reply("one")])
    client = CachingClient(inner)
    first = client.complete(BASE, timeout=1)
    second = client.complete(BASE, timeout=1)
    assert (first.cached, second.cached, second.text) == (False, True, "one")
    assert (client.stats.hits, client.stats.misses, client.stats.hit_rate) == (1, 1, 0.5)
    assert len(inner.requests) == 1


def test_different_temperature_is_a_miss_not_a_stale_hit() -> None:
    client = CachingClient(FakeModel([text_reply("cold"), text_reply("hot")]))
    client.complete(BASE, timeout=1)
    assert client.complete(replace(BASE, temperature=0.9), timeout=1).text == "hot"


def test_failures_are_not_cached() -> None:
    client = CachingClient(FakeModel([TransientModelError("429"), text_reply("ok")]))
    with pytest.raises(TransientModelError):
        client.complete(BASE, timeout=1)
    assert client.complete(BASE, timeout=1).text == "ok"
    assert client.stats.misses == 1
