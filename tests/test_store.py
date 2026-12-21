def test_search_ranks_by_similarity(store):
    store.add("cats.txt", b"cats purr and sleep")
    store.add("cars.txt", b"cars have engines")
    results = store.search("cats sleep", 2)
    assert results[0][0].metadata["source"] == "cats.txt"
    assert results[0][1] > results[1][1]


def test_duplicate_content_is_skipped(store):
    assert store.add("a.txt", b"hello") is True
    assert store.add("b.txt", b"hello") is False
    assert len(store.search("hello", 5)) == 1


def test_remove_only_affects_that_document(store):
    store.add("a.txt", b"cats purr")
    store.add("b.txt", b"cats sleep")
    first, second = store.documents
    store.remove(first)
    assert [d.metadata["source"] for d, _ in store.search("cats", 5)] == ["b.txt"]
    store.remove(second)
    assert store.search("cats", 5) == []
    assert store.add("a.txt", b"cats purr") is True
    assert len(store.search("cats", 5)) == 1
