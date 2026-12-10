from krishi.rag.chunker import chunk_pages
from krishi.rag.loader import Page, _html_to_text, load_directory
from krishi.rag.store import HybridIndex, rrf, tokenize


def test_chunks_respect_size_and_keep_page_metadata():
    text = "\n\n".join(f"Paragraph {i}. " + "word " * 60 for i in range(10))
    chunks = chunk_pages([Page("guide.pdf", 7, text)], max_chars=400, overlap=80)
    assert len(chunks) > 3
    assert all(len(c.text) <= 400 + 80 + 10 for c in chunks)
    assert all(c.source == "guide.pdf" and c.page == 7 for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)


def test_overlap_repeats_tail_of_previous_chunk():
    text = "\n\n".join(f"Sentence number {i} about rice." for i in range(60))
    a, b = chunk_pages([Page("x.txt", 1, text)], max_chars=300, overlap=60)[:2]
    assert a.text[-20:].split()[-1] in b.text[:80]


def test_very_long_line_is_hard_cut():
    chunks = chunk_pages([Page("t.pdf", 1, "x" * 5000)], max_chars=900, overlap=100)
    assert all(len(c.text) <= 1100 for c in chunks)


def test_hindi_danda_splits_sentences():
    text = ("यह पहला वाक्य है। " * 80).strip()
    chunks = chunk_pages([Page("hi.txt", 1, text)], max_chars=300, overlap=50)
    assert len(chunks) > 1


def test_html_cleaning_drops_scripts():
    out = _html_to_text("<html><script>var x=1</script><p>Paddy&nbsp;seed rate</p></html>")
    assert "var x" not in out and "Paddy" in out


def test_loader_reports_empty_files(tmp_path):
    (tmp_path / "good.txt").write_text("Groundnut needs well drained sandy loam soil. " * 5)
    (tmp_path / "empty.txt").write_text("  ")
    pages, warnings = load_directory(tmp_path)
    assert [p.source for p in pages] == ["good.txt"]
    assert any("empty.txt" in w for w in warnings)


def test_rrf_rewards_agreement():
    scores = rrf([["a", "b", "c"], ["b", "a", "d"]])
    assert scores["a"] == scores["b"] > scores["c"] > 0
    assert max(scores, key=scores.get) in {"a", "b"}


def test_tokenize_keeps_codes_and_numbers():
    assert tokenize("Variety RNR-15048, 6000 Rs") == ["variety", "rnr", "15048", "6000", "rs"]


def _corpus():
    texts = {
        "pmkisan.pdf": "PM-KISAN gives income support of Rs 6000 per year in three equal instalments.",
        "pmfby.pdf": "Under PMFBY the farmer premium is 2 percent for Kharif food and oilseed crops.",
        "rice.pdf": "Telangana Sona RNR 15048 is a short duration rice variety for Rabi.",
        "cotton.pdf": "Spray cotton in calm weather; avoid spraying when rain is expected.",
    }
    return chunk_pages([Page(k, 1, v) for k, v in texts.items()])


def test_hybrid_search_finds_exact_codes_and_topics(tmp_path, embedder):
    idx = HybridIndex(tmp_path, embedder)
    idx.build(_corpus())
    assert idx.search("RNR 15048", top_k=1)[0].chunk.source == "rice.pdf"
    assert idx.search("premium for kharif crops insurance", top_k=1)[0].chunk.source == "pmfby.pdf"
    hit = idx.search("PM-KISAN instalments", top_k=1)[0]
    assert hit.bm25_rank == 1 and hit.dense_rank is not None


def test_index_reloads_from_disk(tmp_path, embedder):
    HybridIndex(tmp_path, embedder).build(_corpus())
    again = HybridIndex(tmp_path, embedder).load()
    assert again.size == 4 and "pmfby.pdf" in again.sources
    assert again.search("6000 per year")[0].chunk.source == "pmkisan.pdf"


def test_bm25_only_mode_without_embedder(tmp_path, embedder):
    HybridIndex(tmp_path, embedder).build(_corpus())
    kw_only = HybridIndex(tmp_path, embedder=None).load()
    assert kw_only.search("cotton spraying rain")[0].chunk.source == "cotton.pdf"
