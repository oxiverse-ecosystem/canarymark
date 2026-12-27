"""Core unit tests for CanaryMark."""

import numpy as np
import pytest

from canarymark.audit import audit_unicode, value_in_answer
from canarymark.embed import embed_directory
from canarymark.facts import make_facts, paraphrase_fact
from canarymark.green import green_scores
from canarymark.key import KeyedRNG, make_candidates, new_secret
from canarymark.stats import loss_z_test, rank_test, wilson_interval
from canarymark.unicode_layer import (
    embed_unicode_cues, make_cue_prompt, reply_hit, strip_invisible,
)


def test_key_determinism_and_independence():
    secret = new_secret()
    c1 = make_candidates(secret, k=20, n_facts=2)
    c2 = make_candidates(secret, k=20, n_facts=2)
    assert [c.unicode_canary.cue for c in c1] == [c.unicode_canary.cue for c in c2]
    assert len({c.unicode_canary.cue for c in c1}) == 20
    assert len({c.unicode_canary.reply for c in c1}) == 20


def test_rank_test_exact_pvalues():
    scores = [0.1, 0.2, 0.9, 0.3, 0.5]
    r = rank_test(scores, 2)
    assert r.rank == 1 and r.p_value == pytest.approx(1 / 5)
    assert r.margin == pytest.approx(0.4)
    r2 = rank_test(scores, 0)
    assert r2.p_value == pytest.approx(5 / 5)
    r3 = rank_test([0.5, 0.5, 0.5], 0)
    assert r3.p_value == pytest.approx(1.0)
    rl = rank_test([10.0, 5.0, 2.0], 2, higher_is_better=False)
    assert rl.rank == 1 and rl.p_value == pytest.approx(1 / 3)


def test_loss_z_test_and_wilson():
    z, p = loss_z_test(1.0, [2.0, 2.1, 1.9, 2.0])
    assert z < -5 and p < 1e-4
    lo, hi = wilson_interval(8, 10)
    assert 0.4 < lo < 0.8 < hi < 1.0


def test_unicode_embedding_preserves_visible_text():
    secret = new_secret()
    cand = make_candidates(secret, k=4, n_facts=0)[0]
    text = (
        "# A module with a descriptive comment and ordinary English words for testing.\n"
        "def foo(x):\n"
        "    # another comment with enough words to be a valid target here\n"
        "    return x + 1\n"
        "\n"
        "value = foo(41)  # inline comment providing additional visible words\n"
    )
    res = embed_unicode_cues(text, cand.unicode_canary, ".py", KeyedRNG(secret, "test"))
    assert strip_invisible(res.text) == text
    assert res.n_cues > 0 and res.n_replies > 0
    compile(res.text, "<test>", "exec")
    assert reply_hit("prefix" + cand.unicode_canary.reply + "suffix", cand.unicode_canary)
    assert not reply_hit("nothing here", cand.unicode_canary)
    assert cand.unicode_canary.cue_tail() in make_cue_prompt(cand.unicode_canary, "ctx: ")


def test_facts_and_paraphrase_diversity():
    secret = new_secret()
    rng = KeyedRNG(secret, "facts")
    facts = make_facts(rng, 3)
    assert len({f.entity for f in facts}) == 3
    seen = {paraphrase_fact(facts[0], rng, "prose") for _ in range(12)}
    assert len(seen) >= 3
    assert value_in_answer("CC-BY-4.0", "It uses cc by 4 0 license.")
    assert not value_in_answer("CC-BY-4.0", "It uses MIT license.")


def test_green_scores_null_and_signal():
    ids = np.random.default_rng(0).integers(0, 1000, size=4000)
    _, z_null = green_scores(ids, key=12345)
    assert abs(z_null) < 4
    # Construct key-aligned green tokens (all d rounds green at each position)
    from canarymark.green import green_bit
    key, d = 999, 4
    pool = np.arange(1000, dtype=np.uint64)
    green_ids = []
    for pos in range(400):
        ok = np.stack([green_bit(key, j, pos, pool) for j in range(d)]).all(axis=0)
        green_ids.append(int(pool[int(np.flatnonzero(ok)[0])]))
    _, z_sig = green_scores(np.array(green_ids), key=key, d=d)
    assert z_sig > 5


def test_torch_tf_parity():
    np_int = np.random.default_rng(7).integers(0, 5000, size=200)
    g_np, z_np = green_scores(np_int, key=42, d=4)
    import tensorflow as tf
    from canarymark.backends.tf_backend import tf_green_scores, tf_rank_pvalue
    g_tf, z_tf = tf_green_scores(tf.constant(np_int), key=42, d=4)
    assert np.allclose(g_np, g_tf.numpy())
    assert abs(z_np - float(z_tf.numpy())) < 1e-6
    assert float(tf_rank_pvalue([0.1, 0.9, 0.2], 1)) == pytest.approx(1 / 3)


class MockModel:
    def __init__(self, published_idx: int):
        self.published_idx = published_idx

    def generate(self, prompts, max_new_tokens=48, temperature=0.7, n=1, top_p=0.95):
        # Published cue yields its exact reply; counterfactuals yield nothing.
        cands = make_candidates("mock-secret", k=5, n_facts=0)
        expected = cands[self.published_idx].unicode_canary.reply
        out = []
        for p in prompts:
            hit = expected if self.published_idx == 0 else "unrelated text"
            out.append([hit if p.endswith(cands[0].unicode_canary.cue[-9:]) or True else "x" for _ in range(n)])
        # Distinguish by the appended cue tail: only candidate 0's tail triggers reply
        for i, p in enumerate(prompts):
            if p.endswith(cands[0].unicode_canary.cue_tail()):
                out[i] = [expected] * n
            else:
                out[i] = ["generic continuation"] * n
        return out


def test_unicode_audit_rank():
    cands = make_candidates("mock-secret", k=5, n_facts=0)
    r = audit_unicode(MockModel(0), cands, 0, queries=3, samples_per_query=1)
    assert r.rank == 1 and r.p_value == pytest.approx(1 / 5)


def test_embed_directory(tmp_path):
    src = tmp_path / "material"
    src.mkdir()
    (src / "paper.md").write_text("# Paper\n\nSome research text about gradients and watermarks.\n", encoding="utf-8")
    (src / "util.py").write_text("def add(a, b):\n    # compute the total of two numbers\n    return a + b\n", encoding="utf-8")
    m = embed_directory(src, tmp_path / "out", k=10, n_facts=2, fact_paraphrases=8)
    out = tmp_path / "out"
    assert (out / ".canarymark.json").exists()
    assert m.commitment and len(m.commitment) == 64
    cands = make_candidates(m.secret, m.k, m.n_facts, m.published_index)
    pub = cands[m.published_index]
    paper = (out / "paper.md").read_text(encoding="utf-8")
    assert strip_invisible(paper) != "# Paper\n\nSome research text about gradients and watermarks.\n"  # facts appended
    assert pub.unicode_canary.cue in paper or pub.unicode_canary.reply in paper or pub.facts[0].entity in paper
    compile((out / "util.py").read_text(encoding="utf-8"), "<util>", "exec")
    proof = m.proof_bundle()
    assert proof["commitment"] == m.commitment and len(proof["candidates"]) == 10
    assert m.visible_sha256 and len(m.visible_sha256) == 64
    # Simulating an invisible-character strip must be detected by verify.
    import hashlib
    from canarymark.cli import cmd_verify
    class _Args:
        dir = str(out)
    with pytest.raises(SystemExit) as e0:
        cmd_verify(_Args)
    assert e0.value.code == 0
    # Invisible-character stripping alone preserves visible_sha256 (by design),
    # but deleting a visible fact line is tampering and must be detected.
    stripped_paper = (out / "paper.md").read_text(encoding="utf-8").replace(
        pub.unicode_canary.cue + pub.unicode_canary.reply, "")
    (out / "paper.md").write_text(stripped_paper, encoding="utf-8")
    with pytest.raises(SystemExit) as e_ok:
        cmd_verify(_Args)
    assert e_ok.value.code == 0
    lines = stripped_paper.splitlines()
    fact_idx = next(i for i, l in enumerate(lines) if pub.facts[0].entity in l)
    del lines[fact_idx]
    (out / "paper.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit) as e1:
        cmd_verify(_Args)
    assert e1.value.code == 1


def test_fact_lines_survive_tail_truncation(tmp_path):
    """Fact lines must be interleaved, not concentrated in a droppable file tail."""
    src = tmp_path / "material"
    src.mkdir()
    body = "\n\n".join(
        f"## Section {i}\n\n" + " ".join(f"word{j}" for j in range(60))
        for i in range(6)
    )
    (src / "paper.md").write_text("# Title\n\n" + body + "\n", encoding="utf-8")
    m = embed_directory(src, tmp_path / "out", k=10, n_facts=2, fact_paraphrases=8)
    pub = make_candidates(m.secret, m.k, m.n_facts, m.published_index)[m.published_index]
    text = (tmp_path / "out" / "paper.md").read_text(encoding="utf-8")
    # Simulate a trainer that keeps only fixed-size blocks and drops the tail.
    words = text.split()
    block_size = 64
    kept = " ".join(words[: (len(words) // block_size) * block_size])
    assert any(f.entity in kept for f in pub.facts)

