"""
Checks of the evidence store with a few invented articles. No GPU, internet or NSINA needed.
Run from the main project folder:  python evidence_store/test_evidence_store.py
"""
import json
import sys
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_vectors                                               # noqa: E402
import common                                                      # noqa: E402
import prepare_articles as P                                       # noqa: E402
from search import EvidenceStore                                   # noqa: E402

LONG = " ".join(f"මෙම පුවත පිළිබඳව පොලිසිය වැඩිදුර පරීක්ෂණ පවත්වයි {w}" for w in "අද හෙට ඊයේ එහි මෙහි".split())


def fake_encode(texts, batch_size=64):
    """Stands in for BGE-M3: counts words in 1,024 boxes."""
    out = np.zeros((len(texts), common.VECTOR_SIZE), dtype=np.float32)
    for i, t in enumerate(texts):
        for w in common.words(t):
            out[i, zlib.crc32(w.encode()) % common.VECTOR_SIZE] += 1
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)


def article(headline, content, day="2023 ජුනි මස 05", source="hirunews"):
    return {"Source": source, "Timestamp": day, "Headline": headline, "News Content": content, "URL": "u", "Category": "c"}


ORIGINAL = article("කොළඹ බස් අනතුරකින් 12 දෙනෙකුට තුවාල", "කොළඹදී සිදු වූ බස් අනතුරකින් 12 දෙනෙකු තුවාල ලබා ඇත. " + LONG)
NSINA = [
    ORIGINAL,                                                                                                          # 0 in Dataset A
    dict(ORIGINAL, Source="Adaderana", **{"News Content": ORIGINAL["News Content"] + " අවසන්"}),                        # 1 near-copy
    article("බස් රියක් පෙරළී 12ක් රෝහලට", "කොළඹ ප්‍රදේශයේ බස් රියක් පෙරළීමෙන් පුද්ගලයින් 12 දෙනෙක් රෝහල් ගත කෙරිණි. " + LONG, source="divaina"),  # 2 evidence
    article("බස් අනතුරේ තුවාල ලැබූ අයෙක් මියයයි", "කොළඹ බස් අනතුරෙන් තුවාල ලැබූ පුද්ගලයෙක් මිය ගියේය. " + LONG, "2023 ජුනි මස 09"),        # 3 later news
    article("දිනයක් නැති පුවත", "දිනයක් නොමැති ලිපියකි. " + LONG, "None"),                                                 # 4 no date
    article("බස් අනතුර නැවත", ("කොළඹ ප්‍රදේශයේ බස් රියක් පෙරළීමෙන් පුද්ගලයින් 12 දෙනෙක් රෝහල් ගත කෙරිණි. " + LONG)),             # 5 same text as 2
    article("English only", "This article is written only in English and has no Sinhala text at all. " * 4),            # 6 not Sinhala
    article("ක්‍රිකට් තරගය ශ්‍රී ලංකාවට", "ශ්‍රී ලංකා කණ්ඩායම කඩුලු 6,151ක් ලබා ගත්තේය. " + LONG, "June 4, 2023"),              # 7 other topic
]


class EvidenceStoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        root = Path(cls.tmp.name)
        (root / "a").mkdir()
        pair = {"pair_id": "NS0000000", "split": "val", "topic": "SOCIETY", "change_type": "NUMBER_STATISTIC", "timestamp": ORIGINAL["Timestamp"],
                "original": {"headline": ORIGINAL["Headline"], "content": ORIGINAL["News Content"]},
                "altered": {"headline": "කොළඹ බස් අනතුරකින් 40 දෙනෙකුට තුවාල", "content": "x"}}
        hidden = dict(pair, pair_id="NS0000999", split="test", original={"headline": "වෙනත්", "content": "වෙනත් පුවතක් " * 20})
        (root / "a" / "dataset.json").write_text(json.dumps([pair, hidden], ensure_ascii=False), encoding="utf-8")
        cls.old = P.B.nsina_file, P.B.iter_records
        P.B.nsina_file, P.B.iter_records = lambda: "", lambda path: iter(NSINA)
        cls.out = root / "store"
        cls.info = P.prepare(cls.out, root / "a")
        build_vectors.build(cls.out, encode=fake_encode)
        cls.store = EvidenceStore(cls.out, encode=fake_encode)

    @classmethod
    def tearDownClass(cls):
        P.B.nsina_file, P.B.iter_records = cls.old
        cls.store.db.close()
        cls.tmp.cleanup()

    def ids(self, *a, **k):
        return [h["id"] for h in self.store.search(*a, **k)]

    def test_only_the_right_articles_are_kept(self):
        kept = {r[0] for r in self.store.db.execute("SELECT id FROM articles")}
        self.assertEqual(kept, {"NS0000002", "NS0000003", "NS0000007"})
        self.assertEqual(self.info["left_out"]["near-copy of Dataset A"], 1)
        self.assertEqual(self.info["left_out"]["no readable date"], 1)

    def test_a_false_claim_finds_the_other_report(self):
        for mode in ("both", "meaning", "keywords"):
            self.assertEqual(self.ids("කොළඹ බස් අනතුරකින් 40 දෙනෙකුට තුවාල", "2023-06-05", mode=mode)[0], "NS0000002", mode)

    def test_later_news_is_blocked(self):
        claim = "බස් අනතුරේ තුවාල ලැබූ අයෙක් මියයයි"
        for mode in ("both", "meaning", "keywords"):
            self.assertNotIn("NS0000003", self.ids(claim, "2023-06-08", mode=mode))
            self.assertEqual(self.ids(claim, "2023-06-09", mode=mode)[0], "NS0000003", mode)
        self.assertEqual(self.ids(claim, "2020-01-01"), [])

    def test_numbers_and_spelling(self):
        self.assertEqual(self.ids("6151ක්", mode="keywords")[0], "NS0000007")
        self.assertEqual(common.words("ජූලි 158ක්"), common.words("ජුලි 158 ක්"))

    def test_sinhala_letters_stay_whole(self):
        self.assertEqual(self.store.search("6151", mode="keywords")[0]["headline"], NSINA[7]["Headline"])

    def test_strange_input_does_not_crash(self):
        for claim in ("", "   ", '"', "OR AND NOT (", "???", "x" * 5000):
            self.store.search(claim)

    def test_test_split_is_never_used(self):
        tests = [json.loads(x) for x in (self.out / "test_claims.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual([t["pair_id"] for t in tests], ["NS0000000"])


if __name__ == "__main__":
    unittest.main()
