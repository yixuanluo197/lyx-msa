import re
from types import SimpleNamespace

from formal_modality_interference.text import complete_versions
from text_adjective_masking_pilot.fairseq_worker import RawDoc


class TinyBPE:
    dictionary = SimpleNamespace(bos=lambda: 900, eos=lambda: 901)

    def __init__(self, text):
        self.words = {(m.start(), m.end()): i for i, m in enumerate(re.finditer(r"[A-Za-z]+", text), 1)}
        self.ids = list(self.words.values())

    def piece_count(self, text, start, stop):
        return int((start, stop) in self.words) or None

    def edited(self, coords):
        masked = {self.words[coord] for coord in coords}
        return [900, *[999 if i in masked else i for i in self.ids], 901]


def tagged(text):
    return RawDoc(text, [{"text": m.group(), "idx": m.start(), "pos_": "ADJ", "dep_": "amod"}
                         for m in re.finditer(r"[A-Za-z]+", text)])


def test_mild_is_exhaustive_and_protects_negation_and_degree():
    text = "blunt cold long guarded loud clear never very"
    clean, versions = complete_versions(text, tagged(text), TinyBPE(text), "<mask>")
    mild = [v for v in versions if "mild" in v["kinds"]]
    assert len(mild) == 6
    assert len({v["token_sha256"] for v in mild} | {clean}) == 7
    strong, = [v for v in versions if "strong" in v["kinds"]]
    assert strong["text"].endswith("never very")


def test_physical_alias_shares_one_variant():
    text = "very quiet"
    _, variants = complete_versions(text, tagged(text), TinyBPE(text), "<mask>")
    only, = variants
    assert only["text"] == "very <mask>" and only["kinds"] == ["mild", "strong"]
