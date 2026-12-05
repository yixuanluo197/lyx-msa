import re
from types import SimpleNamespace

import pytest

from text_adjective_masking_pilot.fairseq_worker import AlignedBPE, clean_with_offsets, find_mask


class ByteEncoder:
    """Synthetic per-byte pieces with a merge that consumes a leading space."""

    pat = re.compile(r" ?\w+|[^\w ]+| +")
    byte_encoder = {i: chr(i) for i in range(256)}
    encoder = {chr(i): i for i in range(256)} | {" g": 300}

    def bpe(self, value):
        if value.startswith(" g"):
            return " ".join([" g".replace(" ", "§"), *value[2:]])
        return " ".join(value.replace(" ", "§"))

    def encode(self, text):
        return [self.encoder[piece] for match in self.pat.finditer(text)
                for piece in self.bpe(match.group()).split()]


def test_offsets_keep_raw_punctuation_and_align_after_meld_ascii_filter():
    text, intervals = clean_with_offsets("MELD", " \r\nI’m sad. ")
    assert text == "Im sad."
    assert intervals[1] == (5, 6)
    assert intervals[-1] == (10, 11)
    text, intervals = clean_with_offsets("IEMOCAP", "an\r\nold")
    assert text == "an old"
    assert intervals[2] == (2, 4)


def test_dictionary_special_and_non_target_bpe_survive_splice():
    class Dictionary:
        @staticmethod
        def index(s):
            return int(s) + 10

        @staticmethod
        def bos():
            return 0

        @staticmethod
        def eos():
            return 2

    encoder = ByteEncoder()
    encoder.encoder = encoder.encoder | {"§": ord(" "), "§g": 300}
    dictionary = Dictionary()
    bpe = AlignedBPE("IEMOCAP", "not good!", lambda _dataset, text: text, encoder, dictionary, 50264)
    assert bpe.piece_count("not good!", 4, 8) == 4
    assert bpe.edited([(4, 8)]) == [0, ord("n")+10, ord("o")+10, ord("t")+10, 50264, ord("!")+10, 2]
    assert bpe.indices(5, 8) == [4, 5, 6]
    with pytest.raises(ValueError, match="overlapping"):
        bpe.edited([(4, 8), (5, 8)])
    assert find_mask(SimpleNamespace(symbols=["<s>", "</s>", "<mask>"])) == ("<mask>", 2)


def test_truncated_raw_spans_are_ineligible():
    encoder = ByteEncoder()
    encoder.encoder = encoder.encoder | {"§": ord(" "), "§g": 300}
    dic = SimpleNamespace(index=int)
    text = "a" * 510 + " good"
    bpe = AlignedBPE("IEMOCAP", text, lambda _dataset, raw: raw, encoder, dic, 50264)
    assert len(bpe.ids) > 510
    assert bpe.indices(511, 515) is None
