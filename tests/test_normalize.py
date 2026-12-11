import random
import unicodedata

import pytest

from fidel.text.normalize import (
    DEFAULT,
    FOURTH_ORDER_MAP,
    HOMOPHONE_MAP,
    HOMOPHONE_UNMAPPED,
    NormalizeConfig,
    normalize,
    split_sentences,
    tokenize_bm25,
)

# ---------------------------------------------------------------- homophone folding

# Every vowel order of every folded series, written out by hand.
SERIES = [
    ("ሐሑሒሓሔሕሖ", "ሀሁሂሃሄህሆ"),
    ("ኀኁኂኃኄኅኆ", "ሀሁሂሃሄህሆ"),
    ("ሠሡሢሣሤሥሦ", "ሰሱሲሳሴስሶ"),
    ("ዐዑዒዓዔዕዖ", "አኡኢኣኤእኦ"),
    ("ፀፁፂፃፄፅፆ", "ጸጹጺጻጼጽጾ"),
]


@pytest.mark.parametrize(("source", "target"), SERIES)
def test_every_order_of_every_series_folds(source, target):
    assert len(source) == len(target) == 7
    for src, dst in zip(source, target, strict=True):
        assert normalize(src) == dst, f"{src} should fold to {dst}"


@pytest.mark.parametrize(("source", "target"), SERIES)
def test_canonical_series_is_unchanged(source, target):
    assert normalize(target) == target


def test_eighth_slot_extras_fold():
    assert normalize("ሧ") == "ሷ"
    assert normalize("ኇ") == "ሇ"
    assert normalize("ሗ") == "ኋ"


def test_hwa_spellings_of_after_normalize_to_the_same_string():
    assert normalize("በሗላ") == normalize("በኋላ") == "በኋላ"


def test_letters_without_a_canonical_twin_are_left_alone():
    for char in HOMOPHONE_UNMAPPED:
        assert normalize(char) == char


_PREFIXES = {
    "HH": "H",
    "X": "H",
    "SZ": "S",
    "PHARYNGEAL ": "GLOTTAL ",
    "TZ": "TS",
}


def test_mapping_keeps_the_vowel_according_to_unicode_names():
    """Each folded pair differs only in its consonant, never in its vowel.

    ሗ (HHWA) -> ኋ (XWAA) is the one exception: Unicode names its vowels differently, but a
    native speaker confirmed both are the same "hwa" sound.
    """
    for src, dst in HOMOPHONE_MAP.items():
        if src == "ሗ":
            continue
        src_name = unicodedata.name(src).removeprefix("ETHIOPIC SYLLABLE ")
        dst_name = unicodedata.name(dst).removeprefix("ETHIOPIC SYLLABLE ")
        prefix = next(p for p in _PREFIXES if src_name.startswith(p))
        assert _PREFIXES[prefix] + src_name.removeprefix(prefix) == dst_name, (src, dst)


def test_homophone_spellings_of_country_normalize_to_the_same_string():
    assert normalize("ሀገር") == normalize("ሐገር") == normalize("ኀገር") == "ሀገር"


def test_real_words_fold():
    assert normalize("ፀሐይ") == "ጸሀይ"  # sun
    assert normalize("ሥራ") == "ስራ"  # work
    assert normalize("ዓመት") == "ኣመት"  # year
    assert normalize("ሕዝብ") == "ህዝብ"  # people


def test_homophone_folding_can_be_switched_off():
    config = NormalizeConfig(fold_homophones=False)
    assert normalize("ሐገር ሠራ ዓመት ፀሐይ", config) == "ሐገር ሠራ ዓመት ፀሐይ"


# ---------------------------------------------------------------- fourth-order folding


def test_fourth_order_folding_is_off_by_default():
    assert not DEFAULT.fold_fourth_order
    assert normalize("ሃ ኣ") == "ሃ ኣ"


def test_fourth_order_folding_when_on():
    config = NormalizeConfig(fold_fourth_order=True)
    assert normalize("ሃ ኣ", config) == "ሀ አ"
    # Composed with homophone folding: ሓ -> ሃ -> ሀ, ኃ -> ሃ -> ሀ, ዓ -> ኣ -> አ.
    assert normalize("ሓ ኃ ዓ", config) == "ሀ ሀ አ"
    assert normalize("ዓመት", config) == "አመት"


def test_fourth_order_folding_alone():
    config = NormalizeConfig(fold_homophones=False, fold_fourth_order=True)
    assert normalize("ሃ ኣ ሓ ዓ", config) == "ሀ አ ሓ ዓ"
    assert set(FOURTH_ORDER_MAP) == {"ሃ", "ኣ"}


# ---------------------------------------------------------------- spacing and Unicode


def test_wordspace_becomes_space():
    assert normalize("ኢትዮጵያ፡ሀገር") == "ኢትዮጵያ ሀገር"
    assert normalize("ኢትዮጵያ፡ሀገር", NormalizeConfig(wordspace_to_space=False)) == "ኢትዮጵያ፡ሀገር"


def test_double_wordspace_becomes_full_stop():
    assert normalize("ሀገር ናት፡፡ ዋና") == "ሀገር ናት። ዋና"
    assert normalize("ሀገር ናት፡ ፡ዋና") == "ሀገር ናት።ዋና"
    config = NormalizeConfig(double_wordspace_to_full_stop=False)
    assert normalize("ሀገር ናት፡፡ ዋና", config) == "ሀገር ናት ዋና"


def test_ascii_double_colon_after_ethiopic_becomes_full_stop():
    assert normalize("ሀገር ናት:: ዋና ከተማ") == "ሀገር ናት። ዋና ከተማ"
    assert split_sentences(normalize("አንድ ነው:: ሁለት ነው::")) == ["አንድ ነው።", "ሁለት ነው።"]
    # A longer run of colons is one full stop, so a second pass changes nothing.
    assert normalize("ነው::::") == normalize(normalize("ነው::::")) == "ነው።"


def test_ascii_double_colon_elsewhere_is_left_alone():
    assert normalize("std::vector") == "std::vector"
    assert normalize("ናት :: ዋና") == "ናት :: ዋና"  # not directly after an Ethiopic character
    assert normalize("12:: ሀ") == "12:: ሀ"


def test_ascii_double_colon_can_be_switched_off():
    config = NormalizeConfig(ascii_double_colon_to_full_stop=False)
    assert normalize("ሀገር ናት:: ዋና", config) == "ሀገር ናት:: ዋና"


def test_whitespace_collapses():
    assert normalize("  ሰላም \t\n  አለም  ") == "ሰላም አለም"
    assert normalize(" a  b ", NormalizeConfig(collapse_whitespace=False)) == " a  b "


def test_zero_width_characters_are_removed():
    assert normalize("ሰላ​ም‍") == "ሰላም"


def test_nfc():
    decomposed = "Café"
    assert normalize(decomposed) == "Café"
    assert normalize(decomposed, NormalizeConfig(nfc=False)) == decomposed


def test_english_passes_through_unchanged():
    text = "The quick brown fox jumps over the lazy dog. Is it 3:15? Yes!"
    assert normalize(text) == text


# ---------------------------------------------------------------- idempotence

SAMPLES = [
    "ሀገር ሐገር ኀገር",
    "ፀሐይ ሥራ ዓመት ሕዝብ ኃይለ ሥላሴ",
    "ሃ ኣ ሓ ዓ ኃ",
    "ኢትዮጵያ፡በአፍሪካ፡ቀንድ፡የምትገኝ፡ሀገር፡ናት፡፡",
    "ነው:: ነው::: ነው:::: ነው፡:: ።:: std::vector",
    "በሗላ በኋላ",
    "Mixed ጽሑፍ with English, ፩፪፫ and 123.",
]

CONFIGS = [DEFAULT, NormalizeConfig(fold_fourth_order=True)]


@pytest.mark.parametrize("config", CONFIGS)
def test_normalize_is_idempotent(config):
    rng = random.Random(0)
    alphabet = [chr(c) for c in range(0x1200, 0x137D)] + list(" \t\n.?!:::​")
    randoms = ["".join(rng.choices(alphabet, k=40)) for _ in range(500)]
    for text in SAMPLES + randoms:
        once = normalize(text, config)
        assert normalize(once, config) == once, repr(text)


# ---------------------------------------------------------------- sentence splitting


def test_split_real_amharic_sentences():
    text = (
        "ኢትዮጵያ በአፍሪካ ቀንድ የምትገኝ ሀገር ናት። የኢትዮጵያ ዋና ከተማ አዲስ አበባ ነው። "
        "ኢትዮጵያ ስንት ክልሎች አሏት? አባይ ወንዝ ከጣና ሀይቅ ይነሳል!"
    )
    assert split_sentences(text) == [
        "ኢትዮጵያ በአፍሪካ ቀንድ የምትገኝ ሀገር ናት።",
        "የኢትዮጵያ ዋና ከተማ አዲስ አበባ ነው።",
        "ኢትዮጵያ ስንት ክልሎች አሏት?",
        "አባይ ወንዝ ከጣና ሀይቅ ይነሳል!",
    ]


def test_split_on_ethiopic_question_mark_and_keep_trailing_text():
    assert split_sentences("ስምህ ማን ነው፧ እኔ አበበ ነኝ") == ["ስምህ ማን ነው፧", "እኔ አበበ ነኝ"]


def test_split_keeps_runs_of_marks_and_closing_quotes_together():
    assert split_sentences("እውነት ነው?! አዎ።") == ["እውነት ነው?!", "አዎ።"]
    assert split_sentences("«ሰላም ነው።» ቀጣዩ።") == ["«ሰላም ነው።»", "ቀጣዩ።"]


def test_split_does_not_break_on_abbreviation_dots():
    text = "የአድዋ ጦርነት በ1888 ዓ.ም. ተካሄደ። ሁለተኛ ዓረፍተ ነገር።"
    assert split_sentences(text) == ["የአድዋ ጦርነት በ1888 ዓ.ም. ተካሄደ።", "ሁለተኛ ዓረፍተ ነገር።"]


def test_split_after_normalizing_double_wordspace():
    assert split_sentences(normalize("አንድ ነው፡፡ ሁለት ነው፡፡")) == ["አንድ ነው።", "ሁለት ነው።"]


def test_split_empty_and_whitespace():
    assert split_sentences("") == []
    assert split_sentences("   ") == []


# ---------------------------------------------------------------- BM25 tokenizer


def test_tokenize_strips_ethiopic_punctuation():
    assert tokenize_bm25("ሰላም፣ እንዴት ነህ፧ ደህና ነኝ። ፩፤ ፪፥ ፦ ፨ ፠") == [
        "ሰላም",
        "እንዴት",
        "ነህ",
        "ደህና",
        "ነኝ",
        "፩",
        "፪",
    ]


def test_tokenize_folds_and_lowercases_latin():
    assert tokenize_bm25("ሐገር and ሀገር in WIKIPEDIA, (2024).") == [
        "ሀገር",
        "and",
        "ሀገር",
        "in",
        "wikipedia",
        "2024",
    ]


def test_tokenize_leaves_ethiopic_numerals_as_they_are():
    assert tokenize_bm25("በ፲፱፻ ዓ.ም.") == ["በ፲፱፻", "ኣ", "ም"]


def test_tokenize_flags_switch_steps_off():
    config = NormalizeConfig(strip_punctuation=False, lowercase=False)
    assert tokenize_bm25("Addis ሰላም።", config) == ["Addis", "ሰላም።"]
