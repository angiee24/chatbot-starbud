"""Unit tests for Indonesian text preprocessing and normalization."""

from src.preprocessing.text_normalizer import normalize_text


def test_preserve_short_greetings_and_keywords():
    assert normalize_text("p") == "p"
    assert normalize_text("halo") == "halo"
    assert normalize_text("QRIS") == "qris"
    assert normalize_text("Wi-Fi") == "wifi"


def test_slang_and_abbreviation_normalization():
    assert normalize_text("starbud dmn?") == "starbud di mana"
    assert normalize_text("brp hrg kopi susu?") == "berapa harga kopi susu"
    assert normalize_text("ada free wi-fi sm colokan gak?") == "ada wifi gratis sama colokan tidak"


def test_preserve_menu_fractions_and_percentages():
    assert "1/2" in normalize_text("Telur ½ Matang")
    assert "10%" in normalize_text("Ada diskon 10%?")


def test_safe_typo_correction_without_corrupting_ood():
    assert "alamat" in normalize_text("almat starbudd")
    assert normalize_text("siapa prabowo presiden") == "siapa prabowo presiden"
