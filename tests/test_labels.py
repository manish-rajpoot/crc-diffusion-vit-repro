import pytest

from crcdiff.config import load_config
from crcdiff.labels import UnknownClassError, canonical_class, class_of_member, class_to_index

STARC = ["ADI", "BLD", "FCT", "LYM", "MUC", "MUS", "NCS", "NOR", "TUM"]


def test_starc9_label_mapping_is_fixed_by_config_order():
    cfg = load_config()
    assert cfg["starc9"]["classes"] == STARC
    assert class_to_index(cfg["starc9"]["classes"]) == {c: i for i, c in enumerate(STARC)}


def test_crc_label_mapping():
    cfg = load_config()
    assert class_to_index(cfg["crc_histo"]["classes"]) == {"epithelial": 0, "fibroblast": 1, "inflammatory": 2, "others": 3}


def test_duplicate_class_names_rejected():
    with pytest.raises(ValueError):
        class_to_index(["A", "B", "A"])


def test_member_class_from_parent_folder():
    assert class_of_member("STANFORD-TCGA-CRC-HE-20K-NORMALIZED/TUM/TUM_0001.png", STARC) == "TUM"


def test_member_class_from_zip_hint_and_agreement():
    assert class_of_member("ADI_0001.png", STARC, class_hint="ADI") == "ADI"
    assert class_of_member("ADI/ADI_0001.png", STARC, class_hint="ADI") == "ADI"
    with pytest.raises(UnknownClassError):
        class_of_member("TUM/TUM_0001.png", STARC, class_hint="ADI")


def test_unknown_folder_is_an_error_not_a_guess():
    with pytest.raises(UnknownClassError):
        class_of_member("SET/STR/STR_0001.png", STARC)
    with pytest.raises(UnknownClassError):
        class_of_member("lonely.png", STARC)


def test_alias_maps_foreign_folder_name():
    assert canonical_class("STR", STARC, {"STR": "FCT"}) == "FCT"
    assert class_of_member("SET/STR/x.png", STARC, {"STR": "FCT"}) == "FCT"
