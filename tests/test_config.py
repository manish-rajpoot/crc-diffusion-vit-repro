from pathlib import Path

import pytest

from crcdiff.config import ConfigError, config_hash, load_config, require

ROOT = Path(__file__).resolve().parents[1]
UNDECIDED = ["image.resolution", "starc9.roles.val", "starc9.roles.test", "starc9.tiles_per_class.train",
             "starc9.tiles_per_class.val", "starc9.tiles_per_class.test", "starc9.download.max_total_tiles",
             "crc_histo.split.ratios", "crc_histo.label_fractions", "train.epochs", "generator.epochs",
             "train.total_steps", "train.warmup_steps", "train.eval_every", "sweep"]


@pytest.mark.parametrize("key", UNDECIDED)
def test_default_config_leaves_protocol_choices_undecided(key):
    with pytest.raises(ConfigError, match="undecided"):
        require(load_config(), key)


def test_amendment1_overlay_is_opt_in_and_holds_the_approved_values():
    cfg = load_config([ROOT / "config" / "amendment1.yaml"])
    assert require(cfg, "image.resolution") == 128
    assert (require(cfg, "starc9.roles.val"), require(cfg, "starc9.roles.test")) == ("stanford_small", "tcga20k")
    assert require(cfg, "starc9.tiles_per_class") == {"train": 2000, "val": "all", "test": "all"}
    assert require(cfg, "starc9.download.max_total_tiles") == 56000
    assert require(cfg, "crc_histo.split.ratios") == {"train": 0.6, "val": 0.2, "test": 0.2}
    assert require(cfg, "crc_histo.label_fractions") == [0.1, 0.2, 1.0]


def test_cli_overrides_change_every_protocol_choice():
    cfg = load_config(overrides=["image.resolution=224", "starc9.roles.test=stanford_large", "starc9.roles.val=tcga20k",
                                 "starc9.tiles_per_class.train=1000",
                                 "crc_histo.split.ratios={train: 0.7, val: 0.1, test: 0.2}"])
    assert require(cfg, "image.resolution") == 224
    assert require(cfg, "starc9.roles.test") == "stanford_large"
    assert require(cfg, "starc9.tiles_per_class.train") == 1000
    assert require(cfg, "crc_histo.split.ratios")["train"] == 0.7


def test_unknown_override_key_is_rejected():
    with pytest.raises(ConfigError):
        load_config(overrides=["image.resolutoin=128"])


def test_config_hash_is_stable_and_sensitive():
    a, b = load_config(), load_config()
    assert config_hash(a) == config_hash(b)
    assert config_hash(a) != config_hash(load_config(overrides=["seed=1"]))


def test_no_config_enables_pretrained_weights():
    for f in [None, "smoke.yaml", "amendment1.yaml"]:
        cfg = load_config([ROOT / "config" / f] if f else None)
        for m in cfg["model"].values():
            assert m["pretrained"] is False and m["external_reference"] is False


def test_evaluation_sources_have_expected_totals():
    src = load_config()["starc9"]["sources"]
    assert src["tcga20k"]["expected_total"] == 20000 and src["stanford_small"]["expected_total"] == 18000


def test_markers_are_registered_and_strict():
    import tomllib

    ini = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["pytest"]["ini_options"]
    assert "--strict-markers" in ini["addopts"]
    assert {m.split(":")[0] for m in ini["markers"]} >= {"gpu", "localdata"}


def test_library_code_does_not_name_the_proposed_sets():
    """The proposed val/test sources may appear in configs only, never in library code."""
    for p in (ROOT / "src" / "crcdiff").glob("*.py"):
        text = p.read_text(encoding="utf-8").lower()
        for word in ("tcga", "stanford"):
            assert word not in text, f"{p.name} hard-codes '{word}'"


def test_min_class_share_is_decided_in_the_base_config():
    """Decision 15 (approved 2026-11-18): 0.05 in default.yaml and in the Amendment 1 overlay."""
    assert require(load_config(), "crc_histo.split.min_class_share") == 0.05
    assert require(load_config([ROOT / "config" / "amendment1.yaml"]), "crc_histo.split.min_class_share") == 0.05
