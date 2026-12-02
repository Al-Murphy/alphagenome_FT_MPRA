"""Tests for scripts/zeroshot_base_AG_mpra_predict.py (dummy model, no weights)."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import pytest
from alphagenome.models import dna_output
from alphagenome_research.model import dna_model, one_hot_encoder

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "zeroshot_base_AG_mpra_predict.py"
spec = importlib.util.spec_from_file_location("zeroshot_script", SCRIPT)
zs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(zs)

HUMAN = dna_model.Organism.HOMO_SAPIENS
DNASE = dna_output.OutputType.DNASE
CAGE = dna_output.OutputType.CAGE
L = 2048
# DNASE: tracks 0,1 real (K562, HepG2), track 2 padding. Value of real track t at
# every position = (t + 1) * (number of non-N bases at that position).
CURIES = {DNASE: ["EFO:0002067", "EFO:0001187", ""], CAGE: ["EFO:0002067", ""]}
PADDING = {DNASE: [False, False, True], CAGE: [False, True]}


class _Meta:
    strand_reindexing = jnp.array([], dtype=jnp.int32)

    def __init__(self):
        self.padding = {k: np.array(v) for k, v in PADDING.items()}

    def get(self, output_type):
        if output_type not in CURIES:
            return None
        return pd.DataFrame({"ontology_curie": CURIES[output_type]})


class _Ctx:
    _device = jax.devices()[0]


class _DummyModel:
    """Mimics the real model: padding tracks are NaN in the raw `_predict` output."""

    def __init__(self):
        self._one_hot_encoder = one_hot_encoder.DNAOneHotEncoder()
        self._device_context = _Ctx()
        self._params, self._state = {}, {}
        self._metadata = {HUMAN: _Meta(), dna_model.Organism.MUS_MUSCULUS: _Meta()}
        self.calls = []  # (one_hot batch, negative_strand_mask)

    def _predict(self, params, state, seqs, org_idx, *, requested_outputs,
                 negative_strand_mask, strand_reindexing):
        arr = np.asarray(seqs)
        self.calls.append((arr, np.asarray(negative_strand_mask), np.asarray(org_idx)))
        base = arr.sum(-1)  # (B, S)
        out = {}
        for ot in requested_outputs:
            pads = PADDING[ot]
            tracks = [np.full_like(base, np.nan) if p else base * (t + 1)
                      for t, p in enumerate(pads)]
            out[ot] = jnp.asarray(np.stack(tracks, -1), dtype=jnp.float32)
        return out


def _batch(model, seqs, *, ontology_terms=None, outputs=(DNASE,), **kw):
    return zs.predict_batch(
        model, seqs, window_bps=kw.pop("window_bps", [None] * len(seqs)),
        organism=HUMAN, output_types=outputs, ontology_terms=ontology_terms,
        pooling=kw.pop("pooling", "mean"), **kw)


def test_default_no_curie_is_not_nan_and_drops_padding_tracks():
    seqs = ["A" * L, "N" * (L // 2) + "C" * (L // 2)]
    res = _batch(_DummyModel(), seqs)
    vals = [r["DNASE"] for r in res]
    assert not any(np.isnan(vals))
    # mean over the two real tracks (1 and 2) -> 1.5 * mean(base)
    assert vals == pytest.approx([1.5, 0.75])


def test_ontology_filter_matches_track_masks():
    from alphagenome.data import ontology
    res = _batch(_DummyModel(), ["A" * L], ontology_terms=[ontology.from_curie("EFO:0001187")])
    assert res[0]["DNASE"] == pytest.approx(2.0)  # only track 1


def test_center_window_uses_given_window_not_stripped_length():
    seq = "N" * 1000 + "A" * 48 + "N" * 1000
    res = _batch(_DummyModel(), [seq], pooling="center_window", window_bps=[48])
    assert res[0]["DNASE"] == pytest.approx(1.5 * 48)


def test_reverse_complement_runs_negative_strand_pass_and_averages():
    m = _DummyModel()
    seq = "A" * (L - 4) + "CCCC"
    res = _batch(m, [seq], use_reverse_complement=True, pooling="sum")
    assert len(m.calls) == 2
    assert not m.calls[0][1].any() and m.calls[1][1].all()
    # second pass received the reverse complement
    rc_expected = np.asarray(m._one_hot_encoder.encode("GGGG" + "T" * (L - 4)))
    assert np.array_equal(m.calls[1][0][0], rc_expected)
    assert res[0]["DNASE"] == pytest.approx(1.5 * L)


def test_organism_index_uses_converter():
    m = _DummyModel()
    zs.predict_batch(m, ["A" * L], window_bps=[None], organism=dna_model.Organism.MUS_MUSCULUS,
                     output_types=[DNASE], ontology_terms=None, pooling="mean")
    assert m.calls[0][2].tolist() == [1]


def test_unequal_lengths_raise():
    with pytest.raises(ValueError, match="same length"):
        _batch(_DummyModel(), ["A" * L, "A" * (L * 2)])


@pytest.mark.parametrize("bad", [3000, 100, -2048])
def test_validate_standardize_length_rejects(bad):
    with pytest.raises(ValueError):
        zs.validate_standardize_length(bad)


@pytest.mark.parametrize("ok", [0, 2048, 4096])
def test_validate_standardize_length_accepts(ok):
    zs.validate_standardize_length(ok)


def test_assemble_constructs_honours_template():
    tpl = "{promoter}{left_adapter}{insert}{right_adapter}{barcode}"
    (c,), (n,) = zs.assemble_constructs(
        ["acgt"], template=tpl, left_adapter="LL", right_adapter="RR",
        promoter="PP", barcode="BB", standardize_length_bp=0)
    assert c == "PPLLACGTRRBB" and n == 12
    (d,), _ = zs.assemble_constructs(
        ["ACGT"], template=zs_default_template(), left_adapter="LL", right_adapter="RR",
        promoter="PP", barcode="BB", standardize_length_bp=0)
    assert d == "LLACGTRRPPBB"


def zs_default_template():
    return "{left_adapter}{insert}{right_adapter}{promoter}{barcode}"


def _run_main(monkeypatch, tmp_path, model, extra):
    tmp_path.mkdir(parents=True, exist_ok=True)
    tsv = tmp_path / "in.tsv"
    pd.DataFrame({"sequence": ["ACGT" * 50, "TTGCA" * 40], "score": [1.0, 2.0]}).to_csv(
        tsv, sep="\t", index=False)
    out = tmp_path / "out"
    monkeypatch.setattr(zs, "load_model", lambda *a, **k: model)
    monkeypatch.setattr(sys, "argv", ["x", "--input", str(tsv), "--output_dir", str(out),
                                      "--standardize_length", "2048", "--batch_size", "2", *extra])
    zs.main()
    (pred,) = out.glob("predictions_*.csv")
    (metrics,) = out.glob("metrics_summary_*.csv")
    return pd.read_csv(pred), pd.read_csv(metrics)


def test_main_two_rows_default_config_not_all_nan(monkeypatch, tmp_path):
    preds, metrics = _run_main(monkeypatch, tmp_path, _DummyModel(),
                               ["--output_types", "DNASE", "CAGE"])
    assert len(preds) == 2
    for col in ("DNASE", "CAGE"):
        assert preds[col].notna().all()
    assert (metrics["n_valid"] == 2).all()


def test_main_passes_construct_template(monkeypatch, tmp_path):
    m = _DummyModel()
    _run_main(monkeypatch, tmp_path, m, [
        "--output_types", "DNASE", "--promoter", "GGGGGGGG",
        "--construct_template", "{promoter}{insert}"])
    first = np.asarray(m.calls[0][0])[0]
    decoded = "".join("ACGT"[i] if row.any() else "N" for row in first for i in [row.argmax()])
    stripped = decoded.strip("N")
    assert stripped.startswith("GGGGGGGG") and stripped.endswith("ACGT" * 50)


def test_main_reverse_complement_flag_is_live(monkeypatch, tmp_path):
    m = _DummyModel()
    _run_main(monkeypatch, tmp_path, m, ["--output_types", "DNASE", "--reverse_complement_avg"])
    assert any(call[1].all() for call in m.calls)


def test_main_rejects_bad_standardize_length(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        _run_main(monkeypatch, tmp_path, _DummyModel(), ["--standardize_length", "3000"])


def test_bfloat16_outputs_are_pooled_in_float32():
    class _BF16(_DummyModel):
        def _predict(self, *a, **k):
            out = super()._predict(*a, **k)
            return {ot: v.astype(jnp.bfloat16) for ot, v in out.items()}

    res = _batch(_BF16(), ["A" * L], pooling="sum")
    assert res[0]["DNASE"] == pytest.approx(1.5 * L, rel=1e-3)


# ---- position-shift test-time augmentation --------------------------------


def test_shift_sequence_moves_content_and_keeps_length():
    s = "NNNNACGTNNNN"
    assert zs.shift_sequence(s, 2) == "NNNNNNACGTNN"
    assert zs.shift_sequence(s, -3) == "NACGTNNNNNNN"
    assert zs.shift_sequence(s, 0) == s


def test_shift_sequence_refuses_to_drop_real_bases():
    with pytest.raises(ValueError, match="push real sequence"):
        zs.shift_sequence("ACGTNN", 3)


def test_random_shifts_reproducible_and_do_not_touch_global_rng():
    np.random.seed(123)
    before = np.random.get_state()[1].copy()
    a = zs.get_random_position_shifts(20, 3, 7)
    b = zs.get_random_position_shifts(20, 3, 7)
    c = zs.get_random_position_shifts(20, 3, 8)
    assert a == b and a != c
    assert a[0] == 0 and len(a) == 4 and len(set(a)) == 4
    assert all(1 <= abs(x) <= 20 for x in a[1:])
    assert np.array_equal(np.random.get_state()[1], before)


def test_pool_track_center_override():
    v = np.zeros((100, 1))
    v[70:80] = 1.0
    assert zs.pool_track(v, pooling="center_window", center_window_bp=10, center=75) == 10
    assert zs.pool_track(v, pooling="center_window", center_window_bp=10) == 0


def test_pooling_window_follows_shifted_insert():
    insert = 48
    seq = "N" * ((L - insert) // 2) + "A" * insert + "N" * ((L - insert) // 2)
    kw = dict(pooling="center_window", window_bps=[insert])
    base = _batch(_DummyModel(), [seq], **kw)[0]["DNASE"]
    shifted = _batch(_DummyModel(), [seq], shifts=[[17]], **kw)[0]["DNASE"]
    assert base == pytest.approx(1.5 * insert)
    # window pinned at L//2 would give a partial overlap; following gives all of it
    assert shifted == pytest.approx(1.5 * insert)


def test_shifts_cross_with_strands_and_average():
    m = _DummyModel()
    seq = "N" * 1000 + "A" * 48 + "N" * 1000
    _batch(m, [seq, seq], shifts=[[0, 5, -5], [0, 3, -3]], use_reverse_complement=True,
           pooling="center_window", window_bps=[48, 48])
    assert len(m.calls) == 6  # 3 shifts x 2 strands
    assert [bool(c[1].all()) for c in m.calls] == [False, True] * 3


def test_ragged_shifts_rejected():
    with pytest.raises(ValueError, match="same length"):
        _batch(_DummyModel(), ["A" * L, "A" * L], shifts=[[0, 1], [0]])


def test_main_position_shift_is_seeded_and_batch_size_independent(monkeypatch, tmp_path):
    common = ["--output_types", "DNASE", "--use_position_shift", "--max_shift", "20",
              "--random_seed", "5", "--center_window_bp", "0"]
    a, _ = _run_main(monkeypatch, tmp_path / "a", _DummyModel(), common)
    b, _ = _run_main(monkeypatch, tmp_path / "b", _DummyModel(), common)
    c, _ = _run_main(monkeypatch, tmp_path / "c", _DummyModel(), common + ["--batch_size", "1"])
    np.testing.assert_allclose(a["DNASE"], b["DNASE"])
    np.testing.assert_allclose(a["DNASE"], c["DNASE"])


def test_main_rejects_max_shift_larger_than_padding(monkeypatch, tmp_path):
    with pytest.raises(SystemExit):
        _run_main(monkeypatch, tmp_path, _DummyModel(),
                  ["--use_position_shift", "--max_shift", "5000"])


# ---- review follow-ups ------------------------------------------------------


def test_auto_window_mean_removes_length_confound():
    """Same per-base signal, different construct lengths -> same auto-window score."""
    short = "N" * 1000 + "A" * 48 + "N" * 1000
    long_ = "N" * 976 + "A" * 96 + "N" * 976
    m = _DummyModel()
    summed = _batch(m, [short, long_], pooling="center_window", window_bps=[48, 96])
    meaned = _batch(m, [short, long_], pooling="center_window", window_bps=[48, 96],
                    window_reduce="mean")
    assert summed[1]["DNASE"] == pytest.approx(2 * summed[0]["DNASE"])  # the confound
    assert meaned[0]["DNASE"] == pytest.approx(meaned[1]["DNASE"]) == pytest.approx(1.5)


def test_pool_track_rejects_unknown_window_reduce():
    with pytest.raises(ValueError, match="window_reduce"):
        zs.pool_track(np.ones((10, 1)), pooling="center_window", center_window_bp=4,
                      window_reduce="median")


def test_main_auto_window_is_length_independent(monkeypatch, tmp_path):
    # Inserts of 200 and 400 bp of A: identical per-base signal, so the auto
    # (mean) window must give the same score for both.
    tsv = tmp_path / "in.tsv"
    pd.DataFrame({"sequence": ["A" * 200, "A" * 400], "score": [1.0, 2.0]}).to_csv(
        tsv, sep="\t", index=False)
    out = tmp_path / "out"
    monkeypatch.setattr(zs, "load_model", lambda *a, **k: _DummyModel())
    monkeypatch.setattr(sys, "argv", ["x", "--input", str(tsv), "--output_dir", str(out),
                                      "--standardize_length", "2048", "--output_types",
                                      "DNASE", "--center_window_bp", "0"])
    zs.main()
    (pred,) = out.glob("predictions_*.csv")
    vals = pd.read_csv(pred)["DNASE"].tolist()
    assert vals == pytest.approx([1.5, 1.5])


def test_missing_input_fails_before_model_load(monkeypatch, tmp_path):
    def _boom(*a, **k):
        raise AssertionError("model loaded before --input was checked")

    monkeypatch.setattr(zs, "load_model", _boom)
    for argv in (["x"], ["x", "--input", str(tmp_path / "nope.tsv")]):
        monkeypatch.setattr(sys, "argv", argv)
        with pytest.raises(SystemExit):
            zs.main()


def test_device_choices_exclude_none(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["x", "--help"])
    with pytest.raises(SystemExit):
        zs.main()
    out = capsys.readouterr().out
    assert "{cpu,gpu,tpu}" in out and "None,cpu" not in out


def test_default_standardize_length_is_16384_and_short_lengths_warn(monkeypatch, tmp_path, capsys):
    m = _DummyModel()
    monkeypatch.setattr(sys, "argv", ["x"])
    tsv = tmp_path / "in.tsv"
    pd.DataFrame({"sequence": ["ACGT" * 50, "TTGCA" * 40], "score": [1.0, 2.0]}).to_csv(
        tsv, sep="\t", index=False)
    monkeypatch.setattr(zs, "load_model", lambda *a, **k: m)
    monkeypatch.setattr(sys, "argv", ["x", "--input", str(tsv), "--output_types", "DNASE",
                                      "--output_dir", str(tmp_path / "o")])
    zs.main()
    assert m.calls[0][0].shape[1] == 16384
    assert "WARNING: --standardize_length" not in capsys.readouterr().err
    _run_main(monkeypatch, tmp_path / "short", _DummyModel(), ["--output_types", "DNASE"])
    assert "WARNING: --standardize_length 2048" in capsys.readouterr().err


def test_runs_with_different_settings_do_not_overwrite(monkeypatch, tmp_path):
    tsv = tmp_path / "in.tsv"
    pd.DataFrame({"sequence": ["ACGT" * 50, "TTGCA" * 40], "score": [1.0, 2.0]}).to_csv(
        tsv, sep="\t", index=False)
    out = tmp_path / "out"
    monkeypatch.setattr(zs, "load_model", lambda *a, **k: _DummyModel())
    for extra in ([], ["--reverse_complement_avg"], ["--center_window_bp", "0"],
                  ["--promoter", "GGGG"]):
        monkeypatch.setattr(sys, "argv", ["x", "--input", str(tsv), "--output_dir", str(out),
                                          "--standardize_length", "2048",
                                          "--output_types", "DNASE", *extra])
        zs.main()
    assert len(list(out.glob("predictions_*.csv"))) == 4
    assert len(list(out.glob("metrics_summary_*.csv"))) == 4
    assert len(list(out.glob("run_config_*.json"))) == 4


def test_run_name_overrides_tag(monkeypatch, tmp_path):
    _run_main(monkeypatch, tmp_path, _DummyModel(),
              ["--output_types", "DNASE", "--run_name", "my run:1"])
    assert (tmp_path / "out" / "predictions_my-run-1.csv").exists()


def test_save_plot_uses_log1p_values(monkeypatch, tmp_path):
    pytest.importorskip("matplotlib")
    import matplotlib.axes

    seen = {}
    orig = matplotlib.axes.Axes.scatter

    def _spy(self, x, y, *a, **k):
        seen["x"], seen["y"] = np.asarray(x), np.asarray(y)
        return orig(self, x, y, *a, **k)

    monkeypatch.setattr(matplotlib.axes.Axes, "scatter", _spy)
    preds, _ = _run_main(monkeypatch, tmp_path, _DummyModel(),
                         ["--output_types", "DNASE", "--save_plot"])
    np.testing.assert_allclose(seen["x"], np.log1p(preds["DNASE"].values), rtol=1e-6)
    assert list((tmp_path / "out").glob("best_DNASE_scatter_*.png"))


# ---- the construct must agree with alphagenome_ft_mpra.data --------------------
#
# The usage examples in this script's docstring are the only place that tells a
# user which fixed tail to append to a lentiMPRA insert. They once named the
# pre-correction tail (the reverse primer copied without reverse-complementing
# it), which scores ~0.02 Pearson worse because it is not the sequence the
# reporter presents. These tests pin the script to the constants in
# alphagenome_ft_mpra.data so the two cannot drift apart again.


def test_default_template_puts_promoter_directly_after_insert():
    """Why `--promoter LENTIMPRA_SUFFIX` alone is the correct invocation."""
    built = zs.build_construct(
        "ACGT", left_adapter=None, right_adapter=None, promoter="TAIL",
        barcode=None, template=zs.DEFAULT_CONSTRUCT_TEMPLATE)
    assert built == "ACGTTAIL"


def test_documented_lentimpra_invocation_reproduces_the_data_module_construct():
    from alphagenome_ft_mpra.data import LENTIMPRA_SUFFIX

    insert = "AC" * 115  # the 230 bp assayed element, as in the `seq` column
    built = zs.build_construct(
        insert, left_adapter=None, right_adapter=None,
        promoter=LENTIMPRA_SUFFIX, barcode=None,
        template=zs.DEFAULT_CONSTRUCT_TEMPLATE)
    # LentiMPRADataset appends `promoter_seq` + `rand_barcode` == suffix + "".
    assert built == insert + LENTIMPRA_SUFFIX
    assert len(built) == 281  # 230 + 51, the model input the dataset builds


def test_built_construct_is_not_the_legacy_tail():
    from alphagenome_ft_mpra.data import LENTIMPRA_SUFFIX, LENTIMPRA_SUFFIX_LEGACY

    assert LENTIMPRA_SUFFIX != LENTIMPRA_SUFFIX_LEGACY  # guard: not vacuous
    built = zs.build_construct(
        "ACGT", left_adapter=None, right_adapter=None,
        promoter=LENTIMPRA_SUFFIX, barcode=None,
        template=zs.DEFAULT_CONSTRUCT_TEMPLATE)
    assert not built.endswith(LENTIMPRA_SUFFIX_LEGACY)


def test_usage_examples_never_hand_out_the_legacy_construct():
    """The actual regression: the docstring used to paste the legacy tail as
    --promoter plus --barcode, which never appear concatenated, so check the
    two halves separately as well as the whole."""
    from alphagenome_ft_mpra.data import LENTIMPRA_SUFFIX_LEGACY

    source = SCRIPT.read_text()
    promoter_half, barcode_half = LENTIMPRA_SUFFIX_LEGACY[:36], LENTIMPRA_SUFFIX_LEGACY[36:]
    assert LENTIMPRA_SUFFIX_LEGACY not in source
    assert promoter_half not in source
    assert barcode_half not in source
    # Referenced by name instead, so it tracks the constant.
    assert "LENTIMPRA_SUFFIX" in source


# ---- run_tag must not build filenames the filesystem rejects ------------------


def _busy_args(**over):
    """Settings whose tag is long: many output types and many ontology terms."""
    base = dict(
        run_name=None,
        input="K562_lentiMPRA_test_set_designed_and_genomic.tsv",
        source="kaggle", model_version="all_folds_pretrained",
        organism="HOMO_SAPIENS",
        output_types=["CAGE", "RNA_SEQ", "DNASE", "ATAC", "PROCAP"],
        ontology_curie=["EFO:0002067", "EFO:0001187", "EFO:0002784",
                        "CL:0000057", "UBERON:0002107"],
        pooling="center_window", center_window_bp=501,
        standardize_length=16384,
        left_adapter=None, right_adapter=None, promoter=None, barcode=None,
        construct_template=zs.DEFAULT_CONSTRUCT_TEMPLATE,
        reverse_complement_avg=True, use_position_shift=True,
        max_shift=20, n_shift_samples=3, random_seed=42,
        log_transform=False, max_sequences=None,
    )
    base.update(over)
    return argparse.Namespace(**base)


def test_run_tag_stays_within_the_filename_limit():
    tag = zs.run_tag(_busy_args(promoter="GGGG", max_sequences=5000))
    assert len(tag) <= zs.MAX_TAG_LENGTH
    # The longest name the script builds around a tag.
    longest = f"best_RNA_SEQ_scatter_{tag}.png"
    assert len(longest.encode()) <= 255


def test_truncated_tags_stay_unique():
    a = zs.run_tag(_busy_args(promoter="GGGG"))
    b = zs.run_tag(_busy_args(promoter="CCCC"))
    assert len(a) == len(b) == zs.MAX_TAG_LENGTH  # both were truncated
    assert a != b  # the hash covers the part that was cut off


def test_short_tags_are_left_unchanged():
    assert zs.run_tag(_busy_args(run_name="small")) == "small"


def test_long_run_name_still_writes_readable_files(monkeypatch, tmp_path):
    preds, _ = _run_main(monkeypatch, tmp_path, _DummyModel(),
                         ["--output_types", "DNASE", "--run_name", "x" * 400])
    out = tmp_path / "out"
    for pattern in ("predictions_*.csv", "metrics_summary_*.csv", "run_config_*.json"):
        (written,) = out.glob(pattern)
        assert len(written.name.encode()) <= 255
    assert len(preds) == 2
