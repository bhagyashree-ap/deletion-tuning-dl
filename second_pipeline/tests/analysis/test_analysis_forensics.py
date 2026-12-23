"""Tests for analysis.forensics: decoding, counts, k-histogram, overlaps, noise table, transitions, released masks;
the shared-start null, the mask-part dispersion, run names with GPU suffixes, partial runs, the init-variant table and
our masks against the released ones, on train-like runs (``forensics_synthetic``)."""

import json
import math
import os
import re

import analysis_synthetic as syn
import apply_mask
import forensics_synthetic as fsyn
import numpy as np
import pandas as pd
import pytest
import torch

from analysis import forensics
from dmask import init, paths
from dmask import masks as dmasks

SHAPES = {"model.layers.0.mlp.gate_proj.weight": (32, 64), "model.layers.1.mlp.gate_proj.weight": (5, 13),
          "model.layers.10.mlp.gate_proj.weight": (8, 24)}  # 5 x 13: rows not byte-aligned; layers.10 sorts last


def random_keep(seed: int, p: float) -> dict[str, torch.Tensor]:
    """A KEEP mask over SHAPES deleting each weight with probability ``p`` (layer-specific rates)."""
    g = torch.Generator().manual_seed(seed)
    return {name: torch.rand(shape, generator=g) >= p * (1 + i) for i, (name, shape) in enumerate(SHAPES.items())}


def saved(tmp_path, name: str, keep: dict[str, torch.Tensor]) -> forensics.MaskFile:
    """Save a KEEP mask in the authors' format and open it."""
    dmasks.save(keep, str(tmp_path / name))
    return forensics.MaskFile(tmp_path / name)


def test_decoding_equals_the_authors_loader(tmp_path):
    mask = saved(tmp_path, "m", random_keep(0, 0.1))
    assert mask.layers == sorted(SHAPES, key=forensics.layer_key)
    assert mask.layers[-1].startswith("model.layers.10.")
    theirs = apply_mask.load_mask(str(tmp_path / "m"))
    for layer in mask.layers:
        assert np.array_equal(mask.deleted(layer), np.packbits(~theirs[layer].numpy(), axis=1))
    summary = forensics.mask_summary(mask)
    assert summary["deleted"] == dmasks.count_deleted(theirs)
    assert summary["fraction"] == pytest.approx(dmasks.deleted_fraction(theirs))


def test_k_histogram_and_overlaps_equal_dmask(tmp_path):
    keeps = [random_keep(seed, 0.05 * (1 + seed % 3)) for seed in range(5)]
    files = [saved(tmp_path, f"m{i}", keep) for i, keep in enumerate(keeps)]
    ours = forensics.k_histogram(files)
    theirs = dmasks.k_histogram(keeps)
    assert ours["observed"] == theirs["observed"]
    assert np.allclose(ours["expected"], theirs["expected"])
    assert ours["core"] == ours["observed"][-1]
    assert ours["union"] == ours["total"] - ours["observed"][0]
    pairs = forensics.pairwise(files)
    assert len(pairs) == 10
    for row in pairs.itertuples():
        reference = dmasks.overlap(keeps[int(row.a[1:])], keeps[int(row.b[1:])])
        assert row.intersection == reference["intersection"] and row.union == reference["union"]
        assert row.jaccard == pytest.approx(reference["jaccard"])
        assert row.vs_chance == pytest.approx(reference["vs_chance"])


def test_core_and_exclusion(tmp_path):
    keeps = [random_keep(seed, 0.3) for seed in range(3)]
    files = [saved(tmp_path, f"m{i}", keep) for i, keep in enumerate(keeps)]
    core = forensics.core(files)
    expected_core = dmasks.core_deletions(keeps)
    for layer in core.layers:
        assert np.array_equal(core.deleted(layer), np.packbits(expected_core[layer].numpy(), axis=1))
    out = forensics.overlaps(files, [(0, 1)], exclude=[core, core, core]).iloc[0]
    d0 = {k: ~v.numpy() & ~expected_core[k].numpy() for k, v in keeps[0].items()}
    d1 = {k: ~v.numpy() & ~expected_core[k].numpy() for k, v in keeps[1].items()}
    assert out["intersection"] == sum(int((d0[k] & d1[k]).sum()) for k in d0)
    assert out["size_a"] == sum(int(v.sum()) for v in d0.values())
    # chance outside the core: uniform among the positions the core leaves (n_l - |core_l|), not all n_l
    sizes = {k: (int(d0[k].sum()), int(d1[k].sum()), d0[k].size, int(expected_core[k].sum())) for k in d0}
    assert out["chance"] == pytest.approx(sum(a * b / (n - c) for a, b, n, c in sizes.values()))


def test_chance_outside_excluded_sets():
    def packed(positions, n=16):
        """One layer of ``n`` weights deleting ``positions``."""
        keep = np.ones((1, n), dtype=bool)
        keep[0, list(positions)] = False
        return forensics.PackedSet.from_keep({"x": keep})

    a, b = packed([0, 4, 5]), packed([1, 6, 7, 8])
    e_a, e_b = packed([0, 1]), packed([1, 2, 3])
    out = forensics.overlaps([a, b], [(0, 1)], exclude=[e_a, e_b]).iloc[0]
    assert (out["size_a"], out["size_b"]) == (2, 3)  # {4, 5} and {6, 7, 8}
    # each of the 16 - |{0, 1, 2, 3}| = 12 positions open to both: in A w.p. 2 / 14, in B w.p. 3 / 13
    assert out["chance"] == pytest.approx(12 * (2 / 14) * (3 / 13))
    assert forensics.chance_intersection(2, 3, 16) == pytest.approx(2 * 3 / 16)  # no exclusion: |A| |B| / n
    assert forensics.chance_intersection(2, 3, 16, 4, 4, 4) == pytest.approx(2 * 3 / 12)  # the same excluded set
    assert forensics.chance_intersection(0, 3, 16, 16, 0, 16) == 0.0  # a layer excluded whole
    only_b = forensics.overlaps([a, b], [(0, 1)], exclude=[None, e_b]).iloc[0]
    assert only_b["chance"] == pytest.approx(3 * 3 / 16)  # (16 - 3) * (3 / 16) * (3 / 13)


def test_binomial_and_neuron_stats(tmp_path):
    pmf = forensics.binomial_pmf(10, 0.3)
    assert pmf.sum() == pytest.approx(1.0)
    assert pmf[3] == pytest.approx(math.comb(10, 3) * 0.3 ** 3 * 0.7 ** 7)
    rng = np.random.default_rng(0)
    uniform = forensics.PackedSet.from_keep({"model.layers.0.mlp.gate_proj.weight": rng.random((512, 512)) >= 0.02})
    stats = forensics.neuron_stats(uniform)["per_layer"][0]
    assert 0.8 < stats["row_dispersion"] < 1.2 and 0.8 < stats["col_dispersion"] < 1.2
    rows = np.ones((512, 512), dtype=bool)
    rows[:10] = False  # whole rows deleted: maximal row dispersion, uniform columns
    stats = forensics.neuron_stats(forensics.PackedSet.from_keep({"x": rows}))
    assert stats["per_layer"][0]["row_dispersion"] > 100 and stats["per_layer"][0]["col_dispersion"] == 0
    hist = stats["row_histogram"]
    assert hist["observed"][0] == 502 and hist["observed"][512] == 10
    assert sum(hist["expected"]) == pytest.approx(512)


def test_transitions_counts():
    def packed(positions):
        """One layer of 16 weights, deleting ``positions``."""
        keep = np.ones((1, 16), dtype=bool)
        keep[0, list(positions)] = False
        return forensics.PackedSet.from_keep({"x": keep})

    final, initial, wanda = packed([0, 1, 2, 5, 6]), packed([0, 1, 3, 4]), packed([0, 3])
    out = forensics.transitions(final, initial, wanda)
    assert out == {"final": 5, "initial": 4, "wanda": 2, "kept": 2, "newly_deleted": 3, "restored": 2,
                   "wanda_kept": 1, "wanda_restored": 1, "outside_wanda": 4, "init_noise": 2, "init_noise_kept": 1,
                   "wanda_not_initial": 0, "prior": 2, "prior_kept": 1, "prior_restored": 1, "init_outside_prior": 2,
                   "init_outside_prior_kept": 1, "prior_not_initial": 0, "total": 16}
    # random_pos: the prior is the initial mask itself; keep_all: no prior at all
    random_pos = forensics.transitions(final, initial, wanda, forensics.prior_set("random_pos", initial, wanda))
    assert (random_pos["prior"], random_pos["prior_kept"], random_pos["prior_restored"]) == (4, 2, 2)
    assert random_pos["init_outside_prior"] == 0 and random_pos["wanda"] == 2
    keep_all = forensics.transitions(final, packed([]), wanda, forensics.prior_set("keep_all", packed([]), wanda))
    assert keep_all["prior"] == keep_all["initial"] == 0 and keep_all["newly_deleted"] == 5


def build_noise_runs(root, tasks):
    """Runs whose final masks are W_t | N_s | S_t (| Q_dt for dt-n0d1); the repeat run equals dt-n0d0."""
    for run, (s, d) in {"dt-n0d0": (0, 0), "dt-n0d0-rep": (0, 0), "dt-n1d0": (1, 0), "dt-n0d1": (0, 1)}.items():
        for t in tasks:
            final = syn.union(syn.wanda(t), syn.noise(s), syn.signal(t), syn.data_order(d, t) if d else syn.empty())
            syn.save_mask(root / run / "masks" / paths.task_folder(paths.TASKS[t]), final)
            syn.save_mask(root / run / "masks_wanda" / paths.task_folder(paths.TASKS[t]), syn.wanda(t))


def jaccard(a, b) -> float:
    """Jaccard index of two deletion sets."""
    inter = sum(int((a[k] & b[k]).sum()) for k in a)
    return inter / sum(int((a[k] | b[k]).sum()) for k in a)


def test_noise_table_known_overlaps(tmp_path):
    tasks = [0, 1, 2]
    build_noise_runs(tmp_path, tasks)
    out = forensics.noise_table(tmp_path)["cells"]

    def tail(s, t, d=0):
        """Final deletions outside the task's Wanda set."""
        full = syn.union(syn.noise(s), syn.signal(t), syn.data_order(d, t) if d else syn.empty())
        return {k: v & ~syn.wanda(t)[k] for k, v in full.items()}

    assert out["same_task_same_noise"]["mean_jaccard"] == 1.0
    assert out["same_task_same_noise"]["n_pairs"] == 3
    assert out["same_task_diff_noise"]["mean_jaccard"] == pytest.approx(np.mean([jaccard(tail(0, t), tail(1, t))
                                                                                 for t in tasks]))
    assert out["diff_task_same_noise"]["n_pairs"] == 3
    assert out["diff_task_same_noise"]["mean_jaccard"] == pytest.approx(
        np.mean([jaccard(tail(0, t), tail(0, u)) for t, u in ((0, 1), (0, 2), (1, 2))]))
    assert out["diff_task_diff_noise"]["n_pairs"] == 6
    assert out["diff_task_diff_noise"]["mean_jaccard"] == pytest.approx(
        np.mean([jaccard(tail(0, t), tail(1, u)) for t in tasks for u in tasks if t != u]))
    assert out["same_task_same_noise_diff_data"]["mean_jaccard"] == pytest.approx(
        np.mean([jaccard(tail(0, t), tail(0, t, 1)) for t in tasks]))
    assert out["same_task_same_noise"]["masks_without_wanda"] == 0
    # with these components the noise dominates: shared noise >> shared task
    assert out["diff_task_same_noise"]["mean_jaccard"] > out["same_task_diff_noise"]["mean_jaccard"]
    whole = forensics.noise_table(tmp_path, outside_wanda=False)
    assert whole["cells"]["same_task_same_noise"]["masks_without_wanda"] is None


def test_noise_table_with_missing_runs(tmp_path):
    build_noise_runs(tmp_path, [0, 1])
    for run in ("dt-n1d0", "dt-n0d1"):
        for path in sorted((tmp_path / run).rglob("*"), reverse=True):
            path.unlink() if path.is_file() else path.rmdir()
        (tmp_path / run).rmdir()
    cells = forensics.noise_table(tmp_path)["cells"]
    assert cells["same_task_diff_noise"] is None and cells["diff_task_diff_noise"] is None
    assert cells["same_task_same_noise"]["mean_jaccard"] == 1.0


def test_run_forensics_on_the_synthetic_tree(synthetic_tree):
    trans = forensics.run_transitions("dt-n0d0", synthetic_tree)
    assert list(trans["task"]) == list(paths.TASKS)
    first = trans.iloc[0]
    final, _initial = (f(0) for f in syn.dt_masks("dt-n0d0"))
    assert first["final"] == sum(int(v.sum()) for v in final.values())
    assert first["restored"] == 0  # the synthetic final mask contains the initial one
    steps = forensics.step_sparsity("dt-n0d0", synthetic_tree)
    assert sorted(steps["step"].unique()) == [0, 100, 200, 300, 400]
    end = steps[steps["step"] == 400]
    assert (end["share_of_final"] == 1.0).all()
    assert end.iloc[0]["fraction"] == pytest.approx(syn.fraction(final))


@pytest.mark.slow
def test_released_masks_reproduce_the_known_numbers(authors_masks_root):
    masks = forensics.mask_set(authors_masks_root)
    assert [m.label for m in masks] == list(paths.TASKS)
    hist = forensics.k_histogram(masks)
    assert hist["total"] == 16 * 8192 * 2048
    assert min(hist["fractions"]) >= 0.0075 and max(hist["fractions"]) <= 0.0099
    observed = hist["observed"]
    assert observed[14] == 127_669 and observed[13] == 24_120
    assert (observed[1], observed[2], observed[3], observed[4]) == (8_451_581, 2_705_267, 1_294_430, 733_979)
    assert hist["union"] == 14_687_521 and round(100 * hist["union_fraction"], 2) == 5.47
    assert round(hist["expected"][1] / 1e6, 1) == 28.6 and round(hist["expected"][2] / 1e6, 2) == 1.59
    # the mean pairwise intersection is fixed by the k-histogram: sum_k C(k, 2) n_k / C(14, 2)
    mean_shared = sum(math.comb(k, 2) * n for k, n in enumerate(observed)) / math.comb(14, 2)
    assert round(mean_shared) == 587_130


# ------------------------------------------------------------------------------------- train-like runs (P5, the nulls)

@pytest.fixture(scope="module")
def dt_tree(tmp_path_factory):
    """``(runs root, released masks root)``: A100 and -t4 DT runs as dmask.train writes them, partial runs included,
    and 14 'released' masks from another noise draw (forensics_synthetic.build_tree)."""
    return fsyn.build_tree(tmp_path_factory.mktemp("dt_tree"))


def test_run_names_gpu_and_init(dt_tree, tmp_path):
    runs, _ = dt_tree
    assert forensics.split_run("dt-n0d0-rep-t4") == ("dt-n0d0-rep", "-t4")
    assert forensics.split_run("dt-n0d0") == ("dt-n0d0", "")
    assert forensics.dt_runs(runs) == sorted(["dt-n0d0", "dt-nonoise", "dt-n0d0-t4", "dt-n0d0-rep-t4",
                                              "dt-sigma0.005-t4", "dt-randpos-t4", "dt-keepall-t4", "dt-math-t4"])
    assert forensics.run_suffixes(runs) == ["", "-t4"]
    assert forensics.run_gpu("dt-n0d0", runs) == "A100" and forensics.run_gpu("dt-math-t4", runs) == "T4"
    assert forensics.gpu_label("-t4", runs) == "T4" and forensics.gpu_label("", runs) == "A100"
    assert forensics.init_variant("dt-keepall-t4", runs) == "keep_all"
    # without run.json the init follows the run name; an unfinished attempt is not a run
    (tmp_path / "dt-randpos").mkdir()
    (tmp_path / "dt-randpos" / "masks").symlink_to(runs / "dt-randpos-t4" / "masks", target_is_directory=True)
    (tmp_path / "dt-n0d0.partial-1").mkdir()
    (tmp_path / "dt-n0d0.partial-1" / "masks").symlink_to(runs / "dt-n0d0" / "masks", target_is_directory=True)
    assert forensics.dt_runs(tmp_path) == ["dt-randpos"]
    assert forensics.init_variant("dt-randpos", tmp_path) == "random_pos"
    assert forensics.run_gpu("dt-randpos", tmp_path) is None
    assert forensics.dt_runs(tmp_path / "missing") == []


def test_initial_noise_is_draw_noise_in_layer_order():
    model = fsyn.sparse_model([(4, 8)] * 11)  # layers 0-10: "layers.10" comes last only in natural order
    init.draw_noise(model, noise_seed=3, noise_std=0.02)
    gates = {f"{name}.weight": layer.diff_mask.gate.detach() for name, layer in dmasks.sparse_layers(model)}
    shapes = dict.fromkeys(gates, (4, 8))
    layers = sorted(shapes, key=forensics.layer_key)
    assert layers == list(gates)
    regenerated = list(forensics.initial_noise(shapes, layers, noise_seed=3, noise_std=0.02))
    assert [layer for layer, _ in regenerated] == layers
    assert all(torch.equal(noise, gates[layer]) for layer, noise in regenerated)


def test_shared_start_null_regenerates_the_start_and_fits_its_own_rule(dt_tree):
    runs, _ = dt_tree
    null = forensics.shared_start_null("dt-n0d0", runs, min_bin=200)
    assert null["init_reproduced"] and set(null["init_mismatches"].values()) == {0}
    assert null["per_task_rates"] and null["gpu"] == "A100" and len(null["expected"]) == 15
    assert sum(null["expected"]) == pytest.approx(null["total"])
    masks = forensics.mask_set(runs / "dt-n0d0" / "masks")
    hist = forensics.k_histogram(masks)
    # the synthetic masks delete independently given the start: the null matches k = 1..4 within noise
    for k in range(1, 5):
        assert abs(hist["observed"][k] - null["expected"][k]) < 4 * math.sqrt(null["expected"][k]) + 0.05 * hist[
            "observed"][k], k
    # independence at per-layer rates (the pre-registered null) cannot produce the shared start's high-k weights
    assert hist["expected"][8] < 1 and hist["observed"][8] > 20
    summary = forensics.set_summary(masks)
    assert null["pairwise"]["all"]["mean_intersection"] == pytest.approx(summary["pairwise"]["mean_intersection"],
                                                                         rel=0.05)
    # P(final deleted | z) outside the Wanda set follows fsyn.p_out (plus the 0.004 task signal)
    p_by_z = {row["z_low"]: row for row in null["p_by_z"]["outside_wanda"]}
    assert 0.45 < p_by_z[-2.25]["p_final_deleted"] < 0.7
    assert p_by_z[0]["p_final_deleted"] < 0.01
    assert null["p_by_z"]["inside_wanda_below_prior"] == pytest.approx(0.95, abs=0.02)
    # the logit-distance prediction for the run's own sigma reproduces its sparsity (a check)
    assert forensics.logit_distance_predictions(null)["dt-n0d0"] == pytest.approx(
        null["observed_final_percent_mean"], rel=0.05)


def test_shared_start_null_shows_what_it_does_not_model(tmp_path):
    shared = fsyn.shared_set(0.02)  # deleted by every task, whatever its start
    fsyn.build_dt_run(tmp_path, "dt-n0d0", final_seed=10, shared=shared)
    null = forensics.shared_start_null("dt-n0d0", tmp_path, min_bin=200)
    observed = forensics.k_histogram(forensics.mask_set(tmp_path / "dt-n0d0" / "masks"))["observed"]
    assert observed[14] - null["expected"][14] > 0.5 * sum(int(s.sum()) for s in shared)


def test_shared_start_null_partial_runs_and_refusals(dt_tree, tmp_path, capsys):
    runs, _ = dt_tree
    math_only = forensics.shared_start_null("dt-math-t4", runs, min_bin=200)
    assert math_only["tasks"] == ["math"] and not math_only["per_task_rates"] and len(math_only["expected"]) == 15
    assert math_only["init_reproduced"] and math_only["gpu"] == "T4"
    with pytest.raises(ValueError, match="paper init"):
        forensics.shared_start_null("dt-keepall-t4", runs)
    # a run.json that does not describe the masks: the null is not used
    (tmp_path / "runs").mkdir()
    for kind in ("masks", "masks_init", "masks_wanda"):
        (tmp_path / "runs" / "dt-n0d0" / kind).parent.mkdir(exist_ok=True)
        (tmp_path / "runs" / "dt-n0d0" / kind).symlink_to(runs / "dt-n0d0" / kind, target_is_directory=True)
    run_json = json.loads((runs / "dt-n0d0" / "run.json").read_text())
    run_json["args"]["noise_seed"] = 1
    (tmp_path / "runs" / "dt-n0d0" / "run.json").write_text(json.dumps(run_json))
    assert forensics.usable_null(tmp_path / "runs", tmp_path / "out") is None
    assert "not used" in capsys.readouterr().out
    assert forensics.usable_null(tmp_path / "no_runs", tmp_path / "out2") is None
    assert not (tmp_path / "out2").exists()


def test_the_null_is_cached_until_its_masks_change(dt_tree, tmp_path, monkeypatch):
    runs, _ = dt_tree
    first = forensics.cached_shared_start_null("dt-math-t4", runs, tmp_path, min_bin=200)
    assert (tmp_path / "shared_start_null_dt-math-t4.json").is_file()
    assert set(first["logit_distance_predictions"]) == {"dt-n0d0", "dt-sigma0.005", "dt-sigma0.02", "dt-nonoise"}

    def fail(*args, **kwargs):
        raise AssertionError("recomputed")

    monkeypatch.setattr(forensics, "shared_start_null", fail)
    assert forensics.cached_shared_start_null("dt-math-t4", runs, tmp_path, min_bin=200)["expected"] == first[
        "expected"]
    final = runs / "dt-math-t4" / "masks" / "math" / "model.safetensors"
    stat = final.stat()
    os.utime(final, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    with pytest.raises(AssertionError, match="recomputed"):
        forensics.cached_shared_start_null("dt-math-t4", runs, tmp_path, min_bin=200)
    os.utime(final, ns=(stat.st_atime_ns, stat.st_mtime_ns))


def test_scale_to_count_clips_at_one():
    counts, probs = np.array([10.0, 10.0, 5.0]), np.array([0.5, 0.1, 0.0])
    assert forensics.scale_to_count(counts, probs, 6)[0] == pytest.approx(1.0)  # 10 * 0.5 + 10 * 0.1 = 6
    factor, unreachable = forensics.scale_to_count(counts, probs, 15)
    assert factor == pytest.approx(5.0) and not unreachable  # the first bin clipped at 1: 10 + 10 * 0.5 = 15
    assert forensics.scale_to_count(counts, probs, 20) == (pytest.approx(10.0), False)  # every positive bin at 1
    assert forensics.scale_to_count(counts, probs, 25) == (pytest.approx(10.0), True)  # out of reach
    assert forensics.scale_to_count(counts, probs, 0) == (0.0, False)


def test_scaled_null_matches_each_released_mask_outside_its_wanda_set(dt_tree):
    runs, released = dt_tree
    null = forensics.shared_start_null("dt-n0d0", runs, min_bin=200, check_initial=False, released=released)
    scaled = null["scaled"]
    assert null["scaled_missing"] is None and scaled["unreachable"] == []
    for t, task in enumerate(null["tasks"]):
        r = fsyn.deleted_arrays(released / paths.task_folder(task))
        w = fsyn.deleted_arrays(runs / "dt-n0d0" / "masks_wanda" / paths.task_folder(task))
        assert scaled["released_outside_wanda"][task] == sum(int((a & ~b).sum()) for a, b in zip(r, w, strict=True))
        assert scaled["released_inside_wanda"][task] == sum(int((a & b).sum()) for a, b in zip(r, w, strict=True))
        # the expected count outside the task's Wanda set is the released mask's; the Wanda-set part as measured
        assert scaled["expected_outside_wanda"][t] == pytest.approx(scaled["released_outside_wanda"][task], rel=1e-9)
        assert scaled["expected_deleted"][t] - scaled["expected_outside_wanda"][t] == pytest.approx(
            null["expected_deleted"][t] - null["expected_outside_wanda"][t])
    assert sum(scaled["expected"]) == pytest.approx(null["total"])
    assert 0.8 < min(scaled["factors"].values()) < max(scaled["factors"].values()) < 1.25
    # scaled to the run's own masks, it is the unscaled null (every factor 1)
    own = forensics.shared_start_null("dt-n0d0", runs, min_bin=200, check_initial=False,
                                      released=runs / "dt-n0d0" / "masks")["scaled"]
    assert own["factors"] == pytest.approx(dict.fromkeys(null["tasks"], 1.0), abs=1e-9)
    assert own["expected"] == pytest.approx(null["expected"])
    for part in ("all", "outside_wanda"):
        assert own["pairwise"][part] == pytest.approx(null["pairwise"][part])
    # what it needs: released masks for every task of a run with M tasks
    assert forensics.shared_start_null("dt-n0d0", runs, min_bin=200, check_initial=False)["scaled_missing"] is None
    math_only = forensics.shared_start_null("dt-math-t4", runs, min_bin=200, check_initial=False, released=released)
    assert math_only["scaled"] is None and "(1 found)" in math_only["scaled_missing"]
    nowhere = forensics.shared_start_null("dt-math-t4", runs, min_bin=200, check_initial=False,
                                          released=runs / "no_masks")
    assert nowhere["scaled"] is None and "released masks" in nowhere["scaled_missing"]


def test_a_null_cached_with_the_released_masks_serves_every_caller(dt_tree, tmp_path, monkeypatch):
    runs, released = dt_tree
    plain = forensics.cached_shared_start_null("dt-n0d0", runs, tmp_path, min_bin=200)
    assert plain["scaled"] is None and plain["fingerprint"]["released"] is None
    scaled = forensics.cached_shared_start_null("dt-n0d0", runs, tmp_path, min_bin=200, released=released)
    assert scaled["scaled"] is not None and scaled["fingerprint"]["released"]["root"] == str(released.resolve())

    def fail(*args, **kwargs):
        raise AssertionError("recomputed")

    monkeypatch.setattr(forensics, "shared_start_null", fail)
    assert forensics.cached_shared_start_null("dt-n0d0", runs, tmp_path, min_bin=200)["scaled"] is not None
    again = forensics.cached_shared_start_null("dt-n0d0", runs, tmp_path, min_bin=200, released=released)
    assert again["scaled"]["expected"] == scaled["scaled"]["expected"]
    with pytest.raises(AssertionError, match="recomputed"):  # other released masks
        forensics.cached_shared_start_null("dt-n0d0", runs, tmp_path, min_bin=200, released=runs / "dt-n0d0-t4" /
                                           "masks")


def test_transitions_name_the_prior_set(dt_tree):
    runs, _ = dt_tree
    paper = forensics.run_transitions("dt-n0d0", runs).drop(columns="task").sum()
    for part in ("", "_kept", "_restored", "_not_initial"):
        assert paper[f"prior{part}"] == paper[f"wanda{part}"]
    assert paper["init_outside_prior"] == paper["init_noise"] > 0
    randpos = forensics.run_transitions("dt-randpos-t4", runs)
    assert len(randpos) == 14 and randpos.drop(columns="task").map(np.isreal).all().all()
    first = randpos.iloc[0]
    final, initial, wanda = (fsyn.deleted_arrays(runs / "dt-randpos-t4" / kind / "biology")
                             for kind in ("masks", "masks_init", "masks_wanda"))
    assert first["prior"] == first["initial"] == sum(int(a.sum()) for a in initial)
    assert first["wanda"] == sum(int(w.sum()) for w in wanda)  # the real Wanda set, saved for every init
    assert first["wanda_kept"] == sum(int((w & f).sum()) for w, f in zip(wanda, final, strict=True))
    assert first["prior_kept"] == first["kept"] and first["init_outside_prior"] == 0
    same_calibration = forensics.differing_bits(
        forensics.MaskFile(runs / "dt-randpos-t4" / "masks_wanda" / "biology"),
        forensics.MaskFile(runs / "dt-n0d0" / "masks_wanda" / "biology"))
    assert same_calibration == 0
    keepall = forensics.run_transitions("dt-keepall-t4", runs)
    assert list(keepall["task"]) == list(paths.TASKS[:3])
    assert (keepall["initial"] == 0).all() and (keepall["prior"] == 0).all() and (keepall["wanda"] > 0).all()
    assert (keepall["newly_deleted"] == keepall["final"]).all()


def test_dispersion_of_the_mask_parts(dt_tree):
    runs, released = dt_tree
    parts = forensics.run_dispersion("dt-n0d0", runs)
    assert parts["n_tasks"] == 14
    # the Wanda sets concentrate in low-norm input features; what the start adds outside them does not
    assert parts["wanda"]["col"] > 3 * parts["final_outside_wanda"]["col"]
    assert 0.6 < parts["final_outside_wanda"]["col"] < 1.6 and 0.6 < parts["final_outside_wanda"]["row"] < 1.6
    assert parts["final"]["deleted"] == forensics.run_transitions("dt-n0d0", runs)["final"].sum()
    summary = forensics.set_summary(forensics.mask_set(released))
    assert set(summary["dispersion"]) == {"whole", "core", "tail", "tail_per_mask"}
    assert summary["dispersion"]["core"]["deleted"] == summary["core"]
    assert summary["dispersion"]["tail"]["deleted"] == sum(summary["tail_per_mask"])
    assert len(summary["dispersion"]["tail_per_mask"]) == 14 and summary["dispersion"]["whole"]["n_sets"] == 14
    assert summary["pairwise"]["ratio_of_means"] > 1
    assert forensics.run_dispersion("dt-nonexistent", runs) is None


def test_released_vs_run(dt_tree):
    runs, released = dt_tree
    out = forensics.released_vs_run("dt-n0d0", runs, released)
    assert out["same_task"]["n_pairs"] == 14 and out["diff_task"]["n_pairs"] == 14 * 13
    assert set(out["wanda_from"].values()) == {"dt-n0d0"} and out["same_task"]["masks_without_wanda"] == 0
    ours, theirs, wanda = (fsyn.deleted_arrays(folder) for folder in (
        runs / "dt-n0d0" / "masks" / "biology", released / "biology", runs / "dt-n0d0" / "masks_wanda" / "biology"))
    a = np.concatenate([o & ~w for o, w in zip(ours, wanda, strict=True)])
    b = np.concatenate([t & ~w for t, w in zip(theirs, wanda, strict=True)])
    pair = out["same_task"]["pairs"][0]
    assert (pair["a"], pair["b"]) == ("biology", "dt-n0d0/biology")
    assert pair["intersection"] == int((a & b).sum())
    assert pair["jaccard"] == pytest.approx((a & b).sum() / (a | b).sum())
    # the task signal is shared across runs; the starts are not
    assert out["same_task"]["mean_jaccard"] > out["diff_task"]["mean_jaccard"]
    whole = forensics.released_vs_run("dt-n0d0", runs, released, outside_wanda=False)
    assert whole["same_task"]["mean_jaccard"] > out["same_task"]["mean_jaccard"]  # the Wanda sets are shared
    assert whole["same_task"]["masks_without_wanda"] is None
    math_only = forensics.released_vs_run("dt-math-t4", runs, released)
    assert math_only["same_task"]["n_pairs"] == 1 and math_only["diff_task"]["n_pairs"] == 13
    assert math_only["wanda_from"]["math"] == "dt-math-t4" and math_only["wanda_from"]["biology"] == "dt-n0d0-t4"
    assert forensics.released_vs_run("dt-n1d0", runs, released) is None


def test_noise_table_per_gpu_with_released_cells(dt_tree):
    runs, released = dt_tree
    t4 = forensics.noise_table(runs, suffix="-t4", masks_root=released)
    cells = t4["cells"]
    assert t4["suffix"] == "-t4"
    assert cells["same_task_same_noise"]["runs"] == ["dt-n0d0-t4", "dt-n0d0-rep-t4"]
    assert cells["same_task_same_noise"]["n_pairs"] == 14
    assert cells["same_task_diff_noise"] is None and cells["diff_task_diff_noise"] is None  # no T4 noise seed 1
    assert cells["same_task_released"]["runs"] == ["released masks", "dt-n0d0-t4"]
    assert cells["diff_task_released"]["n_pairs"] == 182
    assert cells["same_task_released"]["label"] == forensics.RELEASED_LABEL
    ratios = {(r["numerator"], r["denominator"]): r["ratio"] for r in t4["ratios"]}
    assert ratios[("same_task_released", "diff_task_released")] == pytest.approx(
        cells["same_task_released"]["mean_jaccard"] / cells["diff_task_released"]["mean_jaccard"])
    assert ("same_task_same_noise", "diff_task_same_noise") in ratios
    assert not any("noise seed 1" in r["comparison"] for r in t4["ratios"])  # no T4 run with noise seed 1
    a100 = forensics.noise_table(runs)["cells"]
    assert set(a100) == set(forensics.NOISE_CELLS)
    assert a100["same_task_same_noise"] is None and a100["diff_task_same_noise"]["n_pairs"] == 91
    for key in ("runs", "n_pairs", "mean_intersection", "mean_jaccard", "min_jaccard", "max_jaccard",
                "mean_vs_chance", "mean_size", "masks_without_wanda"):  # what report_numbers reads
        assert key in a100["diff_task_same_noise"]


def test_variant_table_reads_any_suffix(dt_tree):
    runs, _ = dt_tree
    table = forensics.variant_table(runs, "-t4")
    assert [row["base"] for row in table] == list(forensics.VARIANT_RUNS)
    rows = {row["base"]: row for row in table}
    assert not rows["dt-nonoise"]["present"] and not rows["dt-sharp1000"]["present"]
    sigma = rows["dt-sigma0.005"]
    assert sigma["run"] == "dt-sigma0.005-t4" and sigma["gpu"] == "T4" and sigma["n_tasks"] == 14
    assert sigma["initial_jaccard_vs_reference"] == 1.0  # same noise seed: the same initial hard mask
    assert sigma["repeat_floor"] == pytest.approx(rows["dt-n0d0-rep"]["jaccard_vs_reference"])
    assert sigma["p5"]["ranges"]["noise-driven"]["range"] == [2.0, None]
    assert sigma["final_in_prior_share"] == sigma["final_in_wanda_share"]
    # kept from the start: the initial deletions still deleted at the end, over all initial deletions
    kept = initial = 0
    for task in paths.TASKS:
        final, start = (fsyn.deleted_arrays(runs / "dt-sigma0.005-t4" / kind / paths.task_folder(task))
                        for kind in ("masks", "masks_init"))
        kept += sum(int((s & f).sum()) for s, f in zip(start, final, strict=True))
        initial += sum(int(s.sum()) for s in start)
    assert sigma["initial_kept_share"] == pytest.approx(kept / initial)
    keepall = rows["dt-keepall"]
    assert keepall["partial"] and keepall["n_tasks"] == 3 and keepall["tasks_compared"] == 3
    assert keepall["init"] == "keep_all" and keepall["initial_mean"] == 0 and keepall["prior"] == "none"
    assert keepall["final_in_initial_share"] == 0 and keepall["p5"]["reading"] == "no pre-registered sparsity range"
    assert set(rows["dt-n0d0"]["p5"]["ranges"]) == {"released masks' range"}
    a100 = {row["base"]: row for row in forensics.variant_table(runs, "", predictions={"dt-nonoise": 0.05})}
    assert a100["dt-nonoise"]["partial"] and a100["dt-nonoise"]["n_tasks"] == 2
    assert a100["dt-nonoise"]["repeat_floor"] is None and not a100["dt-n0d0-rep"]["present"]
    assert a100["dt-nonoise"]["predicted_logit_distance"] == 0.05
    reading = forensics.p5_reading("dt-sigma0.02", 0.35)
    assert reading["supports"] == ["noise-driven range"] and reading["reading"] == "within the noise-driven range"


def test_gpu_comparison(dt_tree):
    runs, _ = dt_tree
    out = forensics.gpu_comparison("dt-n0d0", "dt-n0d0-t4", runs)
    assert out["gpus"] == ["A100", "T4"] and len(out["tasks"]) == 14
    assert out["wanda_differing_bits"] == 0 and out["init_differing_bits"] == 0  # CPU noise, same calibration
    assert 0 < out["final_outside_wanda"]["mean_jaccard"] < 1
    assert out["per_task"][0]["jaccard_outside_wanda"] == pytest.approx(
        forensics.pair_cell("dt-n0d0", "dt-n0d0-t4", True, runs, tasks=["biology"])["mean_jaccard"])
    math_only = forensics.gpu_comparison("dt-n0d0-t4", "dt-math-t4", runs)
    assert math_only["tasks"] == ["math"] and math_only["per_task"][0]["masks_init_differing_bits"] == 0
    assert forensics.gpu_comparison("dt-n0d0", "dt-n1d0", runs) is None


def test_report_runs_and_authors_on_a_mixed_tree(dt_tree, tmp_path, capsys):
    runs, released = dt_tree
    report = forensics.report_runs(runs, tmp_path, released)
    printed = capsys.readouterr().out
    assert set(report["by_gpu"]) == {"A100", "T4"}
    assert report["noise_table"] == report["by_gpu"]["A100"]["noise_table"]
    assert "dt-keepall-t4 (T4, init keep_all, 3 of 14 tasks, partial)" in printed
    assert "prior = none" in printed and "prior = random positions" in printed
    # Cells and variants whose runs have no final masks are printed as not run, naming the runs.
    assert re.search(r"same_task_diff_noise +not run \(dt-n1d0\)", printed)
    assert re.search(r"same_task_same_noise +not run \(dt-n0d0-rep\)", printed)
    assert re.search(r"dt-sigma0\.02-t4 +not run \(no final masks pulled\)", printed)
    assert report["shared_start_null"]["run"] == "dt-n0d0"
    assert set(report["released_vs_runs"]) == {"dt-n0d0", "dt-n0d0-t4", "dt-math-t4"}
    assert [c["runs"] for c in report["gpu_comparisons"]] == [["dt-n0d0", "dt-n0d0-t4"], ["dt-n0d0", "dt-math-t4"],
                                                               ["dt-n0d0-t4", "dt-math-t4"]]
    assert report["runs"]["dt-keepall-t4"]["partial"] and "set" not in report["runs"]["dt-math-t4"]
    assert json.loads((tmp_path / "forensics_runs.json").read_text())["by_gpu"]["T4"]["gpu"] == "T4"
    variants = pd.read_csv(tmp_path / "variants_T4.csv")
    assert variants.loc[variants["run"] == "dt-keepall-t4", "n_tasks"].item() == 3
    assert (tmp_path / "shared_start_null_dt-n0d0.json").is_file()
    summary = forensics.report_authors(released, tmp_path, runs)
    table = pd.read_csv(tmp_path / "k_histogram_authors.csv")
    assert list(table.columns) == ["k", "observed", "expected_independent", "expected_shared_start",
                                   "expected_shared_start_scaled"]
    assert summary["shared_start_null"]["run"] == "dt-n0d0" and summary["pairwise"]["wanda_sets_from"] == "dt-n0d0"
    assert table["expected_shared_start_scaled"].tolist() == pytest.approx(summary["shared_start_null"]["scaled"][
        "expected"])
    printed = capsys.readouterr().out
    assert "shared start (exploratory)" in printed and "each mask minus the core" in printed
    assert "scaled to the released masks" in printed and "observed / scaled" in printed
    alone = forensics.report_authors(released, tmp_path / "alone", tmp_path / "no_runs")
    assert "shared_start_null" not in alone
    assert list(pd.read_csv(tmp_path / "alone" / "k_histogram_authors.csv").columns) == [
        "k", "observed", "expected_independent"]
    assert forensics.report_authors(tmp_path / "no_masks", tmp_path / "none", runs) is None
    empty = forensics.report_runs(tmp_path / "no_runs", tmp_path / "empty", released)
    assert empty["runs"] == {} and empty["by_gpu"] == {}


def test_helpers_for_the_null():
    groups = forensics.merge_bins(np.array([5, 0, 3, 10, 1, 1]), 6)
    assert groups.tolist() == [0, 0, 0, 1, 1, 1]  # the short remainder (2) joins the last full bin
    assert forensics.merge_bins(np.array([1, 1]), 6).tolist() == [0, 0]
    probs = np.array([[0.1, 0.5, 0.9], [0.0, 1.0, 0.3]])
    rows = forensics.poisson_binomial_rows(probs)
    assert np.allclose(rows, [forensics.poisson_binomial(list(p)) for p in probs])
    z = np.array([-7.0, -6.0, -5.9999, 0.0, 5.99, 6.0, 9.0])
    bins = forensics.z_bin(z)
    assert bins[0] == 0 and bins[1] == 1 and bins[-1] == bins[-2] == forensics.Z_BINS - 1
    centres = forensics.fine_bin_centres()
    assert centres[bins[3]] == pytest.approx(0.0125)
