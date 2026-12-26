"""SBND deployed-model parity and staged retraining contracts."""

import copy
import json
from pathlib import Path

import pytest

from src.config import ConfigManager
from src.pipeline import PipelineDefinition
from tests.config_migration import fingerprint

spine_config = pytest.importorskip("spine.config")
ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config"
BASELINE = json.loads(
    (ROOT / "tests/fixtures/sbnd_inference_baseline.json").read_text()
)
MODEL_REVISIONS = (
    "240720",
    "240814",
    "250328",
    "250901",
    "260304",
    "260316",
    "260501",
    "260521",
)
MODEL_CHAINS = [name for name in BASELINE if name.split("_")[-1] in MODEL_REVISIONS]
COMPONENTS = (
    "uresnet_deghost",
    "uresnet_ppn",
    "graph_spice",
    "grappa_shower",
    "grappa_track",
    "grappa_inter",
)


@pytest.fixture(autouse=True)
def environment(monkeypatch):
    monkeypatch.setenv("SPINE_CONFIG_PATH", str(CONFIG))
    monkeypatch.setenv("SPINE_PROD_BASEDIR", str(ROOT))
    monkeypatch.setenv("SBND_DATA_DIR", "/test/sbnd-data")


def load(path):
    return spine_config.load_config_file(str(CONFIG / path), download=False)


@pytest.mark.parametrize("chain", BASELINE)
def test_deployed_inference_is_unchanged(chain):
    assert fingerprint(load(f"infer/sbnd/{chain}.yaml"), CONFIG) == BASELINE[chain]


def test_latest_still_selects_october_deployment(tmp_path):
    path = ConfigManager(ROOT).create_latest_config("sbnd", tmp_path)
    assert fingerprint(spine_config.load_config_file(path, download=False), CONFIG) == (
        BASELINE["full_chain_co_261019"]
    )


@pytest.mark.parametrize("chain", MODEL_CHAINS)
def test_pipeline_model_cache_and_evaluation_contracts(chain):
    revision = chain.split("_")[-1]
    pipeline = PipelineDefinition.load(
        ROOT / f"pipelines/sbnd/full_chain_{revision}.yaml",
        workspace_override=f"/tmp/sbnd-{revision}",
    )
    stages = {s["name"]: s for s in pipeline.stages}
    assert len(stages) == 21
    configs = {name: load(stage["config"]) for name, stage in stages.items()}
    released = load(f"infer/sbnd/{chain}.yaml")
    modules = released["model"]["modules"]
    exported = configs["export_full_chain_weights"]
    evaluation = configs["evaluate_full_chain"]
    assert exported["model"]["weight_path"] is None
    assert exported["model"]["modules"] == evaluation["model"]["modules"] == modules
    assert exported["geo"] == evaluation["geo"] == released["geo"]
    assert modules["grappa_inter"]["gnn_model"]["node_pred"]["type"] == 5
    for component in COMPONENTS:
        stage = stages[f"train_{component}"]
        cfg = configs[f"train_{component}"]
        assert cfg["model"].get("weight_path") is None
        assert set(stage["warm_start"]) <= set(cfg["model"]["modules"])
        assert stage["val_entry_fraction_range"] == [0.0, 0.5]
    assert stages["evaluate_full_chain"]["entry_fraction_range"] == [0.5, 1.0]
    checkpoint = stages["export_full_chain_weights"]["export_weights"]
    assert stages["evaluate_full_chain"]["weight_path"] == checkpoint
    assert stages["report_full_chain"]["checkpoint"] == checkpoint
    # Historical charge-only models get a cache-only identity calibration.
    deghost = configs["cache_train_deghosting"]
    deghost_stages = deghost["model"]["modules"]["chain"]["stages"]
    assert deghost["geo"] == released["geo"]
    assert deghost_stages[0]["config"] == modules["chain"]["stages"][0]["config"]
    assert deghost_stages[1]["config"]["calibration"] == modules.get(
        "calibration", {"stages": []}
    )
    for stage_name, names in {
        "cache_train_deghosting": ["uresnet_deghost"],
        "cache_train_segmentation": ["uresnet_ppn"],
        "cache_train_fragment_graphs": [
            "graph_spice",
            "grappa_shower",
            "grappa_shower_loss",
            "grappa_track",
            "grappa_track_loss",
        ],
        "cache_train_particle_graphs": [
            "grappa_shower",
            "grappa_track",
            "grappa_inter",
            "grappa_inter_loss",
        ],
    }.items():
        for name in names:
            actual = dict(configs[stage_name]["model"]["modules"][name])
            actual.pop("model_name", None)
            actual.pop("weight_path", None)
            assert actual == modules[name]
    producer = configs["cache_train_particle_graphs"]
    consumer = configs["train_grappa_inter"]
    assert set(producer["io"]["writer"]["keys"]) == set(
        consumer["io"]["loader"]["dataset"]["keys"]
    )
    assert consumer["model"]["modules"]["grappa_loss"] == modules["grappa_inter_loss"]
    assert set(modules["grappa_inter_loss"]["node_loss"]) == {
        "type",
        "primary",
        "orient",
    }
    for kind in ("target", "valid"):
        key = f"node_orient_{kind}"
        assert consumer["model"]["loss_input"][key] == f"particle_graph_{key}"
    # Keep reconstruction/calorimetry post-processing; optical matching belongs
    # to production inference and is deliberately absent from training metrics.
    expected = copy.deepcopy(released["post"]["stages"])
    expected = [s for s in expected if s["name"] not in {"flash_match", "crt_match"}]
    for post in expected:
        if post["name"] == "match":
            post.update(ghost=True, truth_point_mode="points_adapt", fragment=True)
    assert evaluation["post"]["stages"] == expected + [{"name": "ppn"}]
    assert evaluation["io"]["writer"] is None
    schema = evaluation["io"]["loader"]["dataset"]["schema"]
    assert not {"flashes", "flashes_xa", "crthits", "run_info"} & set(schema)
    for name in ["train_uresnet_ppn", "cache_train_segmentation"]:
        info = configs[name]["io"]["loader"]["dataset"]["primary"]["schema"][
            "clust_label"
        ]["particle_info"]
        # Preserve the deployed SBND parser defaults, including MPR labels.
        assert all(
            info[k]
            for k in (
                "type_include_secondary",
                "type_include_mpr",
                "primary_include_mpr",
            )
        )
    assert (
        configs["build_train_filter"]["filters"]["sparse3d_reco"]["max_count"] == 500000
    )
    if revision < "250000":
        train = "/sdf/data/neutrino/sbnd/simulation/mpvmpr_v01/train.list"
        test = "/sdf/data/neutrino/sbnd/simulation/mpvmpr_v01/test.list"
        profile = "s3df_ampere_full"
    elif revision < "260500":
        train = "/lus/eagle/projects/neutrinoGPU/bearc/simulation/mpvmpr_v02/train/files.txt"
        test = "/lus/eagle/projects/neutrinoGPU/bearc/simulation/mpvmpr_v02/test/larcv/files.txt"
        profile = "s3df_ampere_full"
    else:
        root = "/lus/eagle/projects/neutrinoGPU/jmueller/spine_train/datasets/v10_14_02/generic"
        train, test = f"{root}/train/files.txt", f"{root}/test/files.txt"
        profile = "s3df_ampere_full"
    assert stages["train_uresnet_deghost"]["source_list"] == train
    assert stages["train_uresnet_deghost"]["val_source_list"] == test
    assert stages["train_uresnet_deghost"]["profile"] == profile
    readme = (CONFIG / "infer/sbnd/README.md").read_text()
    assert train in readme and test in readme


def test_charge_only_cache_identity_executes_without_changing_values():
    import numpy as np
    from spine.calib import CalibrationManager
    from spine.geo import GeoManager

    cfg = load("cache/sbnd/uresnet_deghost/deghosting_240720.yaml")
    GeoManager.initialize_or_get(**cfg["geo"])
    options = cfg["model"]["modules"]["chain"]["stages"][1]["config"]["calibration"]
    manager = CalibrationManager(**options)
    points, charge = np.zeros((2, 3)), np.array([10.0, 25.0])
    actual_points, actual_charge = manager(
        points, charge, sources=np.array([[0, 0], [0, 1]])
    )
    np.testing.assert_array_equal(actual_points, points)
    np.testing.assert_array_equal(actual_charge, charge)


@pytest.mark.parametrize(
    "version",
    ["240720", "240814", "250328", "250901", "260304", "260316", "260501", "260521"],
)
def test_standalone_components_preserve_released_networks_and_losses(version):
    modules = load(f"model/sbnd/full_chain/model_{version}.yaml")["model"]["modules"]
    for component in COMPONENTS:
        standalone = load(f"model/sbnd/{component}/model_{version}.yaml")["model"][
            "modules"
        ]
        if component == "uresnet_ppn":
            for leaf in ("uresnet", "ppn"):
                assert standalone[leaf] == modules[component][leaf]
                assert (
                    standalone[leaf + "_loss"]
                    == modules[component + "_loss"][leaf + "_loss"]
                )
            continue
        key = (
            "uresnet"
            if component == "uresnet_deghost"
            else ("grappa" if component.startswith("grappa") else component)
        )
        expected = copy.deepcopy(modules[component])
        if component == "grappa_track":
            expected["nodes"]["make_groups"] = False
            expected["nodes"].pop("grouping_method")
        elif component == "grappa_inter":
            expected["nodes"].pop("grouping_through_track")
        assert standalone[key] == expected
        assert standalone[key + "_loss"] == modules[component + "_loss"]


def test_one_pipeline_per_model_including_candidate():
    # Component studies (e.g. grappa_inter_cnn_<rev>) are not full-chain models
    pipelines = {
        p.stem.removeprefix("full_chain_")
        for p in (ROOT / "pipelines/sbnd").glob("full_chain_*.yaml")
    }
    models = {
        p.stem.removeprefix("model_")
        for p in (CONFIG / "model/sbnd/full_chain").glob("model_*.yaml")
    }
    assert pipelines == models == set(MODEL_REVISIONS) | {"261029", "261120_exotic"}


@pytest.mark.parametrize("chain", BASELINE)
def test_each_inference_revision_keeps_its_evaluator(chain):
    revision = chain.split("_")[-1]
    released = load(f"infer/sbnd/{chain}.yaml")
    evaluation = load(f"test/sbnd/full_chain/evaluate_{revision}.yaml")
    assert evaluation["model"]["modules"] == released["model"]["modules"]


def test_candidate_calibration_targets_and_pipeline_are_consistent():
    pipeline = PipelineDefinition.load(
        ROOT / "pipelines/sbnd/full_chain_261029.yaml",
        workspace_override="/tmp/sbnd-candidate",
    )
    stages = {stage["name"]: stage for stage in pipeline.stages}
    configs = {name: load(stage["config"]) for name, stage in stages.items()}
    model = configs["export_full_chain_weights"]
    modules = model["model"]["modules"]
    released = load("model/sbnd/full_chain/model_260521.yaml")["model"]["modules"]
    for component in COMPONENTS:
        assert modules[component] == released[component]
    assert modules["grappa_inter"]["gnn_model"]["node_pred"]["type"] == 5
    calibration = modules["calibration"]
    assert calibration["stages"][0] == {"name": "gain", "gain": 1 / 0.02019}
    assert calibration["stages"][1:] == released["calibration"]["stages"][1:]
    cache = configs["cache_train_deghosting"]
    assert (
        cache["model"]["modules"]["chain"]["stages"][1]["config"]["calibration"]
        == calibration
    )
    producer = configs["cache_train_particle_graphs"]
    trainer = configs["train_grappa_inter"]
    objective = modules["grappa_inter_loss"]
    assert (
        producer["model"]["modules"]["grappa_inter_loss"]
        == trainer["model"]["modules"]["grappa_loss"]
        == objective
    )
    assert set(objective["node_loss"]) == {"type", "primary", "orient"}
    for task in ["type", "primary"]:
        assert objective["node_loss"][task]["min_iou"] == 0.5
        assert objective["node_loss"][task]["match_target"] == "group"
    assert objective["node_loss"]["primary"]["use_closest"] is True
    assert objective["node_loss"]["primary"]["secondary_label"] == 0
    standalone = load("model/sbnd/grappa_inter/model_261029.yaml")
    assert (
        "min_iou"
        not in standalone["model"]["modules"]["grappa_loss"]["node_loss"]["type"]
    )
    assert set(producer["io"]["writer"]["keys"]) == set(
        trainer["io"]["loader"]["dataset"]["keys"]
    )
    evaluation = configs["evaluate_full_chain"]
    assert evaluation["model"]["modules"] == modules
    assert (
        evaluation["geo"]
        == model["geo"]
        == cache["geo"]
        == {"detector": "sbnd", "tag": "sbndv2-6"}
    )
    assert not {"apply_calibrations", "flash_match"} & {
        p["name"] for p in evaluation["post"]["stages"]
    }
    for name in [
        "train_uresnet_ppn",
        "cache_train_segmentation",
        "evaluate_full_chain",
    ]:
        dataset = configs[name]["io"]["loader"]["dataset"]
        schema = dataset.get("primary", dataset)["schema"]
        options = schema["clust_label"]["particle_info"]
        assert not any(
            options[key]
            for key in [
                "type_include_secondary",
                "type_include_mpr",
                "primary_include_mpr",
            ]
        )
    assert configs["train_uresnet_ppn"]["base"]["epochs"] == 100.0
    for component, mod, backbone in [
        ("uresnet_deghost", "augment_uresnet", "uresnet"),
        ("uresnet_ppn", "augment_ppn", "uresnet_ppn"),
        ("graph_spice", "augment_graph_spice", "graph_spice"),
    ]:
        stage = stages[f"train_{component}"]
        assert not stage.get("apply_mods")
        default = configs[f"train_{component}"]
        assert "augment" not in default["io"]["loader"]["dataset"]
        default_net = default["model"]["modules"][backbone]
        if component == "uresnet_ppn":
            default_net = default_net["uresnet"]
        elif component == "graph_spice":
            default_net = default_net["embedder"]["uresnet"]
        assert "lattice" not in default_net
        # Optional modifiers remain available for later augmentation validation.
        cfg = spine_config.load_config(
            "include:\n  - "
            + stage["config"]
            + "\n  - train/sbnd/modifier/"
            + mod
            + "/mod_"
            + mod
            + "_261029.yaml\n",
            root_dir=str(CONFIG),
            download=False,
        )
        net = cfg["model"]["modules"][backbone]
        if component == "uresnet_ppn":
            net = net["uresnet"]
        elif component == "graph_spice":
            net = net["embedder"]["uresnet"]
        assert net["lattice"] == {"period": "auto"}
        flips = cfg["io"]["loader"]["dataset"]["augment"]["stages"]
        assert [f["axis"] for f in flips] == [0, 1, 2]
        assert all(
            f["keep_meta"] == (component != "uresnet_ppn")
            and f["use_geo_center"]
            and f["p"] == 0.5
            for f in flips
        )
    for stage in pipeline.stages:
        if stage.get("stage") == "train":
            assert stage["config"].endswith("261029.yaml")
            assert stage["val_entry_fraction_range"] == [0.0, 0.5]
    assert stages["evaluate_full_chain"]["entry_fraction_range"] == [0.5, 1.0]
    checkpoint = stages["export_full_chain_weights"]["export_weights"]
    assert (
        stages["evaluate_full_chain"]["weight_path"]
        == stages["report_full_chain"]["checkpoint"]
        == checkpoint
    )
    assert "deghosting" in configs["report_full_chain"]["metrics"]
    assert (
        "shower_fragment_primary"
        in configs["report_full_chain"]["metrics"]["nodes"]["tasks"]
    )


def test_candidate_ppn_reflection_keeps_raw_to_cached_index_mapping():
    import numpy as np
    from spine.data import Meta, TensorData
    from spine.geo import GeoManager
    from spine.io.augment import AugmentManager

    cfg = spine_config.load_config(
        "include:\n  - train/sbnd/uresnet_ppn/train_from_deghost_cache_261029.yaml\n  - train/sbnd/modifier/augment_ppn/mod_augment_ppn_261029.yaml\n",
        root_dir=str(CONFIG),
        download=False,
    )
    geo = GeoManager.initialize_or_get(**cfg["geo"])
    options = cfg["io"]["loader"]["dataset"]["augment"]
    for flip in options["stages"]:
        flip["p"] = 1.0
    manager = AugmentManager(**options)
    # An asymmetric image frame would crop rows under a fixed-frame reflection.
    lower = geo.tpc.center - 2.0
    meta = Meta(
        lower=lower, upper=lower + 10, size=np.ones(3), count=np.array([10] * 3)
    )
    coords = np.array([[1, 1, 1], [2, 2, 2], [3, 3, 3]])
    indices = np.array([0, 2])
    data = {
        "seg_label": TensorData(
            coords=coords.copy(), features=np.arange(3)[:, None], meta=meta
        ),
        "data_calib": TensorData(
            coords=coords[indices].copy(),
            features=np.array([[10.0], [20.0]]),
            meta=meta,
        ),
        "orig_index": indices.copy(),
    }
    state = np.random.get_state()
    try:
        result = manager(data)
    finally:
        np.random.set_state(state)
    np.testing.assert_array_equal(result["orig_index"], indices)
    np.testing.assert_array_equal(
        result["data_calib"].coords, result["seg_label"].coords[indices]
    )
    np.testing.assert_array_equal(result["data_calib"].features, [[10.0], [20.0]])
    assert len(result["seg_label"].features) == 3


@pytest.mark.parametrize("revision", [*MODEL_REVISIONS, "261029"])
def test_sbnd_starting_batches_and_s3df_profiles(revision):
    pipeline = PipelineDefinition.load(
        ROOT / f"pipelines/sbnd/full_chain_{revision}.yaml",
        workspace_override=f"/tmp/sbnd-budget-{revision}",
    )
    stages = {stage["name"]: stage for stage in pipeline.stages}
    for stage in pipeline.stages:
        assert stage["profile"].startswith("s3df_")
        assert "gpus_per_node" not in stage
        if stage["name"].startswith(("scan_", "build_", "export_", "report_")):
            assert stage["profile"] == "s3df_milano"
    for component, batch, profile, time in [
        ("uresnet_deghost", 16, "s3df_ampere_full", "5-00:00:00"),
        ("uresnet_ppn", 25, "s3df_ampere_full", "2-00:00:00"),
        ("graph_spice", 50, "s3df_ampere_full", "1-00:00:00"),
        ("grappa_shower", 24, "s3df_ampere", "2-00:00:00"),
        ("grappa_track", 32, "s3df_ampere", "1-00:00:00"),
        ("grappa_inter", 128, "s3df_ampere", "06:00:00"),
    ]:
        stage = stages[f"train_{component}"]
        loader = load(stage["config"])["io"]["loader"]
        key = "batch_size" if component == "uresnet_deghost" else "minibatch_size"
        assert loader[key] == batch
        assert stage["profile"] == profile
        assert stage["time"] == time
    for stage in pipeline.stages:
        if stage["name"].startswith("cache_"):
            assert stage["time"] == "06:00:00"
        elif stage["name"].startswith("scan_"):
            assert stage["time"] == "00:30:00"
        elif stage["name"].startswith("build_"):
            assert stage["time"] == "00:10:00"
    assert stages["evaluate_full_chain"]["time"] == "04:00:00"


def test_cli_source_lists_propagate_to_every_sbnd_input_and_report():
    train, validation = "/sdf/new/train.list", "/sdf/new/test.list"
    pipeline = PipelineDefinition.load(
        ROOT / "pipelines/sbnd/full_chain_261029.yaml",
        workspace_override="/tmp/sbnd-cli-sources",
        source_list=train,
        val_source_list=validation,
    )
    stages = {stage["name"]: stage for stage in pipeline.stages}
    for split, source in [("train", train), ("validation", validation)]:
        for operation in ["scan", "build"]:
            assert stages[f"{operation}_{split}_filter"]["source_list"] == source
        assert stages[f"cache_{split}_deghosting"]["source_list"] == source
        for step in ["segmentation", "fragment_graphs", "particle_graphs"]:
            assert (
                stages[f"cache_{split}_{step}"]["sources"]["primary"]["source_list"]
                == source
            )
    assert stages["train_uresnet_deghost"]["source_list"] == train
    assert stages["train_uresnet_deghost"]["val_source_list"] == validation
    assert stages["train_uresnet_ppn"]["sources"]["primary"]["source_list"] == train
    assert (
        stages["train_uresnet_ppn"]["validation_sources"]["primary"]["source_list"]
        == validation
    )
    assert stages["evaluate_full_chain"]["source_list"] == validation
    assert stages["report_full_chain"]["dataset"] == validation


def exotics_inter_network():
    return load("model/sbnd/grappa_inter/network_full_chain_261120_exotic.yaml")


GRAPPA_INTER_AUGMENT_MODS = (
    "augment_grappa_inter",
    "node_dropout_grappa_inter",
    "edge_dropout_grappa_inter",
)


def test_ancestry_cache_only_adds_a_stage_and_keys():
    """The ancestry stage re-materializes the exotics graphs unchanged."""
    recache = load("cache/sbnd/grappa_shower_track/particle_graphs_261203_exotic.yaml")
    exotics = load("cache/sbnd/grappa_shower_track/particle_graphs_261120_exotic.yaml")

    writer = recache["io"]["writer"]
    assert writer["stage"] == "particle_graphs_ancestry"
    assert writer["keys"] == exotics["io"]["writer"]["keys"] + [
        "particle_graph_node_dropout_group_ids",
        "particle_graph_clusts",
        "particle_graph_shapes",
    ]
    # Probability zero only requests ancestor metadata; nothing is dropped
    assert recache["model"]["modules"]["grappa_inter"].pop("augment") == {
        "node_dropout": {"probability": 0.0, "group_by": "ancestor"}
    }
    for config in (recache, exotics):
        config["io"]["writer"].pop("stage")
        config["io"]["writer"].pop("keys")
    assert recache == exotics


@pytest.mark.parametrize("name", GRAPPA_INTER_AUGMENT_MODS)
def test_grappa_inter_augment_mods_merge_instead_of_override(name):
    """Overrides cannot create the missing augment block and would be skipped."""
    import yaml

    path = CONFIG / f"train/sbnd/modifier/{name}/mod_{name}_261203.yaml"
    mod = yaml.safe_load(path.read_text())
    assert mod["__meta__"]["kind"] == "mod" and mod["__meta__"]["name"] == name
    assert "override" not in mod
    assert list(mod["model"]["modules"]["grappa"]) == ["augment"]


def test_augment_family_trainer_is_the_exotic_baseline_on_the_ancestry_stage():
    """Only the cache stage and the ancestor groups differ from the baseline."""
    baseline = load("train/sbnd/grappa_inter/train_from_particle_cache_261120_exotic.yaml")
    ancestry = load(
        "train/sbnd/grappa_inter/train_from_particle_cache_261204_exotic_ancestry.yaml"
    )

    dataset = ancestry["io"]["loader"]["dataset"]
    assert dataset.pop("stage") == "particle_graphs_ancestry"
    assert dataset["keys"].pop() == "particle_graph_node_dropout_group_ids"
    assert (
        ancestry["model"]["network_input"].pop("node_dropout_group_ids")
        == "particle_graph_node_dropout_group_ids"
    )
    baseline["io"]["loader"]["dataset"].pop("stage")
    assert ancestry == baseline


AUGMENT_FAMILY = {
    "node_dropout": ("node_dropout_grappa_inter:261203", "node_dropout"),
    "edge_dropout": ("edge_dropout_grappa_inter:261203", "edge_dropout"),
    "ancestor_dropout": ("augment_grappa_inter:261203", "node_dropout"),
}


def test_augment_family_variants_differ_only_in_mod_and_probability():
    pipeline = PipelineDefinition.load(
        ROOT / "pipelines/sbnd/grappa_inter_augment_exotic_261204.yaml",
        workspace_override="/tmp/sbnd-augment-family",
    )
    stages = {stage["name"]: stage for stage in pipeline.stages}
    shared = ("config", "source", "val_source", "val_entry_fraction_range")
    reference = stages["train_grappa_inter_ancestor_dropout_p10"]

    for kind, (mod, block) in AUGMENT_FAMILY.items():
        for name, value in (("p10", "0.10"), ("p50", "0.50")):
            train = stages[f"train_grappa_inter_{kind}_{name}"]
            assert train["apply_mods"] == [mod]
            assert train["set"] == [
                f"model.modules.grappa.augment.{block}.probability={value}"
            ]
            assert "warm_start" not in train
            assert all(train[key] == reference[key] for key in shared)

    # The family is training only: six variants, nothing else
    assert sorted(stages) == sorted(
        f"train_grappa_inter_{kind}_{name}"
        for kind in AUGMENT_FAMILY
        for name in ("p10", "p50")
    )


CNN_TRAINERS = {
    "truth": "train/sbnd/grappa_inter/train_261214_cnn.yaml",
    "reco": "train/sbnd/grappa_inter/train_reco_261214_cnn.yaml",
}
CNN_EVALUATORS = {
    "truth": "test/sbnd/grappa_inter/evaluate_261214_cnn.yaml",
    "reco": "test/sbnd/grappa_inter/evaluate_reco_261214_cnn.yaml",
}
LATTICE_MOD = "lattice_phase_grappa_inter:261214"
ANCESTOR_MOD = "augment_grappa_inter:261203"
CNN_FAMILY = {
    "": [],
    "_lattice": [LATTICE_MOD],
    "_lattice_ancestor_p10": [LATTICE_MOD, ANCESTOR_MOD],
}
# Node-only encoding (noe) twins of the CNN family
NOE_TRAINERS = {
    "truth": "train/sbnd/grappa_inter/train_261214_cnn_noe.yaml",
    "reco": "train/sbnd/grappa_inter/train_reco_261214_cnn_noe.yaml",
}
NOE_EVALUATORS = {
    "truth": "test/sbnd/grappa_inter/evaluate_261214_cnn_noe.yaml",
    "reco": "test/sbnd/grappa_inter/evaluate_reco_261214_cnn_noe.yaml",
}
NOE_LATTICE_MOD = "lattice_phase_grappa_inter_noe:261214"
NOE_FAMILY = {
    "": [],
    "_lattice": [NOE_LATTICE_MOD],
    "_lattice_ancestor_p10": [NOE_LATTICE_MOD, ANCESTOR_MOD],
}
# Hybrid (geoe) twins: the node-only CNN with geometric edge features
GEOE_TRAINERS = {
    "truth": "train/sbnd/grappa_inter/train_261214_cnn_geoe.yaml",
    "reco": "train/sbnd/grappa_inter/train_reco_261214_cnn_geoe.yaml",
}
GEOE_EVALUATORS = {
    "truth": "test/sbnd/grappa_inter/evaluate_261214_cnn_geoe.yaml",
    "reco": "test/sbnd/grappa_inter/evaluate_reco_261214_cnn_geoe.yaml",
}
# Stage infix -> (trainers, evaluators, variant mods)
CNN_ENCODINGS = {
    "": (CNN_TRAINERS, CNN_EVALUATORS, CNN_FAMILY),
    "noe_": (NOE_TRAINERS, NOE_EVALUATORS, NOE_FAMILY),
    "geoe_": (GEOE_TRAINERS, GEOE_EVALUATORS, NOE_FAMILY),
}


@pytest.mark.parametrize("kind", CNN_TRAINERS)
def test_cnn_family_trainers_learn_the_exotics_task_without_augmentation(kind):
    """Six-class PID on the exotics graph, no orientation, no augmentation."""
    config = load(CNN_TRAINERS[kind])
    grappa = config["model"]["modules"]["grappa"]
    assert grappa["graph"] == exotics_inter_network()["graph"]
    assert grappa["graph"]["max_length"][4] == 250  # track-track, in voxels
    assert grappa["gnn_model"]["node_pred"] == {"type": 6, "primary": 2}
    assert grappa["gnn_model"]["node_feats"] == grappa["gnn_model"]["edge_feats"] == 64
    assert set(config["model"]["modules"]["grappa_loss"]["node_loss"]) == {
        "type",
        "primary",
    }
    assert not any("orient" in key for key in config["model"].get("loss_input", {}))
    for encoder in ("node_encoder", "edge_encoder"):
        assert grappa[encoder]["provider"] == "cnn"
        assert grappa[encoder]["feature_size"] == 64
        assert "lattice" not in grappa[encoder]
    assert "augment" not in grappa
    assert config["io"]["loader"]["minibatch_size"] == 16
    assert config["io"]["loader"]["num_workers"] == 3


def test_cnn_family_inputs_share_one_network():
    """Truth and reco runs share the network; only their particles differ
    (reco losses also match cached reco particles to truth groups)."""
    truth, reco = (load(path) for path in CNN_TRAINERS.values())
    assert reco["model"]["modules"]["grappa"] == truth["model"]["modules"]["grappa"]


def test_cnn_family_reco_trainer_encodes_cached_reco_particles():
    """The ancestry trainer's cached graph and targets, CNN-encoded from voxels."""
    reco = load(CNN_TRAINERS["reco"])
    ancestry = load(
        "train/sbnd/grappa_inter/train_from_particle_cache_261204_exotic_ancestry.yaml"
    )
    dataset = reco["io"]["loader"]["dataset"]
    assert dataset["stage"] == "particle_graphs_ancestry"
    assert dataset["stage_map"] == {"data_calib": "deghosting"}
    assert dataset["keys"] == ancestry["io"]["loader"]["dataset"]["keys"] + [
        "data_calib",
        "particle_graph_clusts",
        "particle_graph_shapes",
    ]
    network_input = reco["model"]["network_input"]
    assert network_input["data"] == "data_calib"
    assert network_input["clusts"] == "particle_graph_clusts"
    assert network_input["shapes"] == "particle_graph_shapes"
    assert network_input["edge_index"] == "particle_graph_edge_index"
    assert (
        network_input["node_dropout_group_ids"]
        == "particle_graph_node_dropout_group_ids"
    )
    assert "node_features" not in network_input
    assert "edge_features" not in network_input
    assert reco["train"] == ancestry["train"]
    assert reco["validation"] == ancestry["validation"]


def test_lattice_phase_mod_merges_into_both_cnn_encoders():
    import yaml

    path = CONFIG / (
        "train/sbnd/modifier/lattice_phase_grappa_inter/"
        "mod_lattice_phase_grappa_inter_261214.yaml"
    )
    mod = yaml.safe_load(path.read_text())
    assert mod["__meta__"]["kind"] == "mod"
    assert mod["__meta__"]["name"] == "lattice_phase_grappa_inter"
    assert "override" not in mod
    assert mod["model"]["modules"]["grappa"] == {
        "node_encoder": {"lattice": {"period": "auto"}},
        "edge_encoder": {"lattice": {"period": "auto"}},
    }


@pytest.mark.parametrize("kind", CNN_TRAINERS)
def test_cnn_family_mods_add_only_their_augmentation(kind, tmp_path):
    """Each variant is the unaugmented trainer plus its mods' content only."""
    manager = ConfigManager(ROOT)

    def compose(mods, tag):
        job = tmp_path / tag
        job.mkdir()
        config = spine_config.load_config_file(
            manager.create_composite_config(CNN_TRAINERS[kind], mods, job),
            download=False,
        )
        config.pop("__meta__", None)
        return config

    plain = compose([], "plain")
    lattice = compose([LATTICE_MOD], "lattice")
    both = compose([LATTICE_MOD, ANCESTOR_MOD], "both")

    grappa = lattice["model"]["modules"]["grappa"]
    for encoder in ("node_encoder", "edge_encoder"):
        assert grappa[encoder].pop("lattice") == {"period": "auto"}
    assert lattice == plain

    assert both["model"]["modules"]["grappa"].pop("augment") == {
        "node_dropout": {"probability": 0.1, "group_by": "ancestor", "keep_one": True}
    }
    grappa = both["model"]["modules"]["grappa"]
    for encoder in ("node_encoder", "edge_encoder"):
        assert grappa[encoder].pop("lattice") == {"period": "auto"}
    assert both == plain


def test_cnn_family_variants_differ_only_in_inputs_and_mods():
    pipeline = PipelineDefinition.load(
        ROOT / "pipelines/sbnd/grappa_inter_cnn_encoder_261214.yaml",
        workspace_override="/tmp/sbnd-cnn-family",
    )
    stages = {stage["name"]: stage for stage in pipeline.stages}
    workspace = "/tmp/sbnd-cnn-family"
    inputs = {
        "truth": {
            "source_list": (
                "/lus/eagle/projects/neutrinoGPU/jmueller/spine_train/datasets/"
                "v10_14_02/mixed/train/files.txt"
            ),
            "val_source_list": (
                "/lus/eagle/projects/neutrinoGPU/jmueller/spine_train/datasets/"
                "v10_14_02/mixed/test/files.txt"
            ),
            "entry_filter": f"{workspace}/filter/train/accepted.yaml",
            "val_entry_filter": f"{workspace}/filter/validation/accepted.yaml",
        },
        "reco": {
            "source": f"{workspace}/cache/train.spine-cache",
            "val_source": f"{workspace}/cache/validation.spine-cache",
        },
    }

    expected = []
    for infix, (trainers, evaluators, family) in CNN_ENCODINGS.items():
        for kind, fields in inputs.items():
            for suffix, mods in family.items():
                name = f"train_grappa_inter_cnn_{infix}{kind}{suffix}"
                expected.append(name)
                check_cnn_family_stages(
                    stages, name, trainers[kind], evaluators[kind], mods,
                    kind, fields, workspace,
                )

    # Eighteen trainings and their evaluations, nothing else
    assert sorted(stages) == sorted(
        expected + [name.replace("train_", "evaluate_", 1) for name in expected]
    )


def check_cnn_family_stages(
    stages, name, trainer, evaluator, mods, kind, fields, workspace
):
    """One family run: its training stage and its held-out evaluation."""
    train = stages[name]
    assert train["config"] == trainer
    assert train["stage"] == "train"
    assert train.get("apply_mods", []) == mods
    assert "set" not in train and "warm_start" not in train
    assert all(train[key] == value for key, value in fields.items())
    assert train["val_entry_fraction_range"] == [0.0, 0.5]
    assert train["run_dir"] == f"{workspace}/train/{name[len('train_'):]}"
    assert train["profile"] == "anl_polaris_capacity_full"

    evaluate = stages[name.replace("train_", "evaluate_", 1)]
    assert evaluate["config"] == evaluator
    assert evaluate["depends_on"] == [name]
    assert evaluate["entry_fraction_range"] == [0.5, 1.0]
    assert evaluate["weight_path"] == (
        f"{train['run_dir']}/weights/snapshot-best.ckpt"
    )
    assert evaluate["run_dir"] == (
        f"{workspace}/metrics/{name[len('train_'):]}"
    )
    if kind == "truth":
        assert evaluate["source_list"] == fields["val_source_list"]
        assert evaluate["entry_filter"] == fields["val_entry_filter"]
        assert evaluate["profile"] == "anl_polaris_capacity_packed"
        assert evaluate["ntasks"] == 4
    else:
        assert evaluate["source"] == fields["val_source"]
        assert evaluate["profile"] == "anl_polaris_capacity_full"


@pytest.mark.parametrize(
    "trainer, evaluator",
    [
        (trainers[kind], evaluators[kind])
        for trainers, evaluators, _ in CNN_ENCODINGS.values()
        for kind in trainers
    ],
)
def test_cnn_family_evaluators_are_the_trainers_without_training(trainer, evaluator):
    """One evaluator per input and encoding scores every augmentation variant."""
    train = load(trainer)
    evaluate = load(evaluator)
    assert evaluate["model"] == train["model"]
    assert "train" not in evaluate and "validation" not in evaluate
    assert evaluate["base"]["iterations"] == -1
    loader = dict(evaluate["io"]["loader"])
    assert "sampler" not in loader
    reference = dict(train["io"]["loader"])
    reference.pop("sampler")
    assert loader == reference


@pytest.mark.parametrize("kind", NOE_TRAINERS)
def test_noe_trainers_drop_the_edge_encoder_for_a_positional_node_encoder(kind):
    """Node-only twins differ from the CNN trainers only in the encoders and
    in training at the baseline's batch."""
    cnn = load(CNN_TRAINERS[kind])
    noe = load(NOE_TRAINERS[kind])
    cnn_grappa = cnn["model"]["modules"].pop("grappa")
    noe_grappa = noe["model"]["modules"].pop("grappa")
    cnn.pop("__meta__", None)
    noe.pop("__meta__", None)
    assert cnn["io"]["loader"].pop("minibatch_size") == 16
    assert noe["io"]["loader"].pop("minibatch_size") == 128
    assert noe == cnn

    # SPINE appends the normalized coordinates itself: one charge channel
    node_encoder = dict(cnn_grappa["node_encoder"])
    node_encoder.update(coord_conv=True, spatial_size=6144)
    assert noe_grappa["node_encoder"] == node_encoder
    assert noe_grappa["node_encoder"]["num_input"] == 1
    assert "edge_encoder" not in noe_grappa
    assert noe_grappa["gnn_model"].pop("edge_feats") == 0
    assert cnn_grappa["gnn_model"].pop("edge_feats") == 64
    for key in ("node_encoder", "edge_encoder"):
        cnn_grappa.pop(key)
        noe_grappa.pop(key, None)
    assert noe_grappa == cnn_grappa


def test_noe_lattice_phase_mod_touches_only_the_node_encoder():
    import yaml

    path = CONFIG / (
        "train/sbnd/modifier/lattice_phase_grappa_inter_noe/"
        "mod_lattice_phase_grappa_inter_noe_261214.yaml"
    )
    mod = yaml.safe_load(path.read_text())
    assert mod["__meta__"]["kind"] == "mod"
    assert mod["__meta__"]["name"] == "lattice_phase_grappa_inter_noe"
    assert "override" not in mod
    assert mod["model"]["modules"]["grappa"] == {
        "node_encoder": {"lattice": {"period": "auto"}},
    }


@pytest.mark.parametrize("kind", NOE_TRAINERS)
def test_noe_family_mods_add_only_their_augmentation(kind, tmp_path):
    """Each node-only variant is its trainer plus its mods' content only, and
    no mod brings back an edge encoder."""
    manager = ConfigManager(ROOT)

    def compose(mods, tag):
        job = tmp_path / tag
        job.mkdir()
        config = spine_config.load_config_file(
            manager.create_composite_config(NOE_TRAINERS[kind], mods, job),
            download=False,
        )
        config.pop("__meta__", None)
        return config

    plain = compose([], "plain")
    lattice = compose([NOE_LATTICE_MOD], "lattice")
    both = compose([NOE_LATTICE_MOD, ANCESTOR_MOD], "both")

    for config in (lattice, both):
        assert "edge_encoder" not in config["model"]["modules"]["grappa"]
    node_encoder = lattice["model"]["modules"]["grappa"]["node_encoder"]
    assert node_encoder.pop("lattice") == {"period": "auto"}
    assert lattice == plain

    assert both["model"]["modules"]["grappa"].pop("augment") == {
        "node_dropout": {"probability": 0.1, "group_by": "ancestor", "keep_one": True}
    }
    node_encoder = both["model"]["modules"]["grappa"]["node_encoder"]
    assert node_encoder.pop("lattice") == {"period": "auto"}
    assert both == plain


GENIE_CACHE_FIELDS = (
    "kind",
    "operation",
    "config",
    "cache_stage",
    "in_place",
    "module_weight",
    "cpus_per_task",
    "workers",
    "profile",
    "time",
)


def test_genie_samples_are_cached_like_the_exotics_validation_split():
    """Each GENIE sample repeats the exotics caching stages, without the filter."""
    exotic = {
        stage["name"]: stage
        for stage in PipelineDefinition.load(
            ROOT / "pipelines/sbnd/full_chain_261120_exotic.yaml",
            workspace_override="/tmp/sbnd-genie",
        ).stages
    }
    genie = {
        stage["name"]: stage
        for stage in PipelineDefinition.load(
            ROOT / "pipelines/sbnd/grappa_inter_genie_261205.yaml",
            workspace_override="/tmp/sbnd-genie",
        ).stages
    }
    reference = {
        "cache_{}_deghosting": exotic["cache_validation_deghosting"],
        "cache_{}_segmentation": exotic["cache_validation_segmentation"],
        "cache_{}_fragment_graphs": exotic["cache_validation_fragment_graphs"],
        "cache_{}_particle_graphs_ancestry": exotic[
            "cache_validation_particle_graphs_ancestry"
        ],
    }
    assert not [name for name in genie if name.startswith(("scan_", "build_"))]
    assert "depends_on" not in genie["cache_genie_full_deghosting"]
    for sample in ("genie_full", "genie_kaon"):
        for pattern, expected in reference.items():
            stage = genie[pattern.format(sample)]
            for field in GENIE_CACHE_FIELDS:
                if field == "module_weight" and pattern.endswith("ancestry"):
                    # The exotics pipeline keeps snapshot placeholders; GENIE
                    # pins the snapshots that built the exotics caches
                    continue
                assert stage.get(field) == expected.get(field), (stage["name"], field)
            assert stage.get("ntasks") == expected.get("ntasks")
            # Every entry is cached: no event-size selection
            assert "entry_filter" not in stage
            # Only the GrapPA cache adapts to the larger events: the SBND
            # inference batch and a per-entry edge cap on every GrapPA graph
            if stage["name"].endswith("particle_graphs_ancestry"):
                assert stage["set"] == [
                    "io.loader.minibatch_size=8",
                    "model.modules.grappa_shower.graph.max_count=1000000",
                    "model.modules.grappa_track.graph.max_count=1000000",
                    "model.modules.grappa_inter.graph.max_count=1000000",
                ]
            else:
                assert "set" not in stage
            if "cache_repository" in stage:
                assert stage["cache_repository"] == (
                    f"/tmp/sbnd-genie/cache/{sample}.spine-cache"
                )


def test_genie_validation_mirrors_the_in_training_validation():
    """Every run is validated on each GENIE cache as it is on the exotics cache."""
    genie = PipelineDefinition.load(
        ROOT / "pipelines/sbnd/grappa_inter_genie_261205.yaml",
        workspace_override="/tmp/sbnd-genie",
    ).stages
    augment = {
        stage["name"]: stage
        for stage in PipelineDefinition.load(
            ROOT / "pipelines/sbnd/grappa_inter_augment_exotic_261204.yaml",
            workspace_override="/tmp/sbnd-genie",
        ).stages
    }
    validator = "test/sbnd/grappa_inter/validate_from_particle_cache_261205_exotic.yaml"
    # The baseline-network runs (model_runs are tested with their trainers)
    validations = [
        stage
        for stage in genie
        if stage.get("stage") == "validation" and "apply_mods" not in stage
    ]
    run_dirs = {stage["run_dir"] for stage in augment.values()} | {
        "/tmp/sbnd-genie/train/grappa_inter"
    }
    assert len(validations) == 2 * len(run_dirs)
    for stage in validations:
        sample = stage["validation_name"]
        assert stage["name"].endswith(f"_{sample}")
        assert stage["config"] == validator
        assert stage["source"] == f"/tmp/sbnd-genie/cache/{sample}.spine-cache"
        assert stage["depends_on"] == [f"cache_{sample}_particle_graphs_ancestry"]
        assert stage["run_dir"] in run_dirs
        # The same half of each cache the trainers validate on
        assert stage["entry_fraction_range"] == next(
            iter(augment.values())
        )["val_entry_fraction_range"]


def test_genie_validator_is_the_ancestry_trainer_without_training():
    trainer = load(
        "train/sbnd/grappa_inter/train_from_particle_cache_261204_exotic_ancestry.yaml"
    )
    validator = load(
        "test/sbnd/grappa_inter/validate_from_particle_cache_261205_exotic.yaml"
    )
    assert "train" not in validator and "validation" not in validator
    assert validator["base"].pop("iterations") == -1
    for config in (trainer, validator):
        config.pop("train", None)
        config.pop("validation", None)
        config["base"].pop("epochs", None)
        config["io"]["loader"].pop("sampler", None)
    assert validator == trainer


def test_genie_evaluations_score_each_best_checkpoint_on_held_out_halves():
    """Logit and full-chain evaluations cover every run and sample alike."""
    stages = {
        stage["name"]: stage
        for stage in PipelineDefinition.load(
            ROOT / "pipelines/sbnd/grappa_inter_genie_261205.yaml",
            workspace_override="/tmp/sbnd-genie",
        ).stages
    }
    exotic = {
        stage["name"]: stage
        for stage in PipelineDefinition.load(
            ROOT / "pipelines/sbnd/full_chain_261120_exotic.yaml",
            workspace_override="/tmp/sbnd-genie",
        ).stages
    }
    runs = sorted(
        name[len("export_full_chain_"):]
        for name in stages
        if name.startswith("export_full_chain_")
    )
    assert len(runs) == 7
    caches = {
        "exotics": "/tmp/sbnd-genie/cache/validation.spine-cache",
        "genie_full": "/tmp/sbnd-genie/cache/genie_full.spine-cache",
        "genie_kaon": "/tmp/sbnd-genie/cache/genie_kaon.spine-cache",
    }
    for run in runs:
        export = stages[f"export_full_chain_{run}"]
        best = export["module_weight"]["grappa_inter"]
        assert best.endswith("/weights/snapshot-best.ckpt")
        reference = exotic["export_full_chain_weights"]
        assert export["config"] == reference["config"]
        for module in ("uresnet_deghost", "uresnet_ppn", "graph_spice"):
            assert export["module_weight"][module] == reference["module_weight"][module]

        for sample, cache in caches.items():
            logits = stages[f"evaluate_logits_{run}_{sample}"]
            assert logits["source"] == cache
            assert logits["weight_path"] == best
            assert logits["entry_fraction_range"] == [0.5, 1.0]
            assert logits["output"].endswith(f"/{sample}/{run}.h5")

            evaluate = stages[f"evaluate_full_chain_{run}_{sample}"]
            report = stages[f"report_full_chain_{run}_{sample}"]
            for field in ("config", "entry_fraction_range", "in_place", "num_workers",
                          "ntasks", "time"):
                assert evaluate[field] == exotic["evaluate_full_chain"][field], field
            assert evaluate["weight_path"] == export["export_weights"]
            assert report["config"] == exotic["report_full_chain"]["config"]
            assert report["dataset"] == evaluate["source_list"]
            assert report["input_dir"] == f"{evaluate['run_dir']}/latest"
            assert report["dataset_selection"] == exotic["report_full_chain"][
                "dataset_selection"
            ]

    # The exotics full-chain evaluation reads the split the exotics pipeline does
    assert (
        stages[f"evaluate_full_chain_{runs[0]}_exotics"]["source_list"]
        == exotic["evaluate_full_chain"]["source_list"]
    )


def test_logit_writer_adds_only_an_hdf5_writer_to_the_validator():
    validator = load(
        "test/sbnd/grappa_inter/validate_from_particle_cache_261205_exotic.yaml"
    )
    writer = load(
        "test/sbnd/grappa_inter/evaluate_logits_from_particle_cache_261205_exotic.yaml"
    )
    io = writer["io"].pop("writer")
    assert io["provider"] == "hdf5"
    # The cached edge index is an EdgeIndexData product: format 1 cannot write it
    assert io["format_version"] == 2
    assert {"node_type_pred", "node_primary_pred", "edge_pred"} <= set(io["keys"])
    cached = set(validator["io"]["loader"]["dataset"]["keys"])
    written_inputs = {key for key in io["keys"] if key.startswith("particle_graph_")}
    assert written_inputs <= cached
    assert writer["base"].pop("unwrap") is True
    validator["base"].pop("unwrap")
    # The HDF5 writer needs numpy model outputs
    assert writer["model"].pop("to_numpy") is True
    validator["model"].pop("to_numpy", None)
    assert writer == validator


@pytest.mark.parametrize("kind", GEOE_TRAINERS)
def test_geoe_trainers_add_geometric_edges_to_the_node_only_trainers(kind):
    """Hybrid twins are the node-only trainers with the baseline's 19 geometric
    edge features: computed live for truth, read from the cache for reco."""
    noe = load(NOE_TRAINERS[kind])
    geoe = load(GEOE_TRAINERS[kind])
    noe_grappa = noe["model"]["modules"].pop("grappa")
    geoe_grappa = geoe["model"]["modules"].pop("grappa")
    noe.pop("__meta__", None)
    geoe.pop("__meta__", None)

    edge_features = geoe["model"]["network_input"].pop("edge_features", None)
    if kind == "reco":
        assert edge_features == "particle_graph_edge_features"
        assert edge_features in geoe["io"]["loader"]["dataset"]["keys"]
    else:
        assert edge_features is None
    assert geoe == noe
    assert geoe["io"]["loader"]["minibatch_size"] == 128

    assert geoe_grappa.pop("edge_encoder") == {"provider": "geo", "use_numpy": True}
    assert geoe_grappa["gnn_model"].pop("edge_feats") == 19
    assert noe_grappa["gnn_model"].pop("edge_feats") == 0
    assert geoe_grappa == noe_grappa


@pytest.mark.parametrize("kind", GEOE_TRAINERS)
def test_geoe_family_mods_add_only_their_augmentation(kind, tmp_path):
    """The node-only lattice mod shifts only the CNN node images; the geometric
    edge encoder is untouched."""
    manager = ConfigManager(ROOT)

    def compose(mods, tag):
        job = tmp_path / tag
        job.mkdir()
        config = spine_config.load_config_file(
            manager.create_composite_config(GEOE_TRAINERS[kind], mods, job),
            download=False,
        )
        config.pop("__meta__", None)
        return config

    plain = compose([], "plain")
    lattice = compose([NOE_LATTICE_MOD], "lattice")
    both = compose([NOE_LATTICE_MOD, ANCESTOR_MOD], "both")

    for config in (lattice, both):
        assert config["model"]["modules"]["grappa"]["edge_encoder"] == {
            "provider": "geo",
            "use_numpy": True,
        }
    node_encoder = lattice["model"]["modules"]["grappa"]["node_encoder"]
    assert node_encoder.pop("lattice") == {"period": "auto"}
    assert lattice == plain

    assert both["model"]["modules"]["grappa"].pop("augment") == {
        "node_dropout": {"probability": 0.1, "group_by": "ancestor", "keep_one": True}
    }
    node_encoder = both["model"]["modules"]["grappa"]["node_encoder"]
    assert node_encoder.pop("lattice") == {"period": "auto"}
    assert both == plain


GNN_OPTIONS = ("gnn_mp5", "gnn_w256")
GNN_REFERENCES = {
    "baseline": (
        "train/sbnd/grappa_inter/train_from_particle_cache_261204_exotic_ancestry.yaml",
        "train/sbnd/grappa_inter/train_from_particle_cache_261216_exotic_ancestry_{}.yaml",
    ),
    "cnn_geoe_reco": (
        GEOE_TRAINERS["reco"],
        "train/sbnd/grappa_inter/train_reco_261216_cnn_geoe_{}.yaml",
    ),
}
GNN_MLPS = (("edge_layer", "mlp"), ("node_layer", "message_mlp"), ("node_layer", "aggr_mlp"))


def strip_gnn_option(gnn, option):
    """Undo one GNN capacity option in place, checking what it changed."""
    if option == "gnn_mp5":
        assert gnn.pop("num_mp") == 5
    else:
        assert "num_mp" not in gnn
        for layer, mlp in GNN_MLPS:
            assert gnn[layer][mlp]["width"] == 256
            gnn[layer][mlp]["width"] = 128


@pytest.mark.parametrize("option", GNN_OPTIONS)
@pytest.mark.parametrize("reference", GNN_REFERENCES)
def test_gnn_capacity_trainers_change_only_the_gnn(reference, option):
    """Each option is its reference trainer with a deeper or wider GNN."""
    path, template = GNN_REFERENCES[reference]
    base = load(path)
    larger = load(template.format(option))
    base.pop("__meta__", None)
    larger.pop("__meta__", None)
    assert "num_mp" not in base["model"]["modules"]["grappa"]["gnn_model"]
    strip_gnn_option(larger["model"]["modules"]["grappa"]["gnn_model"], option)
    assert larger == base


@pytest.mark.parametrize("option", GNN_OPTIONS)
def test_gnn_capacity_evaluators_match_their_hybrid_trainers(option):
    """Each evaluator is the hybrid evaluator with its trainer's GNN, so the
    checkpoints load."""
    train = load(f"train/sbnd/grappa_inter/train_reco_261216_cnn_geoe_{option}.yaml")
    evaluate = load(f"test/sbnd/grappa_inter/evaluate_reco_261216_cnn_geoe_{option}.yaml")
    reference = load(GEOE_EVALUATORS["reco"])
    assert evaluate["model"] == train["model"]
    evaluate.pop("__meta__", None)
    reference.pop("__meta__", None)
    strip_gnn_option(evaluate["model"]["modules"]["grappa"]["gnn_model"], option)
    assert evaluate == reference


def test_gnn_capacity_family_stages():
    workspace = "/tmp/sbnd-gnn-family"
    pipeline = PipelineDefinition.load(
        ROOT / "pipelines/sbnd/grappa_inter_gnn_capacity_261216.yaml",
        workspace_override=workspace,
    )
    stages = {stage["name"]: stage for stage in pipeline.stages}
    reco = {
        "source": f"{workspace}/cache/train.spine-cache",
        "val_source": f"{workspace}/cache/validation.spine-cache",
    }

    expected = []
    for option in GNN_OPTIONS:
        name = f"train_grappa_inter_{option}_baseline"
        expected.append(name)
        train = stages[name]
        assert train["config"] == GNN_REFERENCES["baseline"][1].format(option)
        assert train["stage"] == "train"
        assert "apply_mods" not in train and "set" not in train
        assert "warm_start" not in train
        assert all(train[key] == value for key, value in reco.items())
        assert train["val_entry_fraction_range"] == [0.0, 0.5]
        assert train["run_dir"] == f"{workspace}/train/grappa_inter_{option}_baseline"
        assert train["profile"] == "anl_polaris_capacity_full"

        name = f"train_grappa_inter_{option}_cnn_geoe_reco_lattice"
        expected += [name, name.replace("train_", "evaluate_", 1)]
        check_cnn_family_stages(
            stages, name,
            GNN_REFERENCES["cnn_geoe_reco"][1].format(option),
            f"test/sbnd/grappa_inter/evaluate_reco_261216_cnn_geoe_{option}.yaml",
            [NOE_LATTICE_MOD], "reco", reco, workspace,
        )

    assert sorted(stages) == sorted(expected)


CHARGE_SCALE_PIPELINE = ROOT / "pipelines/sbnd/grappa_inter_charge_scale_261220.yaml"
VALIDATION_MOD = "standalone_validation_grappa_inter:261220"
ANCESTRY_TRAINER = (
    "train/sbnd/grappa_inter/train_from_particle_cache_261204_exotic_ancestry.yaml"
)


def compose_config(base, mods, job):
    """Load a trainer with mods applied, as spine-prod composes a stage."""
    job.mkdir()
    path = ConfigManager(ROOT).create_composite_config(base, mods, job)
    config = spine_config.load_config_file(path, download=False)
    config.pop("__meta__", None)
    return config


def charge_scale_runs():
    """The pipeline's `runs` collection (literal values, no variables)."""
    import yaml

    return yaml.safe_load(CHARGE_SCALE_PIPELINE.read_text())["collections"]["runs"]


def test_charge_scale_calibration_prepends_the_detector_variation():
    """The varied calibration is the nominal one preceded by the exact response
    and smearing of the charge-scale modifier."""
    nominal = load("model/sbnd/calibration/calibration_261029.yaml")["stages"]
    varied = load("model/sbnd/calibration/calibration_261220_charge_scale.yaml")["stages"]
    import yaml

    mod = yaml.safe_load(
        (CONFIG / "infer/sbnd/modifier/charge_scale/mod_charge_scale_260813.yaml")
        .read_text()
    )
    variation = mod["override"]["model.modules.calibration"]["stages"]
    assert [stage["name"] for stage in variation] == ["response", "smearing"]
    assert varied == variation + nominal


def test_charge_scale_deghosting_changes_only_the_calibration():
    nominal = load("cache/sbnd/uresnet_deghost/deghosting_261120_exotic.yaml")
    varied = load("cache/sbnd/uresnet_deghost/deghosting_261220_exotic_charge_scale.yaml")
    for config in (nominal, varied):
        config.pop("__meta__", None)
    stages = varied["model"]["modules"]["chain"]["stages"]
    calibration = stages[1]["config"].pop("calibration")
    assert calibration == load(
        "model/sbnd/calibration/calibration_261220_charge_scale.yaml"
    )
    nominal["model"]["modules"]["chain"]["stages"][1]["config"].pop("calibration")
    assert varied == nominal


def test_validation_mods_reproduce_the_baseline_validator_and_logit_writer(tmp_path):
    validator = compose_config(ANCESTRY_TRAINER, [VALIDATION_MOD], tmp_path / "val")
    reference = load("test/sbnd/grappa_inter/validate_from_particle_cache_261205_exotic.yaml")
    reference.pop("__meta__", None)
    assert validator == reference

    writer = compose_config(
        ANCESTRY_TRAINER,
        [VALIDATION_MOD, "grappa_inter_orient_logits:261220"],
        tmp_path / "logits",
    )
    reference = load(
        "test/sbnd/grappa_inter/evaluate_logits_from_particle_cache_261205_exotic.yaml"
    )
    reference.pop("__meta__", None)
    assert writer == reference


def test_logit_mods_differ_only_in_the_orientation_products():
    import yaml

    def keys(name):
        path = CONFIG / f"train/sbnd/modifier/{name}/mod_{name}_261220.yaml"
        return yaml.safe_load(path.read_text())["override"]["io.writer"]["keys"]

    orient = keys("grappa_inter_orient_logits")
    plain = keys("grappa_inter_logits")
    assert [key for key in orient if "orient" not in key] == plain
    assert sorted(set(orient) - set(plain)) == [
        "node_orient_pred",
        "particle_graph_node_orient_target",
        "particle_graph_node_orient_valid",
    ]


@pytest.mark.parametrize("run", charge_scale_runs(), ids=lambda run: run["name"])
def test_charge_scale_runs_validate_and_write_logits_with_their_trainer(run, tmp_path):
    """Each run's validator is its trainer without training, and its logit
    writer stores only products its network and cached inputs provide."""
    trainer = load(run["trainer"])
    validator = compose_config(run["trainer"], [VALIDATION_MOD], tmp_path / "val")
    assert validator["model"] == trainer["model"]
    assert "train" not in validator and "validation" not in validator
    assert validator["base"]["iterations"] == -1
    assert "epochs" not in validator["base"]
    loader = dict(validator["io"]["loader"])
    reference = dict(trainer["io"]["loader"])
    reference.pop("sampler")
    assert loader == reference
    assert loader["dataset"]["stage"] == "particle_graphs_ancestry"

    writer = compose_config(
        run["trainer"], [VALIDATION_MOD, run["logits"]], tmp_path / "logits"
    )
    heads = trainer["model"]["modules"]["grappa"]["gnn_model"]["node_pred"]
    assert ("orient" in heads) == run["logits"].startswith("grappa_inter_orient_logits")
    cached = set(loader["dataset"]["keys"])
    for key in writer["io"]["writer"]["keys"]:
        assert key.endswith("_pred") or key in cached, key


def test_charge_scale_runs_use_the_trainers_that_trained_them():
    """Every run directory is a cache-reading training stage of the exotics
    pipelines, validated with that stage's trainer (the baseline, trained on
    particle_aggregation, with the ancestry trainer reading the same graphs)."""
    workspace = "/tmp/sbnd-charge-scale"
    trainers = {}
    for name in (
        "full_chain_261120_exotic",
        "grappa_inter_augment_exotic_261204",
        "grappa_inter_cnn_encoder_261214",
        "grappa_inter_gnn_capacity_261216",
        "grappa_inter_cnn_capacity_261221",
    ):
        pipeline = PipelineDefinition.load(
            ROOT / f"pipelines/sbnd/{name}.yaml", workspace_override=workspace
        )
        for stage in pipeline.stages:
            if stage.get("stage") == "train" and "source" in stage:
                trainers[stage["run_dir"]] = stage["config"]

    runs = charge_scale_runs()
    assert len({run["name"] for run in runs}) == len(runs)
    expected = dict(trainers)
    expected[f"{workspace}/train/grappa_inter"] = ANCESTRY_TRAINER
    assert {f"{workspace}/train/{run['dir']}": run["trainer"] for run in runs} == expected


def test_charge_scale_cache_mirrors_the_nominal_validation_cache():
    workspace = "/tmp/sbnd-charge-scale"
    nominal = {
        stage["name"]: stage
        for stage in PipelineDefinition.load(
            ROOT / "pipelines/sbnd/full_chain_261120_exotic.yaml",
            workspace_override=workspace,
        ).stages
    }
    pipeline = PipelineDefinition.load(CHARGE_SCALE_PIPELINE, workspace_override=workspace)
    stages = {stage["name"]: stage for stage in pipeline.stages}
    genie = next(
        stage
        for stage in PipelineDefinition.load(
            ROOT / "pipelines/sbnd/grappa_inter_genie_261205.yaml",
            workspace_override=workspace,
        ).stages
        if stage["name"] == "cache_genie_full_particle_graphs_ancestry"
    )
    nominal_cache = f"{workspace}/cache/validation.spine-cache"
    varied_cache = f"{workspace}/cache/validation_charge_scale.spine-cache"

    for step in ("deghosting", "segmentation", "fragment_graphs", "particle_graphs_ancestry"):
        varied = dict(stages[f"cache_validation_charge_scale_{step}"])
        reference = dict(nominal[f"cache_validation_{step}"])
        for stage, cache in ((varied, varied_cache), (reference, nominal_cache)):
            stage.pop("name")
            stage.pop("depends_on", None)
            assert stage.pop("cache_repository") == cache
            if "output" in stage:
                assert stage.pop("output") == cache
            if "sources" in stage:
                assert stage["sources"]["cache"].pop("source") == cache
            stage.pop("run_dir")
        if step == "particle_graphs_ancestry":
            # The exotics pipeline leaves its GrapPA shower/track snapshots to be
            # set at launch; the cache was built with the ones GENIE pins
            assert varied.pop("module_weight") == genie["module_weight"]
            reference.pop("module_weight")
        if step == "deghosting":
            assert varied.pop("config") == (
                "cache/sbnd/uresnet_deghost/deghosting_261220_exotic_charge_scale.yaml"
            )
            assert reference.pop("config") == (
                "cache/sbnd/uresnet_deghost/deghosting_261120_exotic.yaml"
            )
        assert varied == reference


def test_charge_scale_stages_pair_the_nominal_and_varied_caches():
    workspace = "/tmp/sbnd-charge-scale"
    pipeline = PipelineDefinition.load(CHARGE_SCALE_PIPELINE, workspace_override=workspace)
    stages = {stage["name"]: stage for stage in pipeline.stages}
    caches = {
        "exotics": f"{workspace}/cache/validation.spine-cache",
        "exotics_charge_scale": f"{workspace}/cache/validation_charge_scale.spine-cache",
    }
    expected = [f"cache_validation_charge_scale_{step}" for step in (
        "deghosting", "segmentation", "fragment_graphs", "particle_graphs_ancestry"
    )]
    for run in charge_scale_runs():
        for sample, cache in caches.items():
            depends = (
                ["cache_validation_charge_scale_particle_graphs_ancestry"]
                if sample == "exotics_charge_scale" else None
            )
            validate = stages[f"validate_{run['name']}_{sample}"]
            assert validate["config"] == run["trainer"]
            assert validate["apply_mods"] == [VALIDATION_MOD]
            assert validate["stage"] == "validation"
            assert validate["validation_name"] == sample
            assert validate["source"] == cache
            assert validate["entry_fraction_range"] == [0.0, 0.5]
            assert validate["run_dir"] == f"{workspace}/train/{run['dir']}"
            assert validate.get("depends_on") == depends

            logits = stages[f"evaluate_logits_{run['name']}_{sample}"]
            assert logits["config"] == run["trainer"]
            assert logits["apply_mods"] == [VALIDATION_MOD, run["logits"]]
            assert logits.get("stage", "inference") == "inference"
            assert logits["source"] == cache
            assert logits["entry_fraction_range"] == [0.5, 1.0]
            assert logits["weight_path"] == (
                f"{workspace}/train/{run['dir']}/weights/snapshot-best.ckpt"
            )
            assert logits["output"] == (
                f"{workspace}/metrics/grappa_inter_logits/{sample}/{run['name']}.h5"
            )
            assert logits.get("depends_on") == depends
            expected += [validate["name"], logits["name"]]
    assert sorted(stages) == sorted(expected)


CNN_OPTIONS = {
    "enc_f128": {"node_encoder": {"feature_size": 128}, "gnn_model": {"node_feats": 128}},
    "enc_d6": {"node_encoder": {"depth": 6}},
    "enc_w48": {"node_encoder": {"filters": 48}},
    "enc_r3": {"node_encoder": {"reps": 3}},
}


@pytest.mark.parametrize("option", CNN_OPTIONS)
def test_cnn_capacity_trainers_change_only_the_node_encoder(option):
    """Each option is the reco hybrid trainer with one encoder setting changed."""
    base = load(GEOE_TRAINERS["reco"])
    larger = load(f"train/sbnd/grappa_inter/train_reco_261221_cnn_geoe_{option}.yaml")
    base.pop("__meta__", None)
    larger.pop("__meta__", None)
    grappa = larger["model"]["modules"]["grappa"]
    reference = base["model"]["modules"]["grappa"]
    for block, changes in CNN_OPTIONS[option].items():
        for key, value in changes.items():
            assert grappa[block][key] == value != reference[block][key]
            grappa[block][key] = reference[block][key]
    assert larger == base


def test_cnn_capacity_family_stages():
    workspace = "/tmp/sbnd-cnn-capacity"
    pipeline = PipelineDefinition.load(
        ROOT / "pipelines/sbnd/grappa_inter_cnn_capacity_261221.yaml",
        workspace_override=workspace,
    )
    stages = {stage["name"]: stage for stage in pipeline.stages}
    expected = []
    for option in CNN_OPTIONS:
        name = f"train_grappa_inter_{option}_cnn_geoe_reco_lattice"
        expected.append(name)
        train = stages[name]
        assert train["config"] == (
            f"train/sbnd/grappa_inter/train_reco_261221_cnn_geoe_{option}.yaml"
        )
        assert train["stage"] == "train"
        assert train["apply_mods"] == [NOE_LATTICE_MOD]
        assert train["expandable_segments"] is True
        assert "set" not in train and "warm_start" not in train
        assert train["source"] == f"{workspace}/cache/train.spine-cache"
        assert train["val_source"] == f"{workspace}/cache/validation.spine-cache"
        assert train["val_entry_fraction_range"] == [0.0, 0.5]
        assert train["run_dir"] == f"{workspace}/train/{name[len('train_'):]}"
        assert train["profile"] == "anl_polaris_capacity_full"
    combined = "train_grappa_inter_enc_d6_gnn_mp5_cnn_geoe_reco_lattice"
    train = stages[combined]
    assert train["config"] == (
        "train/sbnd/grappa_inter/train_reco_261226_cnn_geoe_enc_d6_gnn_mp5.yaml"
    )
    assert train["stage"] == "train"
    assert train["apply_mods"] == [NOE_LATTICE_MOD]
    assert train["expandable_segments"] is True
    assert "set" not in train and "warm_start" not in train
    assert train["source"] == f"{workspace}/cache/train.spine-cache"
    assert train["val_source"] == f"{workspace}/cache/validation.spine-cache"
    assert train["val_entry_fraction_range"] == [0.0, 0.5]
    assert train["run_dir"] == f"{workspace}/train/{combined[len('train_'):]}"
    assert train["profile"] == "anl_polaris_capacity_full"
    expected.append(combined)
    assert sorted(stages) == sorted(expected)


def test_depth6_mp5_trainer_combines_the_two_capacity_changes():
    """The combined trainer is the depth-6 trainer with five message-passing
    rounds, and equally the five-round trainer with the depth-6 encoder."""
    combined = load(
        "train/sbnd/grappa_inter/train_reco_261226_cnn_geoe_enc_d6_gnn_mp5.yaml"
    )
    combined.pop("__meta__", None)
    for path, block, key, value in (
        ("train/sbnd/grappa_inter/train_reco_261221_cnn_geoe_enc_d6.yaml",
         "gnn_model", "num_mp", 5),
        ("train/sbnd/grappa_inter/train_reco_261216_cnn_geoe_gnn_mp5.yaml",
         "node_encoder", "depth", 6),
    ):
        single = load(path)
        single.pop("__meta__", None)
        grappa = single["model"]["modules"]["grappa"]
        # num_mp is unset (the GNN default, three rounds) in the depth-6 trainer
        assert grappa[block].get(key) != value
        grappa[block][key] = value
        assert combined == single


GENIE_PIPELINE = ROOT / "pipelines/sbnd/grappa_inter_genie_261205.yaml"


def genie_collections():
    import yaml

    return yaml.safe_load(GENIE_PIPELINE.read_text())["collections"]


def test_genie_model_runs_are_the_charge_scale_runs_beyond_the_baseline_network():
    """GENIE scores every run the charge-scale pipeline scores: the baseline
    network through `runs`, every other network through `model_runs`."""
    collections = genie_collections()
    baseline = {run["name"]: run["dir"] for run in collections["runs"]}
    charge_scale = {run["name"]: run for run in charge_scale_runs()}
    assert set(baseline) <= set(charge_scale)
    for name, run_dir in baseline.items():
        assert charge_scale[name]["dir"] == run_dir
    assert collections["model_runs"] == [
        run for run in charge_scale_runs() if run["name"] not in baseline
    ]


def test_genie_model_runs_validate_and_write_logits_with_their_trainer():
    workspace = "/tmp/sbnd-genie"
    stages = {
        stage["name"]: stage
        for stage in PipelineDefinition.load(
            GENIE_PIPELINE, workspace_override=workspace
        ).stages
    }
    model_runs = genie_collections()["model_runs"]
    assert len(model_runs) == 18
    for run in model_runs:
        # No exotics logits (the charge-scale pipeline writes them) and no
        # full chain (its export builds the baseline interaction GrapPA)
        assert f"evaluate_logits_{run['name']}_exotics" not in stages
        assert not [name for name in stages if name.startswith(
            (f"export_full_chain_{run['name']}", f"evaluate_full_chain_{run['name']}_")
        )]
        for sample in ("genie_full", "genie_kaon"):
            cache = f"{workspace}/cache/{sample}.spine-cache"
            depends = [f"cache_{sample}_particle_graphs_ancestry"]
            validate = stages[f"validate_{run['name']}_{sample}"]
            assert validate["config"] == run["trainer"]
            assert validate["apply_mods"] == [VALIDATION_MOD]
            assert validate["stage"] == "validation"
            assert validate["validation_name"] == sample
            assert validate["source"] == cache
            assert validate["entry_fraction_range"] == [0.0, 0.5]
            assert validate["run_dir"] == f"{workspace}/train/{run['dir']}"
            assert validate["depends_on"] == depends

            logits = stages[f"evaluate_logits_{run['name']}_{sample}"]
            assert logits["config"] == run["trainer"]
            assert logits["apply_mods"] == [VALIDATION_MOD, run["logits"]]
            assert logits["source"] == cache
            assert logits["entry_fraction_range"] == [0.5, 1.0]
            assert logits["weight_path"] == (
                f"{workspace}/train/{run['dir']}/weights/snapshot-best.ckpt"
            )
            out = f"{workspace}/metrics/grappa_inter_logits/{sample}/{run['name']}"
            assert logits["output"] == f"{out}.h5"
            assert logits["run_dir"] == out
            assert logits["depends_on"] == depends
            assert logits["profile"] == "anl_polaris_capacity"
