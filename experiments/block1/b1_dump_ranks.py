"""
b1_dump_ranks.py -- per-triple test ranks for a block-1 run whose model is in b1_models.REGISTRY.

experiments/dump_test_ranks.py (v1.0.0) rebuilds the model through train_and_eval.get_model and the
hyperparameters of src/models_params.json, so it cannot rebuild a block-1 model. This wrapper runs that same
v1 script, unchanged, after applying the substitutions train_b1.py applies in training:
  - train_and_eval.models_params_path -> the run's own b1_hparams.json;
  - train_and_eval.get_model           -> registry-aware (v1 names fall through to the original);
  - drug_eval.get_dataset_for_drug_eval -> also hands the training triples to b1_models (X3 degrees).
Everything else (split rebuild, candidate pools, filtered ranking, output format, the MRR check against
the run's metrics) is the v1 code. Only runs on the E1 split (no --split_file).

Usage (from the repository root, PYTHONHASHSEED=0): the arguments of experiments/dump_test_ranks.py, e.g.
    python experiments/block1/b1_dump_ranks.py --model_folder <run dir> --tsv <graph> --task DTI --run all
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "experiments"))

if os.environ.get("PYTHONHASHSEED") != "0":
    raise SystemExit("[b1_dump] PYTHONHASHSEED=0 is required (entity ids must match training)")


def main():
    argv = sys.argv[1:]
    if "--model_folder" not in argv:
        raise SystemExit("[b1_dump] --model_folder is required")
    folder = argv[argv.index("--model_folder") + 1]
    hparams = os.path.join(folder, "b1_hparams.json")
    if not os.path.exists(hparams):
        raise SystemExit(f"[b1_dump] {hparams} not found: not a train_b1.py run folder")
    params = [f for f in os.listdir(folder) if f.endswith("_params.json") and f != "b1_hparams.json"]
    with open(os.path.join(folder, params[0]), encoding="utf-8") as f:
        record = json.load(f)
    if record.get("split_file"):
        raise SystemExit("[b1_dump] run trained on its own split (--split_file): the v1 tool rebuilds the E1 split")

    import b1_models
    import train_and_eval as tae
    import drug_eval
    tae.models_params_path = hparams
    v1_get_model = tae.get_model

    def get_model(model_name, task, in_channels_dict, num_nodes_per_type, num_entities, num_relations,
                  config_name="pathogen31-128"):
        if model_name not in b1_models.REGISTRY:
            return v1_get_model(model_name, task, in_channels_dict, num_nodes_per_type, num_entities,
                                num_relations, config_name=config_name)
        with open(tae.models_params_path, encoding="utf-8") as fh:
            p = json.load(fh)[config_name][model_name]
        model = b1_models.REGISTRY[model_name].build(p, in_channels_dict, num_nodes_per_type, num_entities,
                                                     num_relations, tae.device)
        return model, p['learning_rate'], p['regularization'], p['grad_norm'], p['weight_decay'], p['scheduler_gamma']

    tae.get_model = get_model
    v1_ds = drug_eval.get_dataset_for_drug_eval

    def get_dataset_for_drug_eval(*a, **k):
        out = v1_ds(*a, **k)
        b1_models.set_train_triplets(out[4])
        return out

    drug_eval.get_dataset_for_drug_eval = get_dataset_for_drug_eval
    if record.get("deterministic"):
        from src.deterministic_ops import configure
        configure()

    import dump_test_ranks
    sys.argv = ["dump_test_ranks.py"] + argv
    dump_test_ranks.main()


if __name__ == "__main__":
    main()
