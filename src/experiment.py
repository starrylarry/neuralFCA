"""Reproduce the Neural FCA experiment and save the complete analysis."""

import argparse
from dataclasses import asdict, dataclass, replace
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, log_loss, precision_recall_fscore_support, roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits

from .lattice import K, Lattice, bitset, extent_on, induced_edges, measures, select_concepts
from .network import ConceptNetwork, predict_checkpoint
from .penguins import CLASSES, FEATURES, NUMERIC, Scaling, load_data

SEEDS = (35, 57, 91)
REF = SEEDS[0]


@dataclass(frozen=True)
class Config:
    name: str = "reference"
    scaling: str = "quantile"
    criterion: str = "f1"
    activation: str = "sigmoid"
    init: str = "semantic"
    readout: str = "maximal"
    budget: int = 20


DEFAULT = Config()
GRID = (
    DEFAULT,
    replace(DEFAULT, name="equal_width", scaling="equal_width"),
    replace(DEFAULT, name="entropy", scaling="entropy"),
    replace(DEFAULT, name="purity", criterion="purity"),
    replace(DEFAULT, name="mixed", criterion="mixed"),
    replace(DEFAULT, name="relu", activation="relu"),
    replace(DEFAULT, name="gelu", activation="gelu"),
    replace(DEFAULT, name="random_init", init="random"),
    replace(DEFAULT, name="all_readout", readout="all"),
    replace(DEFAULT, name="n04", budget=4),
    replace(DEFAULT, name="n10", budget=10),
    replace(DEFAULT, name="n30", budget=30),
    replace(DEFAULT, name="entropy_readout", scaling="entropy", activation="gelu", readout="all"),
)


def dump(path, values):
    path.write_text(json.dumps(values, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def split_indices(y, seed):
    outer, test = train_test_split(np.arange(len(y)), test_size=0.25, stratify=y, random_state=seed)
    inner, validation = train_test_split(outer, test_size=0.25, stratify=y[outer], random_state=seed + 100)
    return tuple(np.sort(p) for p in (outer, test, inner, validation))


def scores(y, probability):
    pred = probability.argmax(axis=1)
    return {
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_auc_ovr": float(roc_auc_score(y, probability, multi_class="ovr", average="macro")),
        "log_loss": float(log_loss(y, probability, labels=range(len(CLASSES)))),
    }


def raw_preprocessing():
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ("sex", make_pipeline(SimpleImputer(strategy="constant", fill_value="unknown"),
                              OneHotEncoder(handle_unknown="ignore", sparse_output=False)), ["sex"]),
    ], verbose_feature_names_out=False)


def fit_baselines(raw_train, y):
    estimators = {
        "kNN-5": KNeighborsClassifier(n_neighbors=5),
        "Logistic": LogisticRegression(max_iter=1000),
        "Decision tree": DecisionTreeClassifier(max_depth=4, random_state=35),
        "Random forest": RandomForestClassifier(n_estimators=150, random_state=35, n_jobs=1),
    }
    models = {name: make_pipeline(raw_preprocessing(), model).fit(raw_train[FEATURES], y)
              for name, model in estimators.items()}
    numeric_only = ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
    ])
    models["Gaussian NB (numeric)"] = make_pipeline(numeric_only, GaussianNB()).fit(raw_train[FEATURES], y)
    return models


def build_context(raw, y, train, other, strategy):
    scaling = Scaling.fit(raw.iloc[train], y[train], strategy)
    tr, te = scaling.transform(raw.iloc[train]), scaling.transform(raw.iloc[other])
    lattice = Lattice.from_context(tr.to_numpy())
    return scaling, tr, te, lattice, lattice.diagram()


def fit_concepts(context, y, setup, seed, validation=None):
    _, tr, _, lattice, diagram = context
    concepts = select_concepts(diagram, y, setup.budget, setup.criterion)
    x = tr.to_numpy()
    model = ConceptNetwork(x, y, concepts, setup.activation, setup.init, setup.readout, seed)
    started = perf_counter()
    curve = model.fit(x, y, validation=validation)
    elapsed = perf_counter() - started
    return model, curve, elapsed, {
        "attributes": len(lattice.columns), "lattice_count": len(lattice.concepts), "diagram_count": len(diagram),
        "concept_count": len(concepts), "levels": json.dumps(np.bincount(model.levels)[1:].tolist()),
        "parameters": model.parameters,
        "train_coverage": float(np.column_stack([extent_on(x, c) for c in concepts]).any(axis=1).mean()),
        "mean_intent_size": float(np.mean([len(c.intent) for c in concepts])),
    }


def per_class(y, p, model, seed):
    precision, recall, f1, n = precision_recall_fscore_support(
        y, p.argmax(axis=1), labels=range(len(CLASSES)), zero_division=0)
    return [{"model": model, "seed": seed, "class": name, "precision": precision[i], "recall": recall[i],
             "f1": f1[i], "test_n": n[i]} for i, name in enumerate(CLASSES)]


def interpret(raw_test, x, y, scaling, network, baselines):
    features = scaling.metadata().label.tolist()
    labels = features + [f"C{i+1}" for i in range(len(network.concepts))] + list(CLASSES)
    activity, _, logits = network.forward(x)
    probabilities = network.proba(x)
    ranking = logits.argsort(axis=1)
    prediction = ranking[:, -1]
    margins = logits[np.arange(len(y)), prediction] - logits[np.arange(len(y)), ranking[:, -2]]
    edges = network.edge_table()
    examples = []
    for expected in (0, 1):
        pool = np.flatnonzero((prediction == expected) & (y == expected))
        if not len(pool):
            pool = np.flatnonzero(y == expected)
        selected = pool[np.argmin(np.abs(margins[pool] - np.median(margins[pool])))]
        predicted, alternate = int(prediction[selected]), int(ranking[selected, -2])
        hidden = activity[selected, network.n_inputs:]
        margin_weights = network.output_weight[:, predicted] - network.output_weight[:, alternate]
        winner = int(np.argmax(hidden * margin_weights))
        contrast = network.n_inputs + winner
        trace = []
        while contrast >= network.n_inputs:
            incoming = [e for e in edges if e["destination"] == contrast]
            predecessor = max(incoming, key=lambda e: abs(e["trained"] * activity[selected, e["source"]]))
            source = predecessor["source"]
            trace.append({"source": labels[source], "destination": labels[contrast],
                          "source_activation": float(activity[selected, source]),
                          "weight": float(predecessor["trained"]),
                          "product": float(activity[selected, source] * predecessor["trained"])})
            contrast = source
        trace.reverse()
        altered = x[selected:selected + 1].copy()
        altered[0, contrast] = ~altered[0, contrast]
        treepipe = baselines["Decision tree"]
        raw = raw_test.iloc[[selected]][FEATURES]
        tree_x = treepipe[0].transform(raw)
        tree = treepipe[1]
        decision = [{"feature": str(treepipe[0].get_feature_names_out()[tree.tree_.feature[i]]),
                     "value": float(tree_x[0, tree.tree_.feature[i]]),
                     "threshold": float(tree.tree_.threshold[i]),
                     "branch": "≤" if tree_x[0, tree.tree_.feature[i]] <= tree.tree_.threshold[i] else ">"}
                    for i in tree.decision_path(tree_x).indices if tree.tree_.feature[i] >= 0]
        linear = baselines["Logistic"]
        linear_x = linear[0].transform(raw)[0]
        linear_contributions = (linear[1].coef_[predicted] - linear[1].coef_[alternate]) * linear_x
        top_inputs = np.argsort(-abs(linear_contributions))[:3]
        concept = network.concepts[winner]
        examples.append({
            "object_id": int(raw.index[0]), "true": CLASSES[y[selected]], "predicted": CLASSES[predicted],
            "runner_up": CLASSES[alternate], "model_probability": float(probabilities[selected, predicted]),
            "competitor_margin": float(margins[selected]), "node": labels[network.n_inputs + winner],
            "intent": " ∨ ".join(features[a] for a in concept.intent), "end_activation": float(hidden[winner]),
            "margin_weight": float(margin_weights[winner]),
            "node_contribution": float((hidden * margin_weights)[winner]), "path": trace,
            "all_contributions": [{"node": labels[network.n_inputs + i], "value": float(val)}
                                  for i, val in enumerate(hidden * margin_weights)],
            "bias_difference": float(network.output_bias[predicted] - network.output_bias[alternate]),
            "toggled_input": labels[contrast],
            "probability_when_toggled": float(network.proba(altered)[0, predicted]),
            "tree_path": decision,
            "logistic_components": [{"feature": str(linear[0].get_feature_names_out()[i]),
                                     "value": float(linear_contributions[i])} for i in top_inputs],
        })
    return examples


def save_reference(out, y, train, test, context, model, probability, examples):
    scaling, tr, te, lattice, diagram = context
    tr.to_csv(out / "context_train.csv")
    te.to_csv(out / "context_test.csv")
    scaling.metadata().to_csv(out / "scaling.csv", index=False)
    features = scaling.metadata().label.tolist()
    dump(out / "scaler.json", asdict(scaling))
    model.save(out / "neuralFCA_seed35.npz")
    np.testing.assert_allclose(predict_checkpoint(out / "neuralFCA_seed35.npz", te.to_numpy()), probability)
    pd.DataFrame(probability, columns=CLASSES, index=te.index).assign(
        true=[CLASSES[j] for j in y[test]], prediction=[CLASSES[j] for j in probability.argmax(1)]
    ).to_csv(out / "predictions_seed35.csv")

    cls = [bitset(y[train] == i) for i in range(len(CLASSES))]

    def intent(concept):
        return " ∨ ".join(features[j] for j in concept.intent) or "∅"

    train_bits = tr.to_numpy()
    test_bits = te.to_numpy()
    hidden, _, _ = model.forward(test_bits)
    nodes = []
    for i, c in enumerate(model.concepts):
        precision, recall, f1 = measures(c, cls)
        dominant = int(precision.argmax())
        test_mask = extent_on(test_bits, c)
        train_mask = extent_on(train_bits, c)
        nodes.append({
            "node": f"C{i+1}", "level": model.levels[i], "intent": intent(c), "intent_size": len(c.intent),
            "train_n": c.count, "train_support": c.count / len(train),
            "test_n": int(test_mask.sum()), "test_support": float(test_mask.mean()),
            "top_class": CLASSES[dominant], "purity": precision[dominant], "recall": recall[dominant],
            "class_f1": f1[dominant], "extent_members_train": json.dumps(train[train_mask].tolist()),
            "test_purity_for_train_top": float((y[test][test_mask] == dominant).mean()) if test_mask.any() else None,
            "mean_test_activation": float(hidden[:, model.n_inputs + i].mean()),
            **{f"p_train_{name}": float(precision[j]) for j, name in enumerate(CLASSES)},
            **{f"weight_{name}": float(model.output_weight[i, j]) for j, name in enumerate(CLASSES)},
            **{f"init_{name}": float(model.output_initial[i, j]) for j, name in enumerate(CLASSES)},
        })
    labels = features + [r["node"] for r in nodes] + list(CLASSES)
    graph_nodes = ([{"label": label, "type": "attribute"} for label in features] +
                   [{"label": n["node"], "type": "concept", "level": n["level"], "intent": n["intent"]}
                    for n in nodes] + [{"label": label, "type": "class"} for label in CLASSES])
    edge_rows = model.edge_table()
    for e in edge_rows:
        e["from_label"], e["to_label"] = labels[e["source"]], labels[e["destination"]]
        if e["kind"] == "readout":
            i = e["source"] - model.n_inputs
            j = e["destination"] - model.n_inputs - len(nodes)
            e["conditional"] = nodes[i][f"p_train_{CLASSES[j]}"]
    pd.DataFrame(nodes).to_csv(out / "selected_concepts.csv", index=False)
    pd.DataFrame(edge_rows).to_csv(out / "network_edges.csv", index=False)
    pd.DataFrame([{"node": i, "intent": intent(c), "intent_size": len(c.intent),
                   "support_n": c.count} for i, c in enumerate(lattice.concepts)]).to_csv(
        out / "lattice_concepts.csv", index=False)
    pd.DataFrame(lattice.covers(), columns=["specific", "general"]).to_csv(
        out / "lattice_covers.csv", index=False)
    pd.DataFrame(induced_edges(diagram), columns=["specific", "general"]).to_csv(
        out / "diagram_covers.csv", index=False)
    pd.DataFrame([{"node": i, "intent": intent(c), "intent_size": len(c.intent),
                   "support_n": c.count} for i, c in enumerate(diagram)]).to_csv(out / "diagram.csv", index=False)
    dump(out / "network.json", {"nodes": graph_nodes, "edges": edge_rows})
    dump(out / "examples.json", examples)


@threadpool_limits.wrap(limits=1)
def run(outputs="outputs"):
    out = Path(outputs)
    out.mkdir(parents=True, exist_ok=True)
    raw, y = load_data()
    tuning, metrics, comparisons, details, splits = [], [], [], [], []
    learning, chosen = [], []
    for seed in SEEDS:
        train, test, inner, val = split_indices(y, seed)
        for group, rows in (("train", train), ("test", test), ("inner_train", inner), ("validation", val)):
            splits.extend({"seed": seed, "part": group, "object_id": int(i)} for i in rows)
        board = {method: build_context(raw, y, inner, val, method)
                 for method in dict.fromkeys(c.scaling for c in GRID)}
        result_for_seed = []
        for config in GRID:
            context = board[config.scaling]
            xv, yv = context[2].to_numpy(), y[val]
            model, curve, elapsed, shape = fit_concepts(context, y[inner], config, seed, (xv, yv))
            p = model.proba(xv)
            row = {"seed": seed, **asdict(config), **shape, **scores(yv, p), "fit_seconds": elapsed}
            result_for_seed.append(row)
            learning.extend({"seed": seed, "name": config.name, **r} for r in curve)
        tuning.extend(result_for_seed)
        winning = min(result_for_seed, key=lambda r: (-r["macro_f1"], r["log_loss"], r["parameters"], r["name"]))
        config = next(c for c in GRID if c.name == winning["name"])
        chosen.append({"seed": seed, "name": config.name, "validation_macro_f1": winning["macro_f1"]})
        board = {method: build_context(raw, y, train, test, method)
                 for method in dict.fromkeys(c.scaling for c in (DEFAULT, config))}
        default_context = board[DEFAULT.scaling]
        context = board[config.scaling]
        base_models = fit_baselines(raw.iloc[train], y[train])
        probs = {name: model.predict_proba(raw.iloc[test][FEATURES]) for name, model in base_models.items()}
        probs["Logistic (binary)"] = LogisticRegression(max_iter=1000).fit(
            default_context[1], y[train]).predict_proba(default_context[2])
        output_models = {}
        for label, setup in (("Neural FCA", DEFAULT), ("Neural FCA (tuned)", config)):
            ctx = board[setup.scaling]
            if label.endswith("(tuned)") and setup == DEFAULT:
                model, elapsed, shape = output_models["Neural FCA"]
            else:
                model, _, elapsed, shape = fit_concepts(ctx, y[train], setup, seed)
            probs[label] = model.proba(ctx[2].to_numpy())
            output_models[label] = (model, elapsed, shape)
            comparisons.append({"seed": seed, "model": label, "config": setup.name, **shape,
                                "fit_seconds": elapsed,
                                "test_coverage": float(np.column_stack(
                                    [extent_on(ctx[2].to_numpy(), c) for c in model.concepts]).any(axis=1).mean())})
        for label, p in probs.items():
            metrics.append({"seed": seed, "model": label, **scores(y[test], p)})
            details.extend(per_class(y[test], p, label, seed))
        if seed == REF:
            primary = "Neural FCA (tuned)"
            model, elapsed, shape = output_models[primary]
            p = probs[primary]
            examples = interpret(raw.iloc[test], context[2].to_numpy(), y[test], context[0], model, base_models)
            save_reference(out, y, train, test, context, model, p, examples)
            dump(out / "reference.json", {"seed": seed, "n_train": len(train), "n_test": len(test),
                                         "n_inner": len(inner), "n_validation": len(val),
                                         "chosen": asdict(config), **shape, **scores(y[test], p)})
            mat = confusion_matrix(y[test], p.argmax(1))
            pd.DataFrame(mat, columns=CLASSES, index=CLASSES).to_csv(out / "confusion_seed35.csv")
    tables = {"ablation_validation": pd.DataFrame(tuning), "metrics_test": pd.DataFrame(metrics),
              "test_per_class": pd.DataFrame(details), "train_curves": pd.DataFrame(learning),
              "picked_configs": pd.DataFrame(chosen), "splits": pd.DataFrame(splits),
              "model_sizes": pd.DataFrame(comparisons)}
    tables["mean_test"] = (tables["metrics_test"].groupby("model")[["macro_f1", "accuracy", "macro_auc_ovr"]]
                           .agg(["mean", "std"]).sort_values(("macro_f1", "mean"), ascending=False))
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=name == "mean_test")
    return tables


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    tables = run(args.out)
    from .visuals import render_figures
    render_figures(args.out)
    print(tables["mean_test"].round(4).to_string())


if __name__ == "__main__":
    main()
