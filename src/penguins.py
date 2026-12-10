"""Palmer Penguins and train-only binary attribute scaling."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier

NUMERIC = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
SHORT = ["Длина клюва", "Глубина клюва", "Ласт", "Масса"]
UNITS = ["мм", "мм", "мм", "г"]
CATEGORICAL = "sex"
FEATURES = NUMERIC + [CATEGORICAL]
CLASSES = ("Adelie", "Chinstrap", "Gentoo")
STRATEGIES = ("quantile", "equal_width", "entropy")
DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "penguins.csv"


def load_data():
    raw = pd.read_csv(DATA_PATH).rename_axis("object_id")
    return raw, pd.Categorical(raw["species"], categories=CLASSES).codes.astype(np.int64)


def fmt(value):
    return f"{value:.5g}"


@dataclass
class Scaling:
    strategy: str
    medians: list[float]
    cuts: list[list[float]]

    @classmethod
    def fit(cls, raw, target, strategy):
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy: {strategy}")
        medians, cuts = [], []
        for feature in NUMERIC:
            observed = raw[feature].notna().to_numpy()
            values = raw.loc[observed, feature].to_numpy(dtype=float)
            medians.append(float(np.median(values)))
            if strategy == "quantile":
                limits = np.quantile(values, [1 / 3, 2 / 3])
            elif strategy == "equal_width":
                limits = np.linspace(values.min(), values.max(), 4)[1:-1]
            else:
                tree = DecisionTreeClassifier(criterion="entropy", max_leaf_nodes=3,
                                              min_samples_leaf=0.1, random_state=0)
                tree.fit(values.reshape(-1, 1), target[observed])
                limits = tree.tree_.threshold[tree.tree_.feature == 0]
            cuts.append(np.unique(limits).tolist())
        return cls(strategy, medians, cuts)

    def metadata(self):
        rows = []
        for i, (name, limits) in enumerate(zip(NUMERIC, self.cuts)):
            edges = [-np.inf, *limits, np.inf]
            for j, (left, right) in enumerate(zip(edges[:-1], edges[1:])):
                if np.isneginf(left):
                    condition = f"≤ {fmt(right)}"
                elif np.isposinf(right):
                    condition = f"> {fmt(left)}"
                else:
                    condition = f"({fmt(left)}, {fmt(right)}]"
                rows.append({"attribute": f"{name}_bin{j+1}", "feature": name,
                             "label": f"{SHORT[i]} {condition} {UNITS[i]}",
                             "lower": None if np.isneginf(left) else left,
                             "upper": None if np.isposinf(right) else right,
                             "median_imputation": self.medians[i]})
        for name, label in [("female", "Пол = female"), ("male", "Пол = male"),
                            ("unknown", "Пол неизвестен")]:
            rows.append({"attribute": f"sex_{name}", "feature": "sex", "label": label})
        rows.append({"attribute": "morphometrics_missing", "feature": "missing",
                     "label": "Пропуск в измерениях"})
        return pd.DataFrame(rows)

    def transform(self, raw):
        binary = {}
        for name, limits, median in zip(NUMERIC, self.cuts, self.medians):
            bins = np.searchsorted(limits, raw[name].fillna(median).to_numpy(), side="left")
            for j in range(len(limits) + 1):
                binary[f"{name}_bin{j+1}"] = bins == j
        sex = raw["sex"].fillna("unknown").where(raw["sex"].isin(["female", "male"]), "unknown")
        for value in ("female", "male", "unknown"):
            binary[f"sex_{value}"] = sex.eq(value)
        binary["morphometrics_missing"] = raw[NUMERIC].isna().any(axis=1)
        return pd.DataFrame(binary, index=raw.index)
