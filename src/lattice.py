"""The disjunctive concept lattice of a binary context."""

from dataclasses import dataclass

import numpy as np

K = 2
MIN_SUPPORT = 0.06
MAX_SUPPORT = 0.90


def bitset(column):
    packed = np.packbits(column, bitorder="little")
    return int.from_bytes(packed.tobytes(), "little")


@dataclass(frozen=True)
class Concept:
    extent: int
    intent: tuple[int, ...]

    @property
    def count(self):
        return self.extent.bit_count()


@dataclass
class Lattice:
    columns: list[int]
    concepts: list[Concept]
    object_count: int

    @classmethod
    def from_context(cls, context):
        columns = [bitset(column) for column in context.T]
        extents = {0}
        for column in columns:
            extents |= {value | column for value in extents}
        concepts = [
            Concept(a, tuple(i for i, col in enumerate(columns) if col & a == col))
            for a in extents
        ]
        concepts.sort(key=lambda c: (len(c.intent), c.intent))
        return cls(columns, concepts, len(context))

    def diagram(self, k=K):
        return [c for c in self.concepts if len(c.intent) <= k]

    def covers(self):
        """For each lower extent, its minimal proper one-generator extensions."""
        by_extent = {c.extent: i for i, c in enumerate(self.concepts)}
        for src, c in enumerate(self.concepts):
            strict = {(c.extent | column) for column in self.columns if column & c.extent != column}
            minimal = []
            for upper in sorted(strict, key=lambda a: (a.bit_count(), a)):
                if not any(prev & upper == prev for prev in minimal):
                    minimal.append(upper)
                    yield src, by_extent[upper]


def induced_edges(concepts):
    values = [set(c.intent) for c in concepts]
    return [(i, j) for i, a in enumerate(values) for j, b in enumerate(values)
            if a < b and not any(a < mid < b for mid in values)]


def measures(concept, class_bits):
    intersections = np.array([(concept.extent & cls).bit_count() for cls in class_bits], dtype=float)
    precision = intersections / concept.count
    class_counts = np.array([cls.bit_count() for cls in class_bits])
    recall = intersections / class_counts
    f1 = 2 * intersections / (concept.count + class_counts)
    return precision, recall, f1


def select_concepts(diagram, y, budget, criterion):
    classes = [bitset(y == i) for i in range(len(np.unique(y)))]
    eligible = [c for c in diagram if c.intent and
                MIN_SUPPORT <= c.count / len(y) <= MAX_SUPPORT]
    if not eligible:
        raise ValueError("The support bounds leave no usable concepts")
    if not 1 <= budget <= 30:
        raise ValueError("The number of selected concepts must be between 1 and 30")
    scores = []
    for c in eligible:
        precision, recall, f1 = measures(c, classes)
        scores.append({"f1": f1, "purity": precision, "mixed": 0.5 * (precision + recall)}[criterion])
    chosen, used = [], set()
    covered = [0] * len(classes)
    class_order = sorted(range(len(classes)), key=lambda cls: (classes[cls].bit_count(), cls))
    for step in range(min(budget, len(eligible))):
        cls = class_order[step % len(classes)]

        def rank(i):
            c = eligible[i]
            positive = c.extent & classes[cls]
            novelty = (positive & ~covered[cls]).bit_count() / max(1, positive.bit_count())
            return (-scores[i][cls] * (0.65 + 0.35 * novelty), len(c.intent), -c.count, c.intent)

        index = min((i for i in range(len(eligible)) if i not in used), key=rank)
        covered[cls] |= eligible[index].extent & classes[cls]
        used.add(index)
        chosen.append(eligible[index])
    return chosen


def extent_on(context, concept):
    return context[:, concept.intent].any(axis=1)
