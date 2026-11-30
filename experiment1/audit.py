"""Independent judge calibration on labeled positive and negative audit cases."""
import math

from .core import probability


def audit(rows):
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Supply nonempty, unique audit IDs")
    positive = negative = tp = tn = fp = fn = 0
    brier = 0.0
    bins = {str(i): [] for i in range(5)}
    pairs = []
    for row in rows:
        p = probability(row["validity"])
        label = row["valid_label"]
        if type(label) is not int or label not in (0, 1):
            raise ValueError("valid_label must be independently verified 0 or 1")
        if not row.get("label_source"):
            raise ValueError("Record independent label provenance")
        positive += label
        negative += 1 - label
        tp += int(p >= .5 and label == 1)
        tn += int(p < .5 and label == 0)
        fp += int(p >= .5 and label == 0)
        fn += int(p < .5 and label == 1)
        brier += (p - label)**2
        bins[str(min(4, int(p * 5)))].append((p, label))
        if "learnability" in row and "observed_dev_gain" in row:
            pairs.append((probability(row["learnability"]), float(row["observed_dev_gain"])))
    correlation = None
    if len(pairs) > 1:
        mx, my = (sum(p[i] for p in pairs) / len(pairs) for i in (0, 1))
        denominator = math.sqrt(sum((x-mx)**2 for x, _ in pairs) * sum((y-my)**2 for _, y in pairs))
        if denominator:
            correlation = sum((x-mx)*(y-my) for x, y in pairs) / denominator
    return {"count": len(rows), "positive": positive, "negative": negative,
            "agreement_at_0.5": (tp+tn)/len(rows), "brier": brier/len(rows),
            "false_positive_rate": fp/negative if negative else None,
            "false_negative_rate": fn/positive if positive else None,
            "reliability_bins": {key: {"count": len(values),
                "predicted_mean": sum(p for p, _ in values)/len(values),
                "observed_mean": sum(y for _, y in values)/len(values)} for key, values in bins.items() if values},
            "learnability_dev_gain_pearson": correlation,
            "utility_pair_count": len(pairs),
            "utility_caveat": "Only supply gain from independently measured paired, budget-matched development updates. This correlation does not establish causal per-example utility."}
