"""Independent procedural reference distribution and CPU-only workflow fixture."""
import json
import random

from .core import GENERATOR_PROMPT, example, verify


def reference_data(count, seed=1729):
    if count < 20:
        raise ValueError("Use at least 20 reference examples")
    rng = random.Random(seed)
    rows, seen = [], set()
    symbols = ["+", "-", "*", "/", "mixed"]
    while len(rows) < count:
        symbol = symbols[len(rows) % len(symbols)]
        a, b, c = (rng.randint(1, 99) for _ in range(3))
        expression = f"({a} + {b}) * {c}" if symbol == "mixed" else f"({a} {symbol} {b}) {symbol} {c}"
        answer = verify(expression)[0]
        item = example({"expression": expression, "answer": answer})
        if item["id"] in seen:
            continue
        seen.add(item["id"])
        rows.append({"expression": expression, "answer": answer,
                     "source": "procedural_reference_v1 (constructed arithmetic; not human real data)"})
    return rows


class FixtureModel:
    """Infrastructure fixture with no learned parameters or claimed model quality."""
    def generate(self, question, *, seed, samples=1, **kwargs):
        if question.startswith("Generate one arithmetic expression"):
            skill = next(s for s in ("addition", "subtraction", "multiplication", "division", "mixed")
                         if f"skill {s}." in question)
            rng = random.Random(seed + 100000)
            a, b = rng.randint(1, 100), rng.randint(1, 100)
            symbol = {"addition": "+", "subtraction": "-", "multiplication": "*", "division": "/", "mixed": "+"}[skill]
            expression = f"{a} {symbol} {b}"
            if skill == "mixed":
                expression = f"({a} + {b}) * 2"
            return [json.dumps({"expression": expression, "answer": verify(expression)[0]})]
        return ["#### 0"] * samples

    def close(self):
        pass
