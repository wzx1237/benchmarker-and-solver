"""Exact verification and auditable, deterministic experimental controls."""
import ast
import hashlib
import json
import math
import random
from collections import defaultdict
from fractions import Fraction
from pathlib import Path

SKILLS = {"addition": ast.Add, "subtraction": ast.Sub,
          "multiplication": ast.Mult, "division": ast.Div, "mixed": None}
ARMS = ("B1", "B2", "B3", "E1", "A_validity", "A_learnability")
SYSTEM = "Solve the arithmetic problem. Explain briefly, then end with '#### <exact number or fraction>'."
GENERATOR_PROMPT = '''Generate one arithmetic expression for the skill {skill}.
Use integer constants from -100 to 100, parentheses, and + - * / only.
Use at most 12 constants. No variables, powers, prose, or code.
Return JSON only: {{"expression": "...", "answer": "exact integer or fraction"}}.
Generate a new expression with an unambiguous exact answer.'''
VALIDITY_RUBRIC = "Is this question unambiguous, solvable from supplied information, and consistent with the verified answer? Return the probability of yes in [0,1]."
LEARNABILITY_RUBRIC = "For the named solver and arithmetic skill, rate usefulness for learning a transferable procedure from 0 (not useful) to 4 (very high). Consider relevant skill, interpretable steps, plausible difficulty, and no hidden external facts. This is a heuristic proxy."


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_jsonl(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temp.replace(path)


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    temp.replace(path)


def number(value):
    if isinstance(value, bool) or len(str(value)) > 100:
        raise ValueError("Invalid numeric answer")
    result = Fraction(str(value).strip())
    if abs(result.numerator) > 10**18 or result.denominator > 10**18:
        raise ValueError("Answer exceeds bounds")
    return result


def verify(expression):
    if not isinstance(expression, str) or len(expression) > 200:
        raise ValueError("Expression must be a string of at most 200 characters")
    tree = ast.parse(expression.strip(), mode="eval")
    if len(list(ast.walk(tree))) > 80:
        raise ValueError("Expression too complex")
    operations = []

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            if abs(node.value) > 100:
                raise ValueError("Constants must be between -100 and 100")
            return Fraction(node.value), str(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value, canonical = visit(node.operand)
            return (value, canonical) if isinstance(node.op, ast.UAdd) else (-value, f"(-{canonical})")
        if isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.Sub, ast.Mult, ast.Div):
            left, a = visit(node.left)
            right, b = visit(node.right)
            operations.append(type(node.op))
            if isinstance(node.op, (ast.Add, ast.Mult)):
                a, b = sorted((a, b))
            if isinstance(node.op, ast.Add):
                value, symbol = left + right, "+"
            elif isinstance(node.op, ast.Sub):
                value, symbol = left - right, "-"
            elif isinstance(node.op, ast.Mult):
                value, symbol = left * right, "*"
            else:
                value, symbol = left / right, "/"
            if abs(value.numerator) > 10**18 or value.denominator > 10**18:
                raise ValueError("Intermediate value exceeds bounds")
            return value, f"({a}{symbol}{b})"
        raise ValueError("Only bounded integer arithmetic with + - * / is allowed")

    answer, canonical = visit(tree.body)
    if not operations or len(operations) > 11:
        raise ValueError("Require 1–11 arithmetic operations")
    kinds = set(operations)
    skill = next((name for name, op in SKILLS.items() if kinds == {op}), "mixed")
    return str(answer), canonical, skill, len(operations)


def example(raw):
    answer, canonical, skill, difficulty = verify(raw["expression"])
    if number(raw["answer"]) != number(answer):
        raise ValueError("Reference answer disagrees with exact calculator")
    if raw.get("skill", skill) != skill:
        raise ValueError("Declared skill disagrees with expression")
    return {"id": digest(canonical)[:24], "expression": raw["expression"].strip(),
            "question": f"Calculate exactly: {raw['expression'].strip()}",
            "answer": answer, "skill": skill, "difficulty": difficulty,
            "canonical": canonical}


def correct(response, answer):
    if "####" not in response:
        return False
    try:
        return number(response.rsplit("####", 1)[1].strip()) == number(answer)
    except (ValueError, ZeroDivisionError):
        return False


def prepare(rows, seed, dev_fraction=0.15, test_fraction=0.15, transfer_skills=("division",)):
    if not 0 < dev_fraction < 1 or not 0 < test_fraction < 1 or dev_fraction + test_fraction >= 1:
        raise ValueError("Invalid split fractions")
    pools = defaultdict(list)
    seen = set()
    for raw in rows:
        item = example(raw)
        if item["id"] in seen:
            raise ValueError("Duplicate real expression (including commutative duplicates)")
        seen.add(item["id"])
        if not isinstance(raw.get("source"), str) or not raw["source"].strip():
            raise ValueError("Every real example needs a source/provenance string")
        item["source"] = raw["source"]
        item["origin"] = "real"
        pools[item["skill"]].append(item)
    splits = {name: [] for name in ("train", "dev", "test", "transfer")}
    rng = random.Random(seed)
    for skill, items in sorted(pools.items()):
        rng.shuffle(items)
        # A held-out primitive operation also excludes mixed expressions using it.
        held_ops = tuple(SKILLS[s] for s in transfer_skills if SKILLS[s] is not None)
        retained = []
        for item in items:
            held_out = skill in transfer_skills or any(
                isinstance(node, held_ops) for node in ast.walk(ast.parse(item["expression"], mode="eval")))
            if held_out:
                splits["transfer"].append(item)
            else:
                retained.append(item)
        items = retained
        if not items:
            continue
        ndev = max(1, int(len(items) * dev_fraction))
        ntest = max(1, int(len(items) * test_fraction))
        if len(items) <= ndev + ntest:
            raise ValueError(f"Need at least three unique real examples for skill {skill}")
        splits["dev"].extend(items[:ndev])
        splits["test"].extend(items[ndev:ndev + ntest])
        splits["train"].extend(items[ndev + ntest:])
    if not all(splits[name] for name in ("train", "dev", "test")):
        raise ValueError("Empty required partition")
    return splits


def probability(value):
    if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("Expected a finite probability in [0,1]")
    return float(value)


def validate_judgment(row):
    for field in ("id", "model", "revision", "validity_prompt", "learnability_prompt"):
        if not isinstance(row.get(field), str) or not row[field]:
            raise ValueError(f"Missing judge field {field}")
    v = probability(row["validity"])
    confidence = probability(row["confidence"])
    level = row["learnability_level"]
    if type(level) is not int or level not in range(5):
        raise ValueError("learnability_level must be an integer 0–4")
    return {**row, "validity": v, "learnability": level / 4, "confidence": confidence}


def rank_select(rows, arm, count, seed, min_validity=0.5, min_confidence=0.7):
    eligible = [row for row in rows if row["confidence"] >= min_confidence
                and row["validity"] >= min_validity]
    if arm == "A_learnability":
        eligible = [row for row in rows if row["confidence"] >= min_confidence]
    skills = sorted({row["skill"] for row in rows})
    if count < len(skills):
        raise ValueError("Synthetic count must cover every training skill")
    rng = random.Random(seed)
    buckets = defaultdict(list)
    for row in eligible:
        p, v, learn = row["pass_rate"], row["validity"], row["learnability"]
        scores = {"B2": rng.random(), "B3": 4 * p * (1 - p),
                  "E1": v * (1 - p) * learn, "A_validity": v * (1 - p),
                  "A_learnability": (1 - p) * learn}
        buckets[row["skill"]].append({**row, "selection_score": scores[arm]})
    selected = []
    for index, skill in enumerate(skills):
        quota = count // len(skills) + (index < count % len(skills))
        if len(buckets[skill]) < quota:
            raise ValueError(f"Insufficient accepted {skill} examples for {arm}: need {quota}")
        ordered = sorted(buckets[skill], key=lambda r: (-r["selection_score"], r["id"]))
        selected.extend(ordered[:quota])
    return selected


def bootstrap_delta(left, right, seed, repeats=2000):
    if not left or len(left) != len(right):
        raise ValueError("Paired nonempty evaluation vectors required")
    differences = [float(a) - float(b) for a, b in zip(left, right)]
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(differences, k=len(differences))) / len(differences)
                   for _ in range(repeats))
    return {"delta_pp": 100 * sum(differences) / len(differences),
            "ci95_pp": [100 * means[int(repeats * .025)], 100 * means[int(repeats * .975)]]}
