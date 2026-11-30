"""Resumable stages. Test partitions never enter generation or selection prompts."""
import ast
import importlib.metadata
import json
import math
import platform
import random
import time
from collections import Counter
from pathlib import Path

from .config import DEFAULTS, validate
from .core import (ARMS, SKILLS, GENERATOR_PROMPT, LEARNABILITY_RUBRIC, VALIDITY_RUBRIC,
                   bootstrap_delta, correct, digest, example, prepare, rank_select,
                   read_jsonl, validate_judgment, write_json, write_jsonl)


class Experiment:
    def __init__(self, root, config=None):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / "config.json"
        if path.exists():
            saved = json.loads(path.read_text())
            if config is not None and config != saved:
                raise ValueError("Run configuration is frozen; use a new run directory")
            self.config = saved
        else:
            self.config = config or dict(DEFAULTS)
            validate(self.config)
            write_json(path, self.config)
        validate(self.config)
        self.seed = self.config["seed"]
        sources = {p.name: p.read_text() for p in sorted(Path(__file__).parent.glob("*.py"))}
        self.code_hash = digest(sources)

    def load(self, name):
        path = self.root / f"{name}.json"
        data = json.loads(path.read_text())
        if (data["config_hash"] != digest(self.config) or data["hash"] != digest(data["result"])
                or data.get("code_hash") != self.code_hash):
            raise ValueError(f"Corrupt or incompatible stage {name}")
        return data["result"]

    def save(self, name, result):
        write_json(self.root / f"{name}.json", {
            "config_hash": digest(self.config), "code_hash": self.code_hash, "hash": digest(result), "result": result})
        return result

    def exists(self, name):
        return (self.root / f"{name}.json").exists()

    def data(self, rows):
        if self.exists("data"):
            old = self.load("data")
            if old["input_hash"] != digest(rows):
                raise ValueError("Real data changed; start a new run")
            return old
        splits = prepare(rows, self.seed, self.config["dev_fraction"],
                         self.config["test_fraction"], tuple(self.config["transfer_skills"]))
        for name, items in splits.items():
            write_jsonl(self.root / "data" / f"{name}.jsonl", items)
        return self.save("data", {"input_hash": digest(rows), "splits": splits})

    def backend(self, role, seed, adapter=None):
        from .models import HFModel, pin_model
        pins = self.load("pins") if self.exists("pins") else {}
        if role not in pins:
            model = self.config[f"{role}_model"]
            revision = pin_model(model, self.config[f"{role}_revision"])
            pins[role] = {"model": model, "revision": revision}
            self.save("pins", pins)
        return HFModel(**pins[role], seed=seed, adapter=adapter, quantize=self.config["quantize"])

    def generate(self, backend=None):
        if self.exists("candidates"):
            return self.load("candidates")
        splits = self.load("data")["splits"]
        # Only fingerprints from reserved partitions are used for exclusion.
        seen = {row["id"] for rows in splits.values() for row in rows}
        skills = sorted({row["skill"] for row in splits["train"]})
        state = self.load("generation_progress") if self.exists("generation_progress") else {"accepted": [], "attempts": []}
        seen.update(row["id"] for row in state["accepted"])
        owned = backend is None
        backend = backend or self.backend("benchmarker", self.seed)
        started = time.monotonic()
        try:
            while len(state["accepted"]) < self.config["candidate_count"]:
                attempt = len(state["attempts"])
                if attempt >= self.config["max_generation_attempts"]:
                    raise ValueError("Candidate budget exhausted. Inspect generation_progress; use a new run with a larger budget")
                # Cycle desired accepted quotas, preventing one skill from dominating.
                skill = skills[len(state["accepted"]) % len(skills)]
                prompt = GENERATOR_PROMPT.format(skill=skill)
                text = backend.generate(prompt, seed=self.seed + attempt,
                                        temperature=self.config["sampling_temperature"],
                                        max_tokens=self.config["max_new_tokens"],
                                        system="You generate structured arithmetic tasks.")[0]
                record = {"attempt": attempt, "requested_skill": skill, "prompt": prompt, "response": text,
                          "usage": getattr(backend, "last_usage", {})}
                try:
                    cleaned = text.strip()
                    if cleaned.startswith("```json") and cleaned.endswith("```"):
                        cleaned = cleaned[7:-3].strip()
                    raw = json.loads(cleaned)
                    item = example(raw)
                    held_ops = tuple(SKILLS[s] for s in self.config["transfer_skills"] if SKILLS[s] is not None)
                    if any(isinstance(node, held_ops) for node in ast.walk(ast.parse(item["expression"], mode="eval"))):
                        raise ValueError("Contains a held-out transfer operation")
                    if item["skill"] != skill:
                        raise ValueError("Wrong skill")
                    if item["id"] in seen:
                        record["reason"] = "duplicate_or_reserved"
                    else:
                        item.update(source="frozen_benchmarker", origin="synthetic", generation_attempt=attempt)
                        state["accepted"].append(item)
                        seen.add(item["id"])
                        record.update(reason="accepted", id=item["id"])
                except (ValueError, TypeError, KeyError, SyntaxError, ZeroDivisionError, OverflowError) as error:
                    record["reason"] = f"verification_failed: {error}"
                state["attempts"].append(record)
                self.save("generation_progress", state)
        finally:
            if owned:
                backend.close()
        state["wall_seconds_last_session"] = time.monotonic() - started
        return self.save("candidates", state)

    def export_judge(self):
        requests = []
        for row in self.load("candidates")["accepted"]:
            context = {"question": row["question"], "verified_answer": row["answer"],
                       "skill": row["skill"], "solver": self.config["solver_model"]}
            requests.append({"id": row["id"], "context": context,
                             "validity_prompt": VALIDITY_RUBRIC + "\n" + json.dumps(context, sort_keys=True),
                             "learnability_prompt": LEARNABILITY_RUBRIC + "\n" + json.dumps(context, sort_keys=True)})
        write_jsonl(self.root / "judge_requests.jsonl", requests)
        return requests

    def import_judge(self, rows):
        if self.exists("judge"):
            if self.load("judge")["input_hash"] != digest(rows):
                raise ValueError("Judgments are frozen; changed input needs a new run")
            return self.load("judge")
        requests = {row["id"]: row for row in self.export_judge()}
        judgments = [validate_judgment(row) for row in rows]
        if len({row["id"] for row in judgments}) != len(judgments):
            raise ValueError("Duplicate judge IDs")
        if set(requests) != {row["id"] for row in judgments}:
            raise ValueError("Judge responses must cover every candidate exactly once")
        if len({(row["model"], row["revision"]) for row in judgments}) != 1:
            raise ValueError("Use one frozen judge model and revision")
        for row in judgments:
            for key in ("validity_prompt", "learnability_prompt"):
                if row[key] != requests[row["id"]][key]:
                    raise ValueError("Judge prompt mismatch")
        return self.save("judge", {"input_hash": digest(rows), "rows": judgments})

    def score(self, backend=None):
        if self.exists("scores"):
            return self.load("scores")
        candidates = self.load("candidates")["accepted"]
        self.load("judge")  # Fail before spending GPU time if required judgments are absent.
        state = self.load("scoring_progress") if self.exists("scoring_progress") else []
        done = {row["id"] for row in state}
        owned = backend is None
        backend = backend or self.backend("solver", self.seed)
        started = time.monotonic()
        try:
            for index, row in enumerate(candidates):
                if row["id"] in done:
                    continue
                responses = backend.generate(row["question"], seed=self.seed + index,
                                             samples=self.config["pass_samples"],
                                             temperature=self.config["sampling_temperature"],
                                             max_tokens=self.config["max_new_tokens"])
                outcomes = [correct(response, row["answer"]) for response in responses]
                state.append({"id": row["id"], "responses": responses, "correct": outcomes,
                              "pass_rate": sum(outcomes) / len(outcomes),
                              "usage": getattr(backend, "last_usage", {})})
                self.save("scoring_progress", state)
        finally:
            if owned:
                backend.close()
        return self.save("scores", {"rows": state, "wall_seconds_last_session": time.monotonic() - started})

    def select(self):
        if self.exists("selection"):
            return self.load("selection")
        candidates = self.load("candidates")["accepted"]
        judgments = {row["id"]: row for row in self.load("judge")["rows"]}
        scores = {row["id"]: row for row in self.load("scores")["rows"]}
        joined = [{**row, **judgments[row["id"]], **scores[row["id"]]} for row in candidates]
        real = self.load("data")["splits"]["train"]
        total = self.config["total_examples"]
        nsynthetic = total // 10
        nreal = total - nsynthetic
        if len(real) < total:
            raise ValueError(f"Need {total} unique real training rows for matched B1; have {len(real)}")
        result = {}
        for seed in self.config["training_seeds"]:
            shuffled = list(real)
            random.Random(seed).shuffle(shuffled)
            result[str(seed)] = {"B1": shuffled[:total]}
            for arm in ARMS[1:]:
                synthetic = rank_select(joined, arm, nsynthetic, seed,
                                        self.config["min_validity"], self.config["min_confidence"])
                mixture = shuffled[:nreal] + synthetic
                random.Random(seed).shuffle(mixture)
                result[str(seed)][arm] = mixture
                write_jsonl(self.root / "selected" / str(seed) / f"{arm}.jsonl", mixture)
        return self.save("selection", result)

    def train(self, arms=ARMS):
        if any(row["model"].startswith("DEMO_FIXTURE") for row in self.load("judge")["rows"]):
            raise ValueError("Demo judgments cannot be used for model training")
        selections = self.load("selection")
        results = self.load("training") if self.exists("training") else {}
        for seed in self.config["training_seeds"]:
            for arm in arms:
                key = f"{seed}/{arm}"
                if key in results:
                    if not (self.root / "adapters" / key / "adapter_model.safetensors").exists():
                        raise ValueError(f"Missing completed adapter {key}")
                    continue
                backend = self.backend("solver", seed)
                started = time.monotonic()
                try:
                    output = self.root / "adapters" / key
                    stats = backend.train(selections[str(seed)][arm], output, self.config, seed)
                    results[key] = {"metrics": stats, "wall_seconds": time.monotonic() - started}
                    self.save("training", results)
                finally:
                    backend.close()
        return results

    def evaluate(self, arms=("B0",) + ARMS, backend_factory=None):
        splits = self.load("data")["splits"]
        selections = self.load("selection")
        trained = self.load("training") if self.exists("training") else {}
        for seed in self.config["training_seeds"]:
            # Common diagnostic sets across arms, sampled independently of outcomes.
            rng = random.Random(seed)
            n = self.config["diagnostic_examples"]
            diagnostics = {"real_train": rng.sample(splits["train"], min(n, len(splits["train"]))),
                           "candidate_pool": rng.sample(self.load("candidates")["accepted"],
                                                        min(n, len(self.load("candidates")["accepted"])))}
            for arm in arms:
                name = f"evaluation/{seed}/{arm}"
                if self.exists(name):
                    continue
                if arm != "B0" and f"{seed}/{arm}" not in trained and backend_factory is None:
                    raise ValueError(f"Train {arm} seed {seed} before evaluation")
                adapter = None if arm == "B0" else str(self.root / "adapters" / str(seed) / arm)
                backend = backend_factory() if backend_factory else self.backend("solver", seed, adapter)
                progress_name = f"evaluation_progress/{seed}/{arm}"
                results = self.load(progress_name) if self.exists(progress_name) else []
                done = {(r["partition"], r["id"]) for r in results}
                started = time.monotonic()
                partitions = {k: splits[k] for k in ("dev", "test", "transfer")}
                partitions.update(diagnostics)
                # Directly evaluate the synthetic training set as an additional diagnostic.
                partitions["selected_synthetic"] = [r for r in selections[str(seed)]["E1"] if r["origin"] == "synthetic"][:n]
                try:
                    for partition, rows in partitions.items():
                        for index, row in enumerate(rows):
                            if (partition, row["id"]) in done:
                                continue
                            response = backend.generate(row["question"], seed=seed + index,
                                                        temperature=0, max_tokens=self.config["max_new_tokens"])[0]
                            results.append({"partition": partition, "id": row["id"], "skill": row["skill"],
                                            "difficulty": row["difficulty"], "response": response,
                                            "usage": getattr(backend, "last_usage", {}),
                                            "correct": correct(response, row["answer"]),
                                            "failure_type": "none" if correct(response, row["answer"]) else
                                                ("format" if "####" not in response else "wrong_answer")})
                            self.save(progress_name, results)
                finally:
                    backend.close()
                self.save(name, {"rows": results, "wall_seconds_last_session": time.monotonic() - started})

    def analyze(self, arms=("B0",) + ARMS):
        report = {"config": self.config, "scores": {}, "comparisons": {}, "limitations": [
            "L is a frozen rubric proxy, not a causal learning-progress measurement.",
            "Item bootstrap intervals are conditional on the fixed test set and seed; seed variation is reported separately.",
            "Exact and commutative deduplication does not prove semantic or pretraining decontamination.",
            "Packed allocated token and update budgets match; supervised answer tokens and example presentations can differ."]}
        grouped = {}
        for seed in self.config["training_seeds"]:
            for arm in arms:
                records = self.load(f"evaluation/{seed}/{arm}")["rows"]
                grouped[seed, arm] = records
                groups = {}
                for row in records:
                    keys = [row["partition"], f"{row['partition']}/skill/{row['skill']}",
                            f"{row['partition']}/operations/{row['difficulty']}"]
                    for key in keys:
                        groups.setdefault(key, []).append(row["correct"])
                report["scores"][f"{seed}/{arm}"] = {
                    key: {"count": len(values), "accuracy": sum(values) / len(values)}
                    for key, values in groups.items()}
                report["scores"][f"{seed}/{arm}"]["failure_counts"] = dict(Counter(r["failure_type"] for r in records))
            if "E1" in arms:
                for baseline in ("B1", "B2"):
                    if baseline not in arms:
                        continue
                    for partition in ("test", "transfer"):
                        a = {r["id"]: r["correct"] for r in grouped[seed, "E1"] if r["partition"] == partition}
                        b = {r["id"]: r["correct"] for r in grouped[seed, baseline] if r["partition"] == partition}
                        if set(a) != set(b):
                            raise ValueError("Evaluation sets do not match")
                        if a:
                            report["comparisons"][f"{seed}/E1-{baseline}/{partition}"] = bootstrap_delta(
                                list(a.values()), [b[key] for key in a], seed)
        report["generalization_gaps"] = {}
        for key, scores in report["scores"].items():
            report["generalization_gaps"][key] = {
                partition + "_minus_test_pp": 100 * (scores[partition]["accuracy"] - scores["test"]["accuracy"])
                for partition in ("real_train", "candidate_pool", "selected_synthetic") if partition in scores}
        report["across_seeds"] = {}
        for arm in arms:
            values = [report["scores"][f"{seed}/{arm}"]["test"]["accuracy"] for seed in self.config["training_seeds"]]
            mean = sum(values) / len(values)
            report["across_seeds"][arm] = {"test_mean": mean, "seed_count": len(values),
                "test_std": math.sqrt(sum((v - mean)**2 for v in values) / (len(values) - 1)) if len(values) > 1 else None}
        candidates = self.load("candidates")
        reasons = Counter(r["reason"] for r in candidates["attempts"])
        skills = Counter(r["skill"] for r in candidates["accepted"])
        size = len(candidates["accepted"])
        judge = self.load("judge")["rows"]
        report["data_quality"] = {"attempts": len(candidates["attempts"]), "accepted": size,
            "verification_yield": size / len(candidates["attempts"]), "exclusions": dict(reasons),
            "skill_counts": dict(skills), "skill_entropy": -sum((v/size)*math.log(v/size) for v in skills.values()),
            "judge_validity_brier_on_verified_candidates": sum((r["validity"] - 1)**2 for r in judge) / len(judge),
            "judge_audit_caveat": "Accepted candidates are all verifier-positive. Specificity/false-positive rate requires a separate labeled audit containing invalid cases."}
        report["token_usage"] = {}
        for stage, rows in (("generation", candidates["attempts"]), ("scoring", self.load("scores")["rows"]),
                            ("evaluation", [r for rows in grouped.values() for r in rows])):
            report["token_usage"][stage] = {key: sum(row.get("usage", {}).get(key, 0) for row in rows)
                                            for key in ("input_tokens", "output_tokens")}
        selections = self.load("selection")
        report["selection_quality"] = {}
        for seed, arms_data in selections.items():
            for arm, mixture in arms_data.items():
                synthetic = [r for r in mixture if r["origin"] == "synthetic"]
                if synthetic:
                    report["selection_quality"][f"{seed}/{arm}"] = {
                        "skill_counts": dict(Counter(r["skill"] for r in synthetic)),
                        "pass_rate_mean": sum(r["pass_rate"] for r in synthetic)/len(synthetic),
                        "validity_mean": sum(r["validity"] for r in synthetic)/len(synthetic),
                        "learnability_mean": sum(r["learnability"] for r in synthetic)/len(synthetic)}
        report["judge"] = {"model": judge[0]["model"], "revision": judge[0]["revision"],
                           "validity_rubric": VALIDITY_RUBRIC, "learnability_rubric": LEARNABILITY_RUBRIC}
        generation_tokens = report["token_usage"]["generation"]["output_tokens"]
        report["data_quality"]["accepted_per_generated_token"] = size/generation_tokens if generation_tokens else None
        if (self.root / "judge_audit.json").exists():
            report["independent_judge_audit"] = json.loads((self.root / "judge_audit.json").read_text())
        report["training"] = self.load("training") if self.exists("training") else {}
        report["pins"] = self.load("pins") if self.exists("pins") else {}
        report["runtime"] = {"python": platform.python_version(), "implementation_sha256": self.code_hash}
        for package in ("torch", "transformers", "peft", "accelerate"):
            try:
                report["runtime"][package] = importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:
                pass
        return self.save("report", report)
