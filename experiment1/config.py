"""Pre-registered defaults. Change these before creating a run directory."""
DEFAULTS = {
    "seed": 42, "training_seeds": [42, 43, 44],
    "solver_model": "Qwen/Qwen2.5-0.5B-Instruct", "solver_revision": "main",
    "benchmarker_model": "Qwen/Qwen2.5-1.5B-Instruct", "benchmarker_revision": "main",
    "candidate_count": 400, "max_generation_attempts": 4000,
    "pass_samples": 4, "sampling_temperature": 0.7, "max_new_tokens": 192,
    "total_examples": 400, "real_fraction": 0.9,
    "min_validity": 0.5, "min_confidence": 0.7,
    "transfer_skills": ["division"], "dev_fraction": 0.15, "test_fraction": 0.15,
    "max_steps": 100, "batch_size": 1, "gradient_accumulation": 8,
    "sequence_length": 512, "learning_rate": 0.0002, "lora_rank": 16,
    "quantize": False, "diagnostic_examples": 32,
}


def validate(config):
    unknown = set(config) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown configuration keys: {unknown}")
    for name in ("candidate_count", "max_generation_attempts", "pass_samples", "total_examples",
                 "max_steps", "batch_size", "gradient_accumulation", "sequence_length", "lora_rank",
                 "max_new_tokens", "diagnostic_examples"):
        if type(config[name]) is not int or config[name] <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if config["sampling_temperature"] <= 0 or config["learning_rate"] <= 0:
        raise ValueError("Sampling temperature and learning rate must be positive")
    if config["real_fraction"] != 0.9 or config["total_examples"] % 10:
        raise ValueError("Experiment 1 uses exact 90/10 mixtures; total_examples must be divisible by 10")
    if not config["training_seeds"] or len(set(config["training_seeds"])) != len(config["training_seeds"]):
        raise ValueError("Provide distinct training seeds")
    for name in ("min_validity", "min_confidence"):
        if not 0 <= config[name] <= 1:
            raise ValueError(f"Invalid {name}")
    if config["max_generation_attempts"] < config["candidate_count"]:
        raise ValueError("Generation attempt budget is smaller than candidate pool")

    from .core import SKILLS
    if not set(config["transfer_skills"]).issubset(SKILLS):
        raise ValueError("Unknown transfer skill")
    if type(config["quantize"]) is not bool:
        raise ValueError("quantize must be boolean")
    if any(type(seed) is not int or seed < 0 for seed in [config["seed"], *config["training_seeds"]]):
        raise ValueError("Seeds must be nonnegative integers")
