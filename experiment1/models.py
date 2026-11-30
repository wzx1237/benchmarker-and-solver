"""Lazy GPU dependencies keep data preparation and analysis usable on CPU."""
import random
from pathlib import Path

from .core import SYSTEM, write_json


def pin_model(model, revision):
    from huggingface_hub import model_info
    return model_info(model, revision=revision).sha


class HFModel:
    def __init__(self, model, revision, seed, adapter=None, quantize=False):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
        set_seed(seed)
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.float32
        if torch.cuda.is_available():
            dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        kwargs = {"revision": revision, "torch_dtype": dtype}
        if quantize:
            if not torch.cuda.is_available():
                raise ValueError("4-bit QLoRA requires a supported CUDA GPU and bitsandbytes")
            kwargs.update(device_map={"": 0}, quantization_config=BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype))
        self.model = AutoModelForCausalLM.from_pretrained(model, **kwargs)
        if not quantize:
            self.model.to("cuda" if torch.cuda.is_available() else "cpu")
        if adapter:
            from peft import PeftModel
            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.quantize = quantize

    def prompt(self, question, system=SYSTEM):
        return self.tokenizer.apply_chat_template(
            [{"role": "system", "content": system}, {"role": "user", "content": question}],
            tokenize=False, add_generation_prompt=True)

    def generate(self, question, *, seed, samples=1, temperature=0.7, max_tokens=192, system=SYSTEM):
        from transformers import set_seed
        set_seed(seed)
        inputs = self.tokenizer(self.prompt(question, system), return_tensors="pt", return_token_type_ids=False).to(self.model.device)
        kwargs = {"max_new_tokens": max_tokens, "do_sample": temperature > 0,
                  "num_return_sequences": samples, "pad_token_id": self.tokenizer.pad_token_id,
                  "eos_token_id": self.tokenizer.eos_token_id}
        if temperature > 0:
            kwargs.update(temperature=temperature, top_p=0.95)
        elif samples != 1:
            raise ValueError("Multiple independent attempts require sampling")
        with self.torch.inference_mode():
            outputs = self.model.generate(**inputs, **kwargs)
        generated = outputs[:, inputs.input_ids.shape[1]:]
        self.last_usage = {"input_tokens": inputs.input_ids.numel(), "output_tokens": generated.numel()}
        return self.tokenizer.batch_decode(generated, skip_special_tokens=True)

    def train(self, rows, output, config, seed):
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import Trainer, TrainingArguments, default_data_collator, set_seed
        torch = self.torch
        set_seed(seed)
        if self.quantize:
            self.model = prepare_model_for_kbit_training(self.model)
        self.model = get_peft_model(self.model, LoraConfig(
            r=config["lora_rank"], lora_alpha=2 * config["lora_rank"], lora_dropout=0.05,
            target_modules="all-linear", task_type="CAUSAL_LM"))
        self.model.config.use_cache = False
        self.model.enable_input_require_grads()
        # Pack complete examples, masking prompts and padding. Every arm has exactly
        # the same sequence count, length, batch size, accumulation, and updates.
        rng = random.Random(seed)
        shuffled = list(rows)
        rng.shuffle(shuffled)
        sequences = []
        for row in shuffled:
            prompt = self.tokenizer.encode(self.prompt(row["question"]), add_special_tokens=False)
            target = self.tokenizer.encode("#### " + row["answer"], add_special_tokens=False)
            target.append(self.tokenizer.eos_token_id)
            tokens = prompt + target
            if len(tokens) > config["sequence_length"]:
                raise ValueError("An example exceeds sequence_length; increase it for every arm")
            sequences.append((tokens, [-100] * len(prompt) + target, row.get("origin", row["source"])))
        needed = config["max_steps"] * config["batch_size"] * config["gradient_accumulation"]
        blocks = []
        cursor = 0
        supervised = 0
        presentations = 0
        source_presentations = {}
        source_supervised_tokens = {}
        while len(blocks) < needed:
            tokens, labels = [], []
            while True:
                next_tokens, next_labels, source = sequences[cursor % len(sequences)]
                if len(tokens) + len(next_tokens) > config["sequence_length"]:
                    break
                tokens.extend(next_tokens)
                labels.extend(next_labels)
                supervised += len(next_tokens) - next_labels.count(-100)
                cursor += 1
                presentations += 1
                source_presentations[source] = source_presentations.get(source, 0) + 1
                source_supervised_tokens[source] = source_supervised_tokens.get(source, 0) + len(next_tokens) - next_labels.count(-100)
            padding = config["sequence_length"] - len(tokens)
            blocks.append({"input_ids": torch.tensor(tokens + [self.tokenizer.pad_token_id] * padding),
                           "labels": torch.tensor(labels + [-100] * padding),
                           "attention_mask": torch.tensor([1] * len(tokens) + [0] * padding)})
        args = TrainingArguments(
            output_dir=str(Path(output) / "checkpoints"), max_steps=config["max_steps"],
            per_device_train_batch_size=config["batch_size"],
            gradient_accumulation_steps=config["gradient_accumulation"],
            learning_rate=config["learning_rate"], warmup_ratio=0.05,
            lr_scheduler_type="cosine", weight_decay=0.0, max_grad_norm=1.0,
            seed=seed, data_seed=seed, report_to="none", save_strategy="no",
            logging_steps=1, bf16=self.model.dtype == torch.bfloat16 and torch.cuda.is_available(),
            fp16=self.model.dtype == torch.float16 and torch.cuda.is_available(),
            gradient_checkpointing=True, dataloader_num_workers=0,
            remove_unused_columns=False, optim="adamw_torch", label_names=["labels"],
            dataloader_pin_memory=torch.cuda.is_available())
        trainer = Trainer(model=self.model, args=args, train_dataset=blocks,
                          data_collator=default_data_collator)
        result = trainer.train()
        self.model.save_pretrained(output)
        self.tokenizer.save_pretrained(output)
        stats = {**result.metrics, "sequence_count": needed,
                 "allocated_tokens": needed * config["sequence_length"],
                 "supervised_tokens": supervised, "example_presentations": presentations,
                 "source_presentations": source_presentations, "source_supervised_tokens": source_supervised_tokens}
        write_json(Path(output) / "training_metrics.json", stats)
        return stats

    def close(self):
        import gc
        del self.model
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
