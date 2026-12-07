"""Small manual PEFT training loop with an explicit CPU fallback.

The training loop intentionally avoids hiding the prompt/completion boundary behind a
trainer abstraction. It records and checks the -100 loss mask before updating weights.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from .prompting import completion_for_gold, messages_for_note


class TrainingUnavailable(RuntimeError):
    pass


@dataclass
class ModelBundle:
    model: object
    tokenizer: object
    model_id: str
    device: str


def _configure_model_cache() -> None:
    cache = Path("artifacts/hf_cache").resolve()
    cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(cache))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(cache / "transformers"))
    # Xet can be unreliable in restricted notebook/network sandboxes; the
    # standard Hub transfer is slower but resumable and easier to diagnose.
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def _imports():
    _configure_model_cache()
    try:
        import torch
        from peft import (
            LoraConfig,
            PeftModel,
            TaskType,
            get_peft_model,
            prepare_model_for_kbit_training,
        )
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    except Exception as exc:  # pragma: no cover - exercised only without train extras.
        raise TrainingUnavailable(f"training dependencies unavailable: {exc}") from exc
    return (
        torch,
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        LoraConfig,
        PeftModel,
        TaskType,
        get_peft_model,
        prepare_model_for_kbit_training,
    )


def cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001 - torch import/runtime failures mean CPU fallback.
        return False


def choose_model_id(config: dict, force_fallback: bool = False) -> str:
    if force_fallback or not cuda_available():
        return config["model"]["fallback_id"]
    return config["model"]["primary_id"]


def load_tokenizer(model_id: str, config: dict):
    _, _, AutoTokenizer, _, _, _, _, _, _ = _imports()
    revision = (
        config["model"].get("tokenizer_revision")
        if model_id == config["model"].get("primary_id")
        else config["model"].get("fallback_revision")
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_base_model(
    model_id: str,
    config: dict,
    device: str | None = None,
    use_qlora_override: bool | None = None,
):
    torch, AutoModelForCausalLM, _, BitsAndBytesConfig, _, _, _, _, _ = _imports()
    model_cfg = config["model"]
    revision = (
        model_cfg.get("revision")
        if model_id == model_cfg.get("primary_id")
        else model_cfg.get("fallback_revision")
    )
    kwargs = {"revision": revision} if revision else {}
    use_qlora = (
        bool(config.get("training", {}).get("use_qlora", True)) and torch.cuda.is_available()
        if use_qlora_override is None
        else use_qlora_override
    )
    if use_qlora:
        try:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
            )
            kwargs["device_map"] = "auto"
        except Exception as exc:
            raise TrainingUnavailable(f"QLoRA configuration failed: {exc}") from exc
    else:
        kwargs["torch_dtype"] = torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    if device and device not in {"auto", "cuda"} and not use_qlora:
        model.to(device)
    return model


def _encoded_example(record, tokenizer, system_prompt: str, max_length: int):
    torch, *_ = _imports()
    prompt_messages = messages_for_note(record.text, system_prompt)
    assistant = {"role": "assistant", "content": completion_for_gold(record.gold)}
    prompt_batch = tokenizer.apply_chat_template(
        prompt_messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )
    full_batch = tokenizer.apply_chat_template(
        prompt_messages + [assistant], tokenize=True, add_generation_prompt=False, return_tensors="pt"
    )
    # Transformers 4 returned a tensor here; newer versions return a BatchEncoding.
    prompt_ids = prompt_batch["input_ids"][0] if hasattr(prompt_batch, "__getitem__") and "input_ids" in prompt_batch else prompt_batch[0]
    full_ids = full_batch["input_ids"][0] if hasattr(full_batch, "__getitem__") and "input_ids" in full_batch else full_batch[0]
    prompt_len = int(prompt_ids.shape[0])
    if full_ids[:prompt_len].tolist() != prompt_ids.tolist():
        raise TrainingUnavailable("chat template did not preserve the prompt prefix")
    if full_ids.shape[0] > max_length:
        raise TrainingUnavailable(
            f"record {record.record_id} exceeds max_length={max_length}: {full_ids.shape[0]} tokens"
        )
    labels = full_ids.clone()
    labels[:prompt_len] = -100
    if not (labels[prompt_len:] != -100).any():
        raise TrainingUnavailable(f"record {record.record_id} has no supervised completion tokens")
    attention = torch.ones_like(full_ids)
    return full_ids, attention, labels, prompt_len


def inspect_loss_mask(record, tokenizer, system_prompt: str, max_length: int) -> dict:
    input_ids, _attention, labels, prompt_len = _encoded_example(record, tokenizer, system_prompt, max_length)
    return {
        "record_id": record.record_id,
        "tokens": int(input_ids.shape[0]),
        "prompt_tokens": prompt_len,
        "supervised_tokens": int((labels != -100).sum()),
        "prompt_masked": bool((labels[:prompt_len] == -100).all()),
        "completion_supervised": bool((labels[prompt_len:] != -100).all()),
    }


def _batch(example, device):
    input_ids, attention, labels, _ = example
    return {
        "input_ids": input_ids.unsqueeze(0).to(device),
        "attention_mask": attention.unsqueeze(0).to(device),
        "labels": labels.unsqueeze(0).to(device),
    }


def train_lora(records, config: dict, output_dir: str | Path, system_prompt: str, force_fallback: bool = False, smoke: bool = False) -> dict:
    torch, _, _, _, LoraConfig, _, TaskType, get_peft_model, prepare_model_for_kbit_training = _imports()
    model_id = choose_model_id(config, force_fallback=force_fallback)
    device = "cuda" if torch.cuda.is_available() and not force_fallback else "cpu"
    use_qlora = bool(config.get("training", {}).get("use_qlora", True)) and device == "cuda"
    tokenizer = load_tokenizer(model_id, config)
    model = load_base_model(model_id, config, device=device, use_qlora_override=use_qlora)
    if hasattr(model, "config"):
        model.config.use_cache = False
    if use_qlora:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=bool(config["training"].get("gradient_checkpointing", True)),
        )
    lora_cfg = config["model"]["lora"]
    adapter_config = LoraConfig(
        r=int(lora_cfg["r"]),
        lora_alpha=int(lora_cfg["alpha"]),
        lora_dropout=float(lora_cfg["dropout"]),
        target_modules=list(lora_cfg["target_modules"]),
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, adapter_config)
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not trainable:
        raise TrainingUnavailable("no trainable adapter parameters found")
    max_length = int(config["model"]["max_length"])
    if smoke:
        selected = records[: int(config["training"]["smoke_examples"])]
    else:
        example_limit = config["training"].get("example_limit")
        selected = records[: int(example_limit)] if example_limit else records
    encoded = [_encoded_example(record, tokenizer, system_prompt, max_length) for record in selected]
    if not encoded:
        raise TrainingUnavailable("no training examples available")
    mask_report = inspect_loss_mask(selected[0], tokenizer, system_prompt, max_length)
    if not mask_report["prompt_masked"] or not mask_report["completion_supervised"]:
        raise TrainingUnavailable(f"loss mask check failed: {mask_report}")
    model.train()
    optimizer = torch.optim.AdamW((parameter for _, parameter in trainable), lr=float(config["training"]["learning_rate"]))
    max_steps = (
        int(config["training"].get("smoke_steps", 1))
        if smoke
        else int(config["training"]["max_steps"])
    )
    grad_accum = int(config["training"]["gradient_accumulation_steps"])
    before = trainable[0][1].detach().clone()
    losses: list[float] = []
    start = time.perf_counter()
    optimizer.zero_grad(set_to_none=True)
    for step in range(max_steps):
        loss = None
        for offset in range(grad_accum):
            example = encoded[(step * grad_accum + offset) % len(encoded)]
            output = model(**_batch(example, device))
            current = output.loss / grad_accum
            current.backward()
            loss = current if loss is None else loss + current.detach()
        torch.nn.utils.clip_grad_norm_((parameter for _, parameter in trainable), 1.0)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        losses.append(float(loss.detach().cpu() * grad_accum))
    changed = not torch.equal(before.cpu(), trainable[0][1].detach().cpu())
    if not changed:
        raise TrainingUnavailable("smoke run did not change an adapter parameter")
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(output_path)
    tokenizer.save_pretrained(output_path)
    report = {
        "model_id": model_id,
        "device": device,
        "steps": max_steps,
        "examples": len(selected),
        "losses": losses,
        "finite_loss": all(torch.isfinite(torch.tensor(losses))),
        "trainable_parameters": sum(parameter.numel() for _, parameter in trainable),
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "adapter_parameter_changed": changed,
        "mask": mask_report,
        "elapsed_seconds": time.perf_counter() - start,
    }
    (output_path / "training_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def load_adapter(adapter_dir: str | Path, config: dict):
    _torch, _, _, _, _, PeftModel, _, _, _ = _imports()
    adapter_dir = Path(adapter_dir)
    metadata = json.loads((adapter_dir / "training_report.json").read_text(encoding="utf-8"))
    model_id = metadata["model_id"]
    tokenizer = load_tokenizer(model_id, config)
    base = load_base_model(model_id, config, device=metadata.get("device", "cpu"))
    model = PeftModel.from_pretrained(base, adapter_dir)
    model.eval()
    return ModelBundle(model=model, tokenizer=tokenizer, model_id=model_id, device=metadata.get("device", "cpu"))


def generate(bundle: ModelBundle, note: str, system_prompt: str, max_new_tokens: int = 256) -> str:
    import torch

    messages = messages_for_note(note, system_prompt)
    input_batch = bundle.tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )
    inputs = input_batch["input_ids"] if hasattr(input_batch, "__getitem__") and "input_ids" in input_batch else input_batch
    inputs = inputs.to(bundle.model.device)
    with torch.no_grad():
        output = bundle.model.generate(
            inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=bundle.tokenizer.pad_token_id,
            eos_token_id=bundle.tokenizer.eos_token_id,
        )
    generated = output[0, inputs.shape[1] :]
    return bundle.tokenizer.decode(generated, skip_special_tokens=True).strip()

