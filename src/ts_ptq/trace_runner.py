from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from tqdm import tqdm

from ts_ptq.answer_extract import extract_final_answer, is_correct
from ts_ptq.datasets import ProblemRecord
from ts_ptq.metrics import (
    first_divergence,
    hidden_cosine_l2,
    kl_js,
    safe_float,
    token_nll,
    top1_margin,
)
from ts_ptq.models import ModelBundle, encode_prompt
from ts_ptq.risk_scores import add_token_risks, summarize_risk


@torch.inference_mode()
def greedy_generate(
    bundle: ModelBundle,
    prompt_ids: torch.Tensor,
    *,
    max_new_tokens: int,
    stop_on_eos: bool = True,
) -> dict[str, Any]:
    model = bundle.model
    tokenizer = bundle.tokenizer
    device = bundle.device
    current = prompt_ids.to(device)
    cache = None
    generated: list[int] = []
    eos_id = tokenizer.eos_token_id
    eos_set = {eos_id} if isinstance(eos_id, int) else set(eos_id or [])
    eos_reached = False

    for _ in range(max_new_tokens):
        output = model(input_ids=current, past_key_values=cache, use_cache=True)
        logits = output.logits[:, -1, :]
        cache = output.past_key_values
        next_token = torch.argmax(logits, dim=-1, keepdim=True)
        token_id = int(next_token.item())
        generated.append(token_id)
        current = next_token
        if stop_on_eos and token_id in eos_set:
            eos_reached = True
            break

    return {
        "token_ids": generated,
        "text": tokenizer.decode(generated, skip_special_tokens=True),
        "output_tokens": len(generated),
        "eos_reached": eos_reached,
    }


def _resolve_layer_index(index: int, num_hidden_states: int) -> int:
    resolved = index if index >= 0 else num_hidden_states + index
    if resolved < 0 or resolved >= num_hidden_states:
        raise ValueError(f"selected layer {index} is outside hidden state range {num_hidden_states}")
    return resolved


@torch.inference_mode()
def compare_teacher_forced(
    teacher: ModelBundle,
    student: ModelBundle,
    input_ids: torch.Tensor,
    *,
    prompt_length: int,
    selected_layers: Iterable[int],
    topk: int = 5,
) -> list[dict[str, Any]]:
    teacher_ids = input_ids.to(teacher.device)
    student_ids = input_ids.to(student.device)
    teacher_output = teacher.model(
        input_ids=teacher_ids,
        use_cache=False,
        output_hidden_states=True,
    )
    student_output = student.model(
        input_ids=student_ids,
        use_cache=False,
        output_hidden_states=True,
    )

    start = max(prompt_length - 1, 0)
    end = input_ids.shape[-1] - 1
    if end <= start:
        return []

    fp_logits = teacher_output.logits[:, start:end, :].detach().cpu()
    q_logits = student_output.logits[:, start:end, :].detach().cpu()
    targets = input_ids[:, start + 1 : end + 1].detach().cpu()

    fp_margin = top1_margin(fp_logits)[0]
    q_margin = top1_margin(q_logits)[0]
    fp_top = torch.argmax(fp_logits, dim=-1)[0]
    q_top = torch.argmax(q_logits, dim=-1)[0]
    fp_nll = token_nll(fp_logits[0], targets[0])
    q_nll = token_nll(q_logits[0], targets[0])
    kl, js = kl_js(fp_logits[0], q_logits[0])

    layer_indices = [
        _resolve_layer_index(int(layer), len(teacher_output.hidden_states))
        for layer in selected_layers
    ]
    hidden_by_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for layer in layer_indices:
        fp_hidden = teacher_output.hidden_states[layer][:, start:end, :].detach().cpu()
        q_hidden = student_output.hidden_states[layer][:, start:end, :].detach().cpu()
        cosine, rel_l2 = hidden_cosine_l2(fp_hidden[0], q_hidden[0])
        hidden_by_layer[layer] = (cosine, rel_l2)

    rows: list[dict[str, Any]] = []
    topk_values = min(topk, fp_logits.shape[-1])
    fp_topk = torch.topk(fp_logits[0], k=topk_values, dim=-1)
    q_topk = torch.topk(q_logits[0], k=topk_values, dim=-1)

    for offset in range(end - start):
        hidden_layer_metrics = []
        for layer, (cosine, rel_l2) in hidden_by_layer.items():
            hidden_layer_metrics.append(
                {
                    "layer": int(layer),
                    "cosine": safe_float(cosine[offset]),
                    "relative_l2": safe_float(rel_l2[offset]),
                }
            )
        hidden_rel_l2_values = [item["relative_l2"] for item in hidden_layer_metrics]
        hidden_cos_values = [item["cosine"] for item in hidden_layer_metrics]
        target_id = int(targets[0, offset].item())
        rows.append(
            {
                "generated_index": offset,
                "target_token_id": target_id,
                "fp_top1_id": int(fp_top[offset].item()),
                "quant_top1_id": int(q_top[offset].item()),
                "teacher_forced_top1_match": bool(fp_top[offset].item() == q_top[offset].item()),
                "quant_matches_fp_generated": bool(q_top[offset].item() == target_id),
                "fp_margin": safe_float(fp_margin[offset]),
                "quant_margin": safe_float(q_margin[offset]),
                "fp_target_nll": safe_float(fp_nll[offset]),
                "quant_target_nll": safe_float(q_nll[offset]),
                "target_nll_delta": safe_float(q_nll[offset] - fp_nll[offset]),
                "logit_kl": safe_float(kl[offset]),
                "logit_js": safe_float(js[offset]),
                "hidden_rel_l2_mean": float(sum(hidden_rel_l2_values) / max(len(hidden_rel_l2_values), 1)),
                "hidden_cosine_mean": float(sum(hidden_cos_values) / max(len(hidden_cos_values), 1)),
                "hidden_layers": hidden_layer_metrics,
                "fp_topk_ids": [int(value) for value in fp_topk.indices[offset].tolist()],
                "quant_topk_ids": [int(value) for value in q_topk.indices[offset].tolist()],
            }
        )
    return rows


def run_record_pair(
    teacher: ModelBundle,
    student: ModelBundle,
    record: ProblemRecord,
    *,
    run_config: dict[str, Any],
    model_config: dict[str, Any],
    metric_config: dict[str, Any],
    quant_summary: dict[str, Any],
) -> dict[str, Any]:
    prompt_ids = encode_prompt(
        teacher.tokenizer,
        record.question,
        system_prompt=model_config.get("system_prompt"),
        enable_thinking=model_config.get("enable_thinking"),
    )
    max_new_tokens = int(run_config.get("max_new_tokens", 256))
    stop_on_eos = bool(run_config.get("stop_on_eos", True))

    fp_trace = greedy_generate(
        teacher,
        prompt_ids,
        max_new_tokens=max_new_tokens,
        stop_on_eos=stop_on_eos,
    )
    quant_trace = greedy_generate(
        student,
        prompt_ids,
        max_new_tokens=max_new_tokens,
        stop_on_eos=stop_on_eos,
    )

    generated_ids = torch.tensor([fp_trace["token_ids"]], dtype=prompt_ids.dtype)
    full_ids = torch.cat([prompt_ids.cpu(), generated_ids], dim=-1)
    token_metrics = compare_teacher_forced(
        teacher,
        student,
        full_ids,
        prompt_length=prompt_ids.shape[-1],
        selected_layers=metric_config.get("selected_layers", [-1]),
        topk=int(metric_config.get("topk", 5)),
    )
    token_metrics = add_token_risks(
        token_metrics,
        quant_noise=float(quant_summary.get("mean_weight_relative_l2", 0.0)),
        margin_floor=float(metric_config.get("margin_floor", 1e-4)),
    )

    fp_answer = extract_final_answer(fp_trace["text"])
    quant_answer = extract_final_answer(quant_trace["text"])
    fp_correct = is_correct(fp_answer, record.answer)
    quant_correct = is_correct(quant_answer, record.answer)
    answer_flip = bool(fp_correct is True and quant_correct is False)
    free_first = first_divergence(fp_trace["token_ids"], quant_trace["token_ids"])
    tf_first = next(
        (item["generated_index"] for item in token_metrics if not item["teacher_forced_top1_match"]),
        None,
    )

    return {
        "id": record.id,
        "question": record.question,
        "reference_answer": record.answer,
        "meta": record.meta,
        "fp16": {
            **fp_trace,
            "final_answer": fp_answer,
            "correct": fp_correct,
        },
        "quantized": {
            **quant_trace,
            "final_answer": quant_answer,
            "correct": quant_correct,
        },
        "divergence": {
            "free_first_divergence": free_first,
            "teacher_forced_first_top1_divergence": tf_first,
            "answer_flip": answer_flip,
        },
        "risk_summary": summarize_risk(token_metrics),
        "token_metrics": token_metrics,
    }


def iter_diagnostics(
    teacher: ModelBundle,
    student: ModelBundle,
    records: Iterable[ProblemRecord],
    *,
    run_config: dict[str, Any],
    model_config: dict[str, Any],
    metric_config: dict[str, Any],
    quant_summary: dict[str, Any],
) -> Iterable[dict[str, Any]]:
    for record in tqdm(list(records), desc="diagnostic traces"):
        yield run_record_pair(
            teacher,
            student,
            record,
            run_config=run_config,
            model_config=model_config,
            metric_config=metric_config,
            quant_summary=quant_summary,
        )

