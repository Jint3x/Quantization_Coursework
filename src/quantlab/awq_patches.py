"""Numerical fix for llm-compressor 0.15.0 AWQ on FP16 hardware (T4), plus diagnostics.

Problem seen in the pilot (runs/2026-12-07_04_pilot_gpu_2, granite-4.2-3b, FP16):
`AWQModifier._compute_loss` sums squared errors with
`F.mse_loss(fp16_batch, int_w_batch, reduction="sum")`. With FP16 inputs the result is an
FP16 scalar, which overflows to +inf above 65,504. In the last decoder layer the errors are
large enough that every grid-search candidate gave `inf`, and AWQ stopped with
"No finite loss was found in best scales grid search".

Fix: compute the same loss in FP32 (same formula, only the accumulation precision changes).
The patch also counts non-finite values in the reference (unquantized) outputs, to tell an
overflow of the loss apart from an overflow of the activations themselves.
"""
from __future__ import annotations

import torch

STATS: dict = {"calls": 0, "nonfinite_reference_values": 0, "nonfinite_quant_values": 0,
               "max_abs_reference": 0.0}


def apply() -> dict:
    """Replace AWQModifier._compute_loss with an FP32 copy of the same computation (v0.15.0)."""
    from llmcompressor.core import active_session  # noqa: PLC0415
    from llmcompressor.modifiers.transform.awq import base  # noqa: PLC0415

    def _compute_loss_fp32(self, fp16_outputs, int_w_outputs) -> float:
        STATS["calls"] += 1
        session = active_session()
        loss_masks = session.state.loss_masks if session.state else None
        device = fp16_outputs[0].device
        loss = torch.tensor(0.0, device=device, dtype=torch.float32)
        num_elements = torch.tensor(0, device=device)
        for batch_idx, (ref, q) in enumerate(zip(fp16_outputs, int_w_outputs)):
            ref = ref.float()                       # one batch at a time: bounded extra memory
            q = q.to(ref.device).float()
            bad_ref = int((~torch.isfinite(ref)).sum())
            STATS["nonfinite_reference_values"] += bad_ref
            STATS["nonfinite_quant_values"] += int((~torch.isfinite(q)).sum())
            if ref.numel():
                STATS["max_abs_reference"] = max(STATS["max_abs_reference"],
                                                 float(torch.nan_to_num(ref, posinf=0, neginf=0).abs().max()))
            loss_mask = loss_masks[batch_idx] if loss_masks else None
            if loss_mask is not None:
                m = loss_mask.to(ref.device) == 1
                ref, q = ref[m], q[m]
            loss += torch.nn.functional.mse_loss(ref, q, reduction="sum")
            num_elements += ref.numel()
            del ref, q
        if base.is_distributed():
            loss, num_elements = base._allreduce_data_sum([loss, num_elements])
        return (loss / num_elements).item()

    base.AWQModifier._compute_loss = _compute_loss_fp32
    return {"patched": "AWQModifier._compute_loss: same MSE, accumulated in float32 per batch"}
