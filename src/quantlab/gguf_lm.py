"""lm-eval model for GGUF files served by llama-server, with chat-template support.

lm-eval's own `gguf` model (lm_eval/models/gguf.py) needs the fix of lm-eval PR #4012
(commit ad8737ae, after v0.4.13) to score log-likelihoods with modern llama-server, and it has
no chat-template support at all (base `LM.apply_chat_template` raises). GSM8K is run with the
chat template and thinking disabled (D10), so this subclass renders chat prompts with the HF
tokenizer of the original model - the same call that lm-eval's vLLM model makes
(`VLLM.apply_chat_template` at ad8737ae), so prompts are identical for all three models.

The rendered prompt is sent to llama-server as text; the server parses special tokens
(<|im_start|> ...) itself. tests/test_gguf_lmeval_cpu.py checks that the server's token ids
equal the HF tokenizer's ids for such prompts and that no BOS is added (D16).

Scheduling of log-likelihood requests (`group_slots=True`, default): lm-eval's GGUFLM pins every
(context, continuation) pair of one question to one server slot, but hands consecutive pairs to
different worker threads, so the workers mostly wait on the same slot (and evict each other's
cached prompt). Measured in Step 5b on the T4: 2 slots overlapped only ~1.08x. Here each worker
owns one slot and takes whole questions (all pairs that share the context) from a shared queue.
Every pair is still scored by lm-eval's own `_loglikelihood_one`; only who runs it, and when,
changes. `group_slots=False` restores lm-eval's scheduling.

Generation metadata: lm-eval keeps only the text of a completion. For the GSM8K truncation rate
(responses that hit max_gen_toks) `gen_meta` records, per prompt (SHA-1 of the prompt text), the
server's finish_reason ("length" = cut off) and the number of generated tokens.

Tokens that end inside a UTF-8 character (2026-12-08, Step 6 run 1): when the forced token is the
first byte of a multi-byte character (in HellaSwag: id 2188 = " " + 0xC2, e.g. the start of "¼"),
llama-server holds it back as incomplete UTF-8 and never records its probabilities, so the answer
has `logprobs: null` (server-context.cpp: `if (!incomplete) slot.add_token(result)`; the OAI
response then sets logprobs to null). lm-eval crashed on it (HellaSwag lost at pair 3,972 / 4,000).
Such a request fails the same way every time. Fallback: force a plain ASCII token instead and read
the target's log-probability from the full, unbiased probability list of the same position
(`logprobs` = 2^20, capped by the server at the vocabulary size; the list is computed from the raw logits, before the logit bias).
Every fallback is recorded in `score_fallbacks`. tests/test_gguf_utf8_fallback_cpu.py checks that
the fallback gives exactly the normal value for ordinary tokens and works for the 0xC2 token.
"""
from __future__ import annotations

import hashlib
import threading
from concurrent.futures import ThreadPoolExecutor

from lm_eval.api.registry import register_model
from lm_eval.models.gguf import GGUFLM
from tqdm import tqdm


@register_model("gguf-chat")
class GGUFChatLM(GGUFLM):
    def __init__(self, base_url=None, tokenizer=None, enable_thinking=False, group_slots=True, **kwargs):
        super().__init__(base_url=base_url, **kwargs)
        self.group_slots = group_slots in (True, "True", "true", 1, "1")
        self.gen_meta: dict[str, dict] = {}
        self.score_fallbacks: list[dict] = []
        self._safe_token = None
        self._meta_lock = threading.Lock()
        assert tokenizer, "pass tokenizer=<HF model dir or repo> for the chat template"
        from transformers import AutoTokenizer  # noqa: PLC0415

        self.hf_tokenizer = AutoTokenizer.from_pretrained(tokenizer)
        self.enable_thinking = enable_thinking

    def apply_chat_template(self, chat_history: list[dict[str, str]], add_generation_prompt: bool = True) -> str:
        # identical arguments to lm_eval.models.vllm_causallms.VLLM.apply_chat_template (ad8737ae)
        return self.hf_tokenizer.apply_chat_template(
            chat_history,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            continue_final_message=not add_generation_prompt,
            enable_thinking=self.enable_thinking,
        )

    @property
    def tokenizer_name(self) -> str:
        return self.hf_tokenizer.name_or_path.replace("/", "__")

    def chat_template(self, chat_template: bool | str = False) -> str | None:
        return self.hf_tokenizer.chat_template if chat_template else None

    def loglikelihood(self, requests, disable_tqdm: bool = False):
        if not self.group_slots or not requests:
            return super().loglikelihood(requests, disable_tqdm)
        args = [r.args for r in requests]
        groups: list[list[int]] = []
        prev = object()
        for i, (context, _) in enumerate(args):
            if context != prev:
                groups.append([])
                prev = context
            groups[-1].append(i)
        out: list = [None] * len(args)
        nxt = iter(groups)
        lock = threading.Lock()
        bar = tqdm(total=len(args), disable=disable_tqdm)

        def worker(slot: int) -> None:
            while True:
                with lock:
                    g = next(nxt, None)
                if g is None:
                    return
                for i in g:
                    out[i] = self._loglikelihood_one((args[i], slot))
                with lock:
                    bar.update(len(g))

        n = max(1, min(self._resolve_parallel(), len(groups)))
        with ThreadPoolExecutor(max_workers=n) as ex:
            for f in [ex.submit(worker, w) for w in range(n)]:
                f.result()
        bar.close()
        return out

    def _score_position(self, prompt_ids, target_id, id_slot=None):
        try:
            return super()._score_position(prompt_ids, target_id, id_slot=id_slot)
        except (RuntimeError, AttributeError, TypeError) as e:
            lp, greedy = self._score_from_full_list(prompt_ids, target_id, id_slot)
            with self._meta_lock:
                self.score_fallbacks.append({"slot": id_slot, "target_id": target_id, "prompt_tokens": len(prompt_ids),
                                             "first_error": repr(e)[:200], "logprob": lp, "is_greedy": greedy})
            return lp, greedy

    def _score_from_full_list(self, prompt_ids, target_id, id_slot=None):
        """Log-probability of `target_id` after `prompt_ids` from the unbiased full-vocabulary list,
        with a plain ASCII token forced as the generated one (it is always reported)."""
        if self._safe_token is None:
            self._safe_token = self._tokenize(" the", add_special=False)[0]
        safe = self._safe_token if target_id != self._safe_token else self._tokenize(" a", add_special=False)[0]
        request = {"prompt": prompt_ids, "temperature": 0, "max_tokens": 1, "logprobs": 1 << 20,
                   "logit_bias": [[safe, 100]]}
        if id_slot is not None:
            request["id_slot"] = id_slot
        response = self._post_with_retries(self.completions_url, request)
        entry = response["choices"][0]["logprobs"]["content"][0]
        top = entry.get("top_logprobs") or []
        match = [t for t in top if t.get("id") == target_id]
        if not match:
            raise RuntimeError(f"target {target_id} not in the full list ({len(top)} entries)")
        best = max(top, key=lambda t: t["logprob"])
        return match[0]["logprob"], best.get("id") == target_id

    def gguf_completion(self, context, continuation=None, stop=None, max_tokens=None, id_slot=None, **kwargs):
        # used by lm-eval only for generation (scoring posts its own requests in _score_position)
        resp = super().gguf_completion(context, continuation, stop, max_tokens, id_slot, **kwargs)
        if resp and resp.get("choices"):
            usage = resp.get("usage") or {}
            with self._meta_lock:
                self.gen_meta[prompt_key(context)] = {
                    "finish_reason": resp["choices"][0].get("finish_reason"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "prompt_tokens": usage.get("prompt_tokens"), "max_tokens": max_tokens}
        return resp


def prompt_key(prompt) -> str:
    return hashlib.sha1(str(prompt).encode("utf-8")).hexdigest()
