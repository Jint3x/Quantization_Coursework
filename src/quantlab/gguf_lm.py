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
"""
from __future__ import annotations

from lm_eval.api.registry import register_model
from lm_eval.models.gguf import GGUFLM


@register_model("gguf-chat")
class GGUFChatLM(GGUFLM):
    def __init__(self, base_url=None, tokenizer=None, enable_thinking=False, **kwargs):
        super().__init__(base_url=base_url, **kwargs)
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
