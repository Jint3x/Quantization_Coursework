"""CPU stand-in for vLLM (local test of quantlab.jobs.vllm_bench only): deterministic fake outputs."""
import types
__version__ = "0.34.0-fake"
LOG = {"generate_calls": 0, "gen_requests": 0, "ll_requests": 0}


class SamplingParams:
    def __init__(self, temperature=1.0, max_tokens=16, stop=None, prompt_logprobs=None, detokenize=True, **kw):
        self.temperature, self.max_tokens, self.stop, self.prompt_logprobs = temperature, max_tokens, stop, prompt_logprobs
        self.kw = kw


def TokensPrompt(prompt_token_ids):
    return {"prompt_token_ids": prompt_token_ids}


class LLM:
    def __init__(self, **kw):
        self.kw = kw
        self.llm_engine = types.SimpleNamespace(model_config=types.SimpleNamespace(
            quantization=kw.get("quantization") or "compressed-tensors", max_model_len=kw.get("max_model_len")))

    def generate(self, prompts, sampling_params=None, use_tqdm=False, lora_request=None):
        LOG["generate_calls"] += 1
        out = []
        for i, (p, sp) in enumerate(zip(prompts, sampling_params)):
            ids = p["prompt_token_ids"]
            if sp.prompt_logprobs:
                LOG["ll_requests"] += 1
                # log p(token) = -(token id % 7) / 3, the actual token always the most likely one
                pl = [None] + [{t: types.SimpleNamespace(logprob=-(t % 7) / 3), -1: types.SimpleNamespace(logprob=-50.0)}
                               for t in ids[1:]]
                out.append(types.SimpleNamespace(prompt_logprobs=pl, outputs=[types.SimpleNamespace(text="", token_ids=[0], finish_reason="length")]))
            else:
                LOG["gen_requests"] += 1
                cut = len(ids) % 3 == 0          # deterministic: about a third "hit the cap"
                n = sp.max_tokens if cut else 37
                text = ("Let me think step by step. " * 40) if cut else "Adding them gives 42. The answer is 42."
                out.append(types.SimpleNamespace(prompt_logprobs=None, outputs=[types.SimpleNamespace(
                    text=text, token_ids=list(range(n)), finish_reason="length" if cut else "stop")]))
        return out
