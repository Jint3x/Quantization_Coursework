from transformers import AutoTokenizer
def get_tokenizer(name, **kw):
    return AutoTokenizer.from_pretrained(name)
