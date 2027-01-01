from pathlib import Path


def _load_causal_lm(model_path, bnb_config, torch, AutoModelForCausalLM):
    """兼容 transformers 4.x(torch_dtype) 与 5.x(dtype) 的加载封装。"""
    common = dict(
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=False,
    )
    try:
        return AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch.bfloat16, **common
        )
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, **common
        )


def load_base_model(model_path):
    """以 NF4 double quant + bf16 计算精度加载底模，返回 (model, tokenizer, meta)。"""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not Path(model_path).is_dir():
        raise FileNotFoundError(f"底模目录不存在: {model_path}")

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    model = _load_causal_lm(model_path, bnb_config, torch, AutoModelForCausalLM)
    model.eval()
    model.config.use_cache = True

    cuda_ok = torch.cuda.is_available()
    device_name = torch.cuda.get_device_name(0) if cuda_ok else "cpu"
    meta = {
        "quantization": {
            "load_in_4bit": True,
            "bnb_4bit_quant_type": "nf4",
            "bnb_4bit_use_double_quant": True,
            "bnb_4bit_compute_dtype": "bfloat16",
        },
        "torch_dtype": "bfloat16",
        "cuda_available": cuda_ok,
        "device": device_name,
        "torch_version": torch.__version__,
    }
    return model, tokenizer, meta


def _eos_ids(model, tokenizer):
    eos = model.generation_config.eos_token_id
    if eos is None:
        eos = tokenizer.eos_token_id
    if eos is None:
        eos = []
    elif isinstance(eos, int):
        eos = [eos]
    else:
        eos = list(eos)
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in eos:
        eos.append(tokenizer.eos_token_id)
    return eos


def clean_reply(text):
    for stop in ("<|im_end|>", "<|im_start|>", "<|endoftext|>"):
        if stop in text:
            text = text.split(stop)[0]
    return text.strip()
