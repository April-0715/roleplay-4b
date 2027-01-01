"""One response with a local base and a verified release adapter."""

import argparse
import os

from inference import _eos_ids, load_base_model
from workflow import ROOT, VERSIONS, check

os.environ.update(HF_HUB_OFFLINE="1", USE_HUB_KERNELS="NO")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("version", choices=VERSIONS)
    ap.add_argument("--model", required=True)
    ap.add_argument("--system", required=True)
    ap.add_argument("--text", required=True)
    ap.add_argument("--plain", action="store_true")
    args = ap.parse_args()
    folder = ROOT / "versions" / args.version
    check(args.version, folder / "adapter_model.safetensors")
    import torch
    from peft import PeftModel

    base, tok, _ = load_base_model(args.model)
    model = PeftModel.from_pretrained(base, str(folder), is_trainable=False).eval()
    messages = [
        {"role": "system", "content": args.system},
        {"role": "user", "content": args.text},
    ]
    if args.version.startswith("v0.4.0-") and not args.plain:
        from ablation.build import hinted

        messages = hinted({"prompt": messages})["prompt"]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    enc = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda")
    with torch.inference_mode():
        seq = model.generate(
            **enc,
            max_new_tokens=96,
            do_sample=False,
            temperature=None,
            top_p=None,
            top_k=None,
            pad_token_id=tok.pad_token_id,
            eos_token_id=_eos_ids(model, tok),
        )
    print(tok.decode(seq[0, enc.input_ids.shape[1] :], skip_special_tokens=True))


if __name__ == "__main__":
    main()
