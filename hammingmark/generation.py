# Copyright 2024 THU-BPM MarkLLM.
# SPDX-License-Identifier: Apache-2.0
"""Hugging Face causal-LM adapter; unused by text-only detection."""


class SentenceGenerator:
    def __init__(self, model, tokenizer, min_new_tokens=200, max_new_tokens=210,
                 temperature=1.0, top_p=1.0, top_k=50, no_repeat_ngram_size=4,
                 use_chat_template=False, system_prompt=""):
        if not 0 <= min_new_tokens <= max_new_tokens or max_new_tokens <= 0:
            raise ValueError("Require 0 <= min_new_tokens <= max_new_tokens and max_new_tokens > 0")
        if temperature <= 0 or not 0 < top_p <= 1 or top_k < 0 or no_repeat_ngram_size < 0:
            raise ValueError("Invalid decoding parameters")
        self.model, self.tokenizer = model, tokenizer
        self.min_new_tokens, self.max_new_tokens = min_new_tokens, max_new_tokens
        self.use_chat_template, self.system_prompt = use_chat_template, system_prompt
        self.decoding = {
            "do_sample": True,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "no_repeat_ngram_size": no_repeat_ngram_size,
            "pad_token_id": tokenizer.pad_token_id,
            "remove_invalid_values": True,
            "renormalize_logits": True,
        }

    def count_tokens(self, text):
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def sample_sentence(self, prompt, sentences, max_new_tokens, min_new_tokens):
        import torch

        continuation = " ".join(sentences)
        if self.use_chat_template:
            messages = []
            if self.system_prompt:
                messages.append({"role": "system", "content": self.system_prompt})
            messages.append({"role": "user", "content": prompt})
            if continuation:
                messages.append({"role": "assistant", "content": continuation + " "})
            context = self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=not bool(continuation),
                continue_final_message=bool(continuation),
            )
        else:
            context = prompt.rstrip()
            if context and context[-1] not in ".!?;:。！？":
                context += "."
            if continuation:
                context += " " + continuation
        encoded = self.tokenizer(context, return_tensors="pt",
                                 add_special_tokens=not self.use_chat_template)
        device = self.model.get_input_embeddings().weight.device
        encoded = {key: value.to(device) for key, value in encoded.items()}
        prompt_length = encoded["input_ids"].shape[1]
        limit = getattr(self.model.config, "max_position_embeddings", None)
        if limit and prompt_length + max_new_tokens > limit:
            raise ValueError(f"Context needs {prompt_length + max_new_tokens} tokens, model limit is {limit}; "
                             "shorten the dataset prompt or generation length")
        with torch.inference_mode():
            output = self.model.generate(
                **encoded, **self.decoding, max_new_tokens=max_new_tokens,
                min_new_tokens=min_new_tokens,
            )
        return self.tokenizer.decode(output[0, prompt_length:], skip_special_tokens=True).strip()


def load_generator(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    options = {"trust_remote_code": args.trust_remote_code,
               "local_files_only": args.local_files_only}
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, **options)
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("Tokenizer must define a pad token or an EOS token")
        tokenizer.pad_token = tokenizer.eos_token
    dtype = "auto" if args.torch_dtype == "auto" else getattr(torch, args.torch_dtype)
    model_options = {**options, "dtype": dtype}
    if args.device_map:
        model_options["device_map"] = args.device_map
    model = AutoModelForCausalLM.from_pretrained(args.model_path, **model_options)
    if not args.device_map:
        model.to(args.device)
    model.eval()
    return SentenceGenerator(
        model, tokenizer, args.min_new_tokens, args.max_new_tokens,
        args.temperature, args.top_p, args.top_k, args.no_repeat_ngram_size,
        args.use_chat_template, args.system_prompt,
    )
