"""Load Qwen3-8B in 4-bit and measure generation throughput on a CUDA GPU."""
import argparse
import json
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-8B")
    parser.add_argument("--warmup-tokens", type=int, default=16)
    parser.add_argument("--measure-tokens", type=int, default=128)
    parser.add_argument("--output", default="reports/week-01-qwen-benchmark.json")
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU not available. Run this script in a Kaggle or Colab GPU runtime.")

    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        quantization_config=quantization,
        device_map="auto",
        torch_dtype=torch.float16,
    )
    model.eval()
    model_load_seconds = time.perf_counter() - started
    quantizer = getattr(model, "hf_quantizer", None)
    quantizer_config = getattr(quantizer, "quantization_config", None)
    is_four_bit = bool(getattr(model, "is_loaded_in_4bit", False)) or bool(
        getattr(quantizer_config, "load_in_4bit", False)
    )
    if not is_four_bit:
        raise RuntimeError("The loaded model did not confirm 4-bit quantization.")

    prompt = "Explain reciprocal rank fusion in one short paragraph."
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        model.generate(
            **inputs,
            max_new_tokens=args.warmup_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        generation_started = time.perf_counter()
        output = model.generate(
            **inputs,
            max_new_tokens=args.measure_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )
        torch.cuda.synchronize()
        generation_seconds = time.perf_counter() - generation_started

    generated_tokens = int(output.shape[-1] - inputs["input_ids"].shape[-1])
    result = {
        "model": args.model,
        "quantization": "bitsandbytes NF4 4-bit with double quantization",
        "four_bit_load_confirmed": is_four_bit,
        "gpu_name": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "model_load_seconds": round(model_load_seconds, 3),
        "prompt_tokens": int(inputs["input_ids"].shape[-1]),
        "requested_new_tokens": args.measure_tokens,
        "generated_tokens": generated_tokens,
        "generation_seconds": round(generation_seconds, 3),
        "tokens_per_second": round(generated_tokens / generation_seconds, 3),
        "peak_gpu_memory_gib": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3),
    }
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
