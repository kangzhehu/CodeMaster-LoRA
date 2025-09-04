
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
import argparse
import os


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model_path", type=str, default="Qwen/Qwen2.5-Coder-1.5B")
    parser.add_argument("--lora_path", type=str, default="results/final_checkpoint")
    parser.add_argument("--output_path", type=str, default="./merged_model")
    parser.add_argument("--hf_repo_id", type=str, default="TuNan52/LoRACoder",
                        help="Hugging Face Hub repository ID to push to (e.g., YourUsername/CodeMaster-Qwen1.5-7B)")
    args = parser.parse_args()

    print("Loading base model...")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model_path,
        dtype=torch.bfloat16,
        device_map="cpu",  # Load on CPU to save GPU memory
    )

    print("Loading LoRA adapter...")
    model_to_merge = PeftModel.from_pretrained(base_model, args.lora_path)

    print("Merging model...")
    merged_model = model_to_merge.merge_and_unload()

    print(f"Saving merged model to {args.output_path}...")
    merged_model.save_pretrained(args.output_path)

    tokenizer = AutoTokenizer.from_pretrained(args.base_model_path)
    tokenizer.save_pretrained(args.output_path)
    print("Tokenizer saved.")

    if args.hf_repo_id:
        print(f"Pushing model to Hugging Face Hub: {args.hf_repo_id}")
        # Make sure you are logged in: `huggingface-cli login`
        from huggingface_hub import HfApi
        api = HfApi(token="hf_xxxxx")    # 自己的hugging face的token hf_xxxxx
        api.upload_folder(
            folder_path=args.output_path,
            repo_id=args.hf_repo_id,
            repo_type="model",
        )
        print("Model successfully pushed to the Hub.")


if __name__ == "__main__":
    main()