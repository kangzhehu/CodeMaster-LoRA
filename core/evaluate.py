
import os
import json
import torch
import argparse
import evaluate as hf_evaluate
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from codebleu import calc_codebleu  # 导入CodeBLEU计算函数
BASE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

def load_and_prepare_model(base_model_path, lora_path):
    """加载基础模型并合并LoRA权重"""
    tokenizer = AutoTokenizer.from_pretrained(base_model_path)
    model = AutoModelForCausalLM.from_pretrained(
        base_model_path,
        dtype=torch.bfloat16,
        device_map="auto",
        attn_implementation="flash_attention_2"
    )
    model = PeftModel.from_pretrained(model, lora_path)
    model = model.merge_and_unload()
    model.eval()
    return tokenizer, model


def load_and_filter_dataset(data_path):
    """加载数据集并按任务类型分离"""
    with open(data_path, 'r', encoding='utf-8') as f:
        dataset = [json.loads(line) for line in f]

    generation_samples = [item for item in dataset if item.get('task_type') == 'generation' and "def" in item.get('output') ]
    explanation_samples = [item for item in dataset if item.get('task_type') == 'explanation']

    print(f"Loaded {len(dataset)} total samples.")
    print(f"Found {len(generation_samples)} generation samples and {len(explanation_samples)} explanation samples.")

    return generation_samples, explanation_samples


def generate_predictions(tokenizer, model, samples):
    """为给定的样本生成预测"""
    predictions, references = [], []
    for item in tqdm(samples, desc="Generating Predictions"):
        messages = [{"role": "user", "content": f"{item['instruction']}\n{item['input']}"}]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

        with torch.no_grad():
            outputs = model.generate(
                **inputs, max_new_tokens=1024, eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id
            )

        response_ids = outputs[0][inputs.input_ids.shape[1]:]
        prediction = tokenizer.decode(response_ids, skip_special_tokens=True)

        predictions.append(prediction)
        references.append(item['output'])
    return predictions, references


def main():
    parser = argparse.ArgumentParser(description="Task-aware evaluation of a fine-tuned model.")
    parser.add_argument("--base_model_path", type=str, default="Qwen/Qwen2.5-Coder-1.5B")
    parser.add_argument("--lora_path", type=str, required=True, help="Path to LoRA adapter.")
    parser.add_argument("--data_path", type=str, default="data/processed_test.jsonl", help="Path to the test data.")
    args = parser.parse_args()

    tokenizer, model = load_and_prepare_model(args.base_model_path, args.lora_path)
    gen_samples, exp_samples = load_and_filter_dataset(args.data_path)

    results = {}

    # --- 1. 评估代码生成任务 ---
    if gen_samples:
        print("\n--- Evaluating Code Generation Task ---")
        gen_preds, gen_refs = generate_predictions(tokenizer, model, gen_samples)

        # 计算 BLEU
        bleu_metric = hf_evaluate.load("sacrebleu")
        bleu_score = bleu_metric.compute(predictions=gen_preds, references=[[r] for r in gen_refs])

        # 计算 CodeBLEU
        # 注意：CodeBLEU 需要 preds 和 refs 都是列表的列表，并且需要指定语言
        codebleu_score = calc_codebleu(
            references=[[r] for r in gen_refs],
            predictions=[[p] for p in gen_preds],
            lang="python", weights=(0.25, 0.25, 0.25, 0.25)
        )

        results["generation"] = {
            "BLEU": round(bleu_score['score'], 2),
            "CodeBLEU": round(codebleu_score['codebleu'] * 100, 2),
            "CodeBLEU_details": codebleu_score
        }

    # --- 2. 评估代码解释任务 ---
    if exp_samples:
        print("\n--- Evaluating Code Explanation Task ---")
        exp_preds, exp_refs = generate_predictions(tokenizer, model, exp_samples)

        # 计算 ROUGE
        rouge_metric = hf_evaluate.load("rouge")
        rouge_score = rouge_metric.compute(predictions=exp_preds, references=exp_refs)

        results["explanation"] = {
            "ROUGE-1": round(rouge_score['rouge1'] * 100, 2),
            "ROUGE-2": round(rouge_score['rouge2'] * 100, 2),
            "ROUGE-L": round(rouge_score['rougeL'] * 100, 2),
        }

    # --- 3. 打印总评估报告 ---
    print("\n\n" + "=" * 50)
    print(" " * 15 + "OVERALL EVALUATION REPORT")
    print("=" * 50)

    if "generation" in results:
        print("\n[Code Generation Performance]")
        print(f"  BLEU Score: {results['generation']['BLEU']}")
        print(f"  CodeBLEU Score: {results['generation']['CodeBLEU']}")
        print(f"    - N-gram match: {results['generation']['CodeBLEU_details']['ngram_match_score']:.4f}")
        print(f"    - Weighted N-gram: {results['generation']['CodeBLEU_details']['weighted_ngram_match_score']:.4f}")
        print(f"    - Syntax (AST) match: {results['generation']['CodeBLEU_details']['syntax_match_score']:.4f}")
        print(f"    - Dataflow match: {results['generation']['CodeBLEU_details']['dataflow_match_score']:.4f}")

    if "explanation" in results:
        print("\n[Code Explanation Performance]")
        print(f"  ROUGE-1 (Recall): {results['explanation']['ROUGE-1']}")
        print(f"  ROUGE-2 (Recall): {results['explanation']['ROUGE-2']}")
        print(f"  ROUGE-L (Recall): {results['explanation']['ROUGE-L']}")

    print("\n" + "=" * 50)


if __name__ == "__main__":
    main()
