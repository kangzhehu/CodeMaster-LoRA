from transformers import AutoTokenizer, AutoModelForCausalLM


def generate_code(model_path:str, query:str) -> str:
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype="auto",
        device_map="auto",
        trust_remote_code=True
    )

    messages = [
        {"role": "system", "content": "You are a helpful coding assistant. Please use Markdown for all code blocks."},
        {"role": "user", "content": query}
    ]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,

    )

    terminators = [
        tokenizer.eos_token_id,
        tokenizer.convert_tokens_to_ids("<|im_end|>")
    ]
    model_inputs = tokenizer([text], return_tensors="pt").to(model.device)
    # print(model_inputs)
    generated_ids = model.generate(
        **model_inputs,
        max_new_tokens=512,
    )
    generated_ids = [
        output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
    ]

    response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
    print(response)
    return response

if __name__ == "__main__":
    generate_code("merged_model", "请帮我写一个排序代码")