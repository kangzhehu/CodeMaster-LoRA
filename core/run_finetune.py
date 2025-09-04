import os
import torch
from datasets import load_dataset, Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    HfArgumentParser,
    logging,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
from dataclasses import dataclass, field
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
BASE_DIR =os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")

@dataclass
class ModelArguments:
    model_name_or_path: str = field(default="Qwen/Qwen2.5-Coder-1.5B", metadata={"help": "预训练模型路径"})


@dataclass
class DataArguments:
    # 默认指向我们新生成的训练文件
    data_path: str = field(default=os.path.join(BASE_DIR, "data", "processed_train.jsonl"), metadata={"help": "训练数据路径"})


@dataclass
class TrainingCustomArguments(SFTConfig):
    output_dir: str = field(default=os.path.join(BASE_DIR,"results"), metadata={"help": "模型输出和检查点目录"})
    num_train_epochs: int = field(default=3, metadata={"help": "训练轮次"})
    per_device_train_batch_size: int = field(default=4, metadata={"help": "每个设备的批处理大小"})
    gradient_accumulation_steps: int = field(default=2, metadata={"help": "梯度累积步数"})
    learning_rate: float = field(default=2e-4, metadata={"help": "学习率"})
    weight_decay: float = field(default=0.001, metadata={"help": "权重衰减"})
    optim: str = field(default="paged_adamw_32bit", metadata={"help": "优化器类型"})
    lr_scheduler_type: str = field(default="cosine", metadata={"help": "学习率调度器"})
    max_steps: int = field(default=-1, metadata={"help": "最大训练步数"})
    warmup_ratio: float = field(default=0.03, metadata={"help": "预热比例"})
    logging_steps: int = field(default=25, metadata={"help": "日志记录步数"})
    max_length: int = field(default=2048, metadata={"help": "最大序列长度"})
    bf16: bool = field(default=True, metadata={"help": "是否使用bf16"})
    use_qlora: bool = field(default=True, metadata={"help": "是否使用QLoRA"})
    # --- 开启并配置评估策略 ---
    eval_strategy: str = field(default="steps", metadata={"help": "评估策略 (steps or epoch)"})
    save_strategy:str = field(default="steps", metadata={"help": "保存策略(steps or epoch)"})
    eval_steps: int = field(default=100, metadata={"help": "评估步数，与保存步数对齐以便观察"})
    save_steps: int = field(default=100, metadata={"help": "模型保存步数"})
    save_total_limit: int = field(default=3, metadata={"help": "最多保存几个检查点"})
    load_best_model_at_end: bool = field(default=True, metadata={"help": "训练结束时加载最优模型"})


def create_and_prepare_model(model_args: ModelArguments, training_args: TrainingCustomArguments):
    """创建并准备模型和分词器 """
    # 1. QLoRA 配置
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,  # 4位量化
        bnb_4bit_quant_type="nf4",  # 使用NF4量化类型
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True, # 双重量化，进一步压缩
    ) if training_args.use_qlora else None
    # 2. 加载模型
    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        quantization_config=bnb_config,
        device_map="auto",
        attn_implementation="flash_attention_2",
        dtype=torch.bfloat16,
    )
    model.config.use_cache = False

    # 3. 加载分词器
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = tokenizer.pad_token_id
    # 准备模型进行k-bit训练
    if training_args.use_qlora:
        model = prepare_model_for_kbit_training(model)


    return model, tokenizer


def main():
    # HuggingFace 提供的参数解析器，用于处理命令行参数
    parser = HfArgumentParser((ModelArguments, DataArguments, TrainingCustomArguments))
    # 解析命令行参数并填充到对应的数据类中,如果命令行没有提供某个参数，就使用数据类中定义的默认值, 返回三个填充好的数据类实例
    model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    model, tokenizer = create_and_prepare_model(model_args, training_args)
    bf16_found = False
    for name, param in model.named_parameters():
        if param.requires_grad and "embed" in name and param.dtype == torch.float32:
            print(f"Found fp32 parameter in embeddings: {name}. Casting to bfloat16.")
            param.data = param.data.to(torch.bfloat16)
            bf16_found = True

    if not bf16_found:
        print("All embedding parameters seem to be in the correct dtype. No casting needed.")
    # 加载数据集并分割为训练集和验证集
    dataset = load_dataset("json", data_files=data_args.data_path, split="train")
    split_dataset = dataset.train_test_split(test_size=0.05, shuffle=True, seed=42)
    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]

    def formatting_func(example):
        messages = [
            {"role": "system", "content": "You are a helpful multi-language coding assistant."},    # 系统提示，作为上下文，不计算损失
            {"role": "user", "content": f"{example['instruction']}\n{example['input']}"},   # 用户输入，不计入损失
            {"role": "assistant", "content": example['output']}     # 助手回复，计算损失，这是模型要学习生成的部分
        ]
        # 使用 tokenizer.apply_chat_template 来创建格式化的字符串
        return tokenizer.apply_chat_template(messages, tokenize=False)

    peft_config = LoraConfig(
        r=8, # LoRA秩
        lora_alpha=16, # LoRA缩放参数
        lora_dropout=0.1,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        task_type="CAUSAL_LM",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
        formatting_func=formatting_func,
    )

    trainer.train()

    final_model_path = os.path.join(training_args.output_dir, "final_checkpoint")
    trainer.save_model(final_model_path)
    logging.info(f"Final model saved to {final_model_path}")


if __name__ == "__main__":
    main()
