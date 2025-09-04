import os
import json
import logging
import random
from datasets import load_dataset
from tqdm import tqdm

# --- 配置 ---
# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
# 获取当前脚本所在目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 构造目标文件路径
output_path = os.path.join(BASE_DIR,".." ,"data")

# 配置你想要训练的语言 (必须是 CodeSearchNet 支持的)
TARGET_LANGUAGES = ['python']
# CodeSearchNet 语言名称到友好名称的映射
LANG_NAME_MAP = {
    'python': 'Python',
}


class DataProcessor:
    """
    - 从 CodeAlpaca 获取代码生成任务。
    - 从 CodeSearchNet 获取多种语言的代码解释任务。
    """
    def __init__(self, train_output_path: str, test_output_path: str):
        self.train_output_path = train_output_path
        self.test_output_path = test_output_path
        os.makedirs(os.path.dirname(train_output_path), exist_ok=True)

    def _process_code_alpaca(self, split: str):
        """处理 HuggingFaceH4/CodeAlpaca_20K 数据集的指定 split。"""
        logging.info(f"Processing CodeAlpaca '{split}' split...")
        try:
            dataset = load_dataset("HuggingFaceH4/CodeAlpaca_20K", split=split)
            processed = []
            for item in tqdm(dataset, desc=f"Alpaca ({split})"):
                if item.get('prompt') and item.get('completion'):
                    processed.append({
                        "task_type": "generation",  # 添加任务类型元数据
                        "instruction": item['prompt'].strip(),
                        "input": "",
                        "output": item['completion'].strip()
                    })
            return processed
        except Exception as e:
            logging.error(f"Failed to process CodeAlpaca '{split}': {e}")
            return []

    def _process_code_search_net(self, language: str, split: str, local_path: str):
        """处理 CodeSearchNet 指定语言和 split 的数据。"""
        logging.info(f"Processing CodeSearchNet for {language} '{split}' split...")
        target_dir = os.path.join(local_path, language, "final", "jsonl")
        if not os.path.isdir(target_dir):
            logging.error(f"Target data directory not found: {target_dir}")
            logging.error("Please ensure you have unzipped the data and provided the correct root path.")
            return []
        try:
            dataset = load_dataset("json", data_dir=target_dir, split=split)

            lang_name = LANG_NAME_MAP.get(language, language.capitalize())
            instruction_template = (
                f"Please provide a clear and concise explanation for the following {lang_name} code snippet. "
                "Describe its purpose, parameters, and what it returns."
            )
            processed = []
            for i, item in enumerate(tqdm(dataset, desc=f"CSN {language} ({split})")):
                docstring = item.get('docstring', '').strip()
                code = item.get('code', '').strip()

                # --- 调试结束 ---
                if docstring and code and len(docstring)>20:
                    processed.append({
                        "task_type": "explanation",  # 添加任务类型元数据
                        "instruction": instruction_template,
                        "input": code,
                        "output": docstring
                    })
            return processed
        except Exception as e:
            logging.error(f"Failed to process CodeSearchNet {language} '{split}': {e}", exc_info=True)
            return []

    def process_and_save(self):
        """主流程：处理所有配置的数据集和语言，并保存为独立的训练/测试文件。"""
        all_train_samples = []
        all_test_samples = []

        # 1. 处理 CodeAlpaca
        all_train_samples.extend(self._process_code_alpaca('train'))
        all_test_samples.extend(self._process_code_alpaca('test'))

        # 2. 循环处理 CodeSearchNet 的每种目标语言
        for lang in TARGET_LANGUAGES:
            all_train_samples.extend(self._process_code_search_net(lang, 'train', output_path))
            all_test_samples.extend(self._process_code_search_net(lang, 'test',  output_path))

        # 3. 打乱数据，确保模型训练时任务是混合的
        random.shuffle(all_train_samples)
        random.shuffle(all_test_samples)

        logging.info(f"Total processed train samples: {len(all_train_samples)}")
        logging.info(f"Total processed test samples: {len(all_test_samples)}")

        # 4. 保存文件
        try:
            with open(self.train_output_path, 'w', encoding='utf-8') as f:
                for sample in all_train_samples:
                    f.write(json.dumps(sample, ensure_ascii=False) + '\n')
            logging.info(f"Train dataset saved to {self.train_output_path}")

            with open(self.test_output_path, 'w', encoding='utf-8') as f:
                for sample in all_test_samples:
                    f.write(json.dumps(sample, ensure_ascii=False) + '\n')
            logging.info(f"Test dataset saved to {self.test_output_path}")
        except IOError as e:
            logging.error(f"Failed to write output files: {e}")


if __name__ == "__main__":
    processor = DataProcessor(
        train_output_path=os.path.join(output_path,"processed_train.jsonl"),
        test_output_path=os.path.join(output_path,"processed_test.jsonl")
    )
    processor.process_and_save()


