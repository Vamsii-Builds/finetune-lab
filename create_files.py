# -*- coding: utf-8 -*-
files = {
'requirements.txt': '''torch
transformers
peft
bitsandbytes
datasets
accelerate
wandb
ragas
trl
sentencepiece
''',
'train.py': '''from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer
from datasets import load_dataset
import argparse

def train(model_name, dataset_path, output_dir, lora_r, lora_alpha, epochs):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, load_in_4bit=True)
    lora_config = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )
    model = get_peft_model(model, lora_config)
    dataset = load_dataset("json", data_files=dataset_path)
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        fp16=True,
        logging_steps=10,
        save_strategy="epoch"
    )
    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset["train"],
        args=training_args
    )
    trainer.train()
    model.save_pretrained(output_dir)
    print("Training complete!")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="mistralai/Mistral-7B-v0.1")
    parser.add_argument("--dataset", default="data/qa_dataset.jsonl")
    parser.add_argument("--output_dir", default="./output")
    parser.add_argument("--lora_r", type=int, default=16)
    parser.add_argument("--lora_alpha", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=3)
    args = parser.parse_args()
    train(args.model, args.dataset, args.output_dir, args.lora_r, args.lora_alpha, args.epochs)
''',
'evaluate.py': '''from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_recall
from datasets import Dataset
import json
import argparse

def run_eval(model_path, eval_data_path):
    with open(eval_data_path) as f:
        data = [json.loads(line) for line in f]
    dataset = Dataset.from_list(data)
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_recall]
    )
    print("Evaluation Results:")
    print(result)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="./output")
    parser.add_argument("--eval_data", default="data/eval.jsonl")
    args = parser.parse_args()
    run_eval(args.model_path, args.eval_data)
''',
'data/qa_dataset.jsonl': '''{"question": "What is QLoRA?", "answer": "QLoRA is a method for fine-tuning large language models using quantization and low-rank adapters to reduce memory usage."}
{"question": "What is LoRA?", "answer": "LoRA is a parameter-efficient fine-tuning technique that adds trainable low-rank matrices to transformer layers."}
{"question": "What is PEFT?", "answer": "PEFT stands for Parameter Efficient Fine-Tuning, a library for fine-tuning large models with minimal trainable parameters."}
''',
'data/eval.jsonl': '''{"question": "What is QLoRA?", "answer": "QLoRA is a quantized low-rank adaptation method for fine-tuning LLMs.", "contexts": ["QLoRA combines quantization with LoRA for memory efficient fine-tuning."]}
{"question": "What is LoRA?", "answer": "LoRA adds low-rank matrices to transformer layers for efficient fine-tuning.", "contexts": ["LoRA is a parameter efficient fine-tuning technique."]}
''',
'.gitignore': '''.env
__pycache__/
*.pyc
output/
venv/
.DS_Store
'''
}

for path, content in files.items():
    with open(path, 'w', encoding='utf-8') as f:
        f.write(content)
    print(f"Created {path}")

print("All files created!")