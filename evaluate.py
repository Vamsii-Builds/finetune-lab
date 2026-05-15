from ragas import evaluate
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
