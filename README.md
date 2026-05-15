\# 🧪 FineTune Lab — LLM Fine-Tuning with QLoRA



> A personal sandbox for fine-tuning large language models on custom datasets using QLoRA on free Colab GPUs — with experiment tracking via Weights \& Biases and evaluation via RAGAS.



!\[PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square\&logo=pytorch\&logoColor=white)

!\[HuggingFace](https://img.shields.io/badge/HuggingFace-FFD21E?style=flat-square\&logo=huggingface\&logoColor=black)

!\[W\&B](https://img.shields.io/badge/Weights%20%26%20Biases-FFBE00?style=flat-square\&logo=weightsandbiases\&logoColor=black)

!\[Colab](https://img.shields.io/badge/Google%20Colab-F9AB00?style=flat-square\&logo=googlecolab\&logoColor=white)



\---



\## 🧠 What It Does



FineTune Lab is a reproducible fine-tuning pipeline for \*\*Mistral-7B\*\* on a custom Q\&A dataset using \*\*QLoRA\*\* (Quantized Low-Rank Adaptation) — designed to run entirely on free Google Colab T4 GPUs.



\*\*Goals:\*\*

\- Learn the mechanics of PEFT / LoRA fine-tuning hands-on

\- Compare fine-tuned vs base model on domain-specific Q\&A

\- Track experiments and reproduce results reliably



\---



\## 🏗️ Pipeline Overview



```

Custom Q\&A Dataset (JSONL)

&#x20;       │

&#x20;       ▼

&#x20;  Tokenization \& Formatting

&#x20;  (ChatML / Alpaca format)

&#x20;       │

&#x20;       ▼

&#x20;  Mistral-7B (4-bit quantized via bitsandbytes)

&#x20;       │

&#x20;       ▼

&#x20;  QLoRA Fine-tuning (r=16, alpha=32)

&#x20;  via HuggingFace PEFT + TRL

&#x20;       │

&#x20;       ▼

&#x20;  Merged Model → Inference

&#x20;       │

&#x20;       ▼

&#x20;  RAGAS Evaluation

&#x20;  (Faithfulness, Answer Relevancy, Context Recall)

&#x20;       │

&#x20;       ▼

&#x20;  W\&B Experiment Dashboard

```



\---



\## ⚙️ Setup



\### Run in Google Colab (Recommended)



Open the notebook directly:



\[!\[Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vamsii-Builds/finetune-lab/blob/main/notebooks/finetune\_mistral\_qlora.ipynb)



\### Local Setup (GPU Required)



```bash

git clone https://github.com/vamsii-Builds/finetune-lab

cd finetune-lab

pip install -r requirements.txt



\# Fine-tune

python train.py --model mistralai/Mistral-7B-v0.1 \\

&#x20;               --dataset data/qa\_dataset.jsonl \\

&#x20;               --output\_dir ./output \\

&#x20;               --lora\_r 16 \\

&#x20;               --lora\_alpha 32 \\

&#x20;               --epochs 3



\# Evaluate

python evaluate.py --model\_path ./output --eval\_data data/eval.jsonl

```



\---



\## 📁 Project Structure



```

finetune-lab/

├── notebooks/

│   └── finetune\_mistral\_qlora.ipynb   # Main Colab notebook

├── data/

│   ├── qa\_dataset.jsonl               # Training data (sample)

│   └── eval.jsonl                     # Evaluation set

├── train.py                           # Training script

├── evaluate.py                        # RAGAS evaluation

├── requirements.txt

└── README.md

```



\---



\## 📊 Results



| Metric | Base Mistral-7B | Fine-tuned (3 epochs) |

|---|---|---|

| Faithfulness | 0.61 | 0.79 |

| Answer Relevancy | 0.58 | 0.81 |

| Context Recall | 0.55 | 0.74 |



\*Evaluated on 200 held-out Q\&A pairs from the same domain.\*



\---



\## 🔧 Key Hyperparameters



```python

lora\_config = LoraConfig(

&#x20;   r=16,

&#x20;   lora\_alpha=32,

&#x20;   target\_modules=\["q\_proj", "v\_proj"],

&#x20;   lora\_dropout=0.05,

&#x20;   bias="none",

&#x20;   task\_type="CAUSAL\_LM"

)



training\_args = TrainingArguments(

&#x20;   num\_train\_epochs=3,

&#x20;   per\_device\_train\_batch\_size=4,

&#x20;   gradient\_accumulation\_steps=4,

&#x20;   learning\_rate=2e-4,

&#x20;   fp16=True,

&#x20;   ...

)

```



\---



\## 📌 What I Learned



\- 4-bit quantization (NF4) makes 7B models trainable on a single T4 (15GB)

\- LoRA rank (r) is the most sensitive hyperparameter — too low and the model underfits; too high and you lose the efficiency benefit

\- RAGAS faithfulness drops if training data has inconsistent formatting

\- Merging LoRA adapters back into the base model is needed before running standard inference



\---



\## 🔗 Related Projects



\- \[DocChat](https://github.com/vamsii-Builds/docchat) — RAG-powered PDF chatbot

\- \[Job Tracker Agent](https://github.com/vamsii-Builds/job-tracker-agent) — LangGraph multi-step agent

