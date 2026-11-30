
# Lab 04 – Fine-Tuning a Small Language Model Using LoRA

## Overview

This lab demonstrates parameter-efficient fine-tuning of a small instruction-tuned language model using Low-Rank Adaptation (LoRA).

The selected model is **HuggingFaceTB/SmolLM2-360M-Instruct**, fine-tuned using a custom question-answering dataset for a fictional computer shop named **TechPoint**.

The goal is to investigate how fine-tuning can adapt a pretrained language model to a specialized domain while updating only a small proportion of its parameters.

## Objectives

- Set up the required fine-tuning libraries.
- Verify GPU availability in Google Colab.
- Load a pretrained instruction-tuned language model and tokenizer.
- Create and preprocess a domain-specific Q&A dataset.
- Configure LoRA using PEFT.
- Fine-tune the model using TRL's SFTTrainer.
- Compare original and fine-tuned model responses.
- Evaluate both models using additional unseen questions.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Implementation |
| Google Colab | Training environment |
| PyTorch | Deep learning framework |
| Hugging Face Transformers | Model and tokenizer |
| Hugging Face Datasets | Dataset handling |
| PEFT | LoRA configuration |
| TRL | Supervised fine-tuning |
| Accelerate | Training support |
| Google Drive | Adapter storage |

## Project Files

- [Fine-Tuning Notebook](notebooks/LLM_Fine_Tuning_LoRA.ipynb)
- [TechPoint Q&A Dataset](dataset/TechPoint_QA_Dataset.json)

## Task 01 – Library Installation

Installed the required Python libraries for model loading, training, and parameter-efficient fine-tuning.

**Evidence:**

![Library Installation](screenshots/Task01_Library_Installation.png)

## Task 02 – GPU Verification

Verified the availability of GPU acceleration in Google Colab.

The experiment was conducted using an NVIDIA T4 GPU.

GPU acceleration is useful for efficient tensor operations, forward and backward passes, and faster model training.

**Evidence:**

![GPU Verification](screenshots/Task02_GPU_Verification.png)

## Task 03 – Load the Pretrained Model

Selected the following instruction-tuned causal language model:

`HuggingFaceTB/SmolLM2-360M-Instruct`

Loaded the pretrained model and its tokenizer using the Hugging Face Transformers library.

**Evidence:**

![Model Loading](screenshots/Task03_Model_Loading.png)

![Tokenizer Verification](screenshots/Task03_Tokenizer_Verification.png)

## Task 04 – Dataset Preparation

Created a custom TechPoint computer shop question-answering dataset containing 40 Q&A examples.

The dataset was prepared for supervised fine-tuning, allowing the model to learn domain-specific responses.

**Dataset:**

[TechPoint_QA_Dataset.json](dataset/TechPoint_QA_Dataset.json)

**Evidence:**

![Dataset Creation](screenshots/Task04_Dataset_Creation.png)

![Dataset Preprocessing](screenshots/Task04_Dataset_Preprocessing.png)

## Task 05 – Configure LoRA

Implemented Low-Rank Adaptation using the PEFT library.

LoRA allows selected model parameters to be adapted without updating all the original pretrained weights.

### Parameter Efficiency

| Metric | Value |
|---|---|
| Trainable parameters | 819,200 |
| Total parameters after LoRA integration | 362,640,320 |
| Trainable percentage | Approximately 0.226% |

This demonstrates how parameter-efficient fine-tuning can reduce the number of weights that need to be updated.

**Evidence:**

![LoRA Configuration](screenshots/Task05_LoRA_Configuration.png)

![LoRA Parameter Counts](screenshots/Task05_LoRA_Parameters.png)

## Task 06 – Supervised Fine-Tuning

Configured TRL's `SFTTrainer` to fine-tune the model using the TechPoint dataset and LoRA adapters.

### Training Configuration

| Parameter | Value |
|---|---|
| Base model | SmolLM2-360M-Instruct |
| Fine-tuning method | LoRA |
| Epochs | 3 |
| Batch size per device | 1 |
| Gradient accumulation steps | 4 |
| Learning rate | 0.0002 |
| Maximum sequence length | 256 |
| Training steps | 30 |

### Training Results

| Metric | Result |
|---|---|
| Training status | Completed |
| Global training steps | 30 |
| Final training loss | Approximately 2.7551 |
| Runtime | Approximately 27.77 seconds |

After training, the LoRA adapter and tokenizer were saved to Google Drive.

### Evidence

**Trainer Configuration**

![Trainer Configuration](screenshots/Task06_Trainer_Configuration.png)

**Training Results**

![Training Results](screenshots/Task06_Training_Results.png)

**Final Training Loss**

![Final Training Loss](screenshots/Task06_Final_Training_Loss.png)

**Saved LoRA Adapter**

![Saved Adapter](screenshots/Task06_Adapter_Saved.png)

## Task 07 – Original vs. Fine-Tuned Model Comparison

Compared the original pretrained model against the LoRA fine-tuned model using identical test questions.

The original model was evaluated with the LoRA adapter disabled. The fine-tuned model was evaluated with the trained adapter enabled.

Both versions used consistent generation settings, allowing their responses to be compared.

The comparison focused on:

- Domain relevance
- Response clarity
- Accuracy and consistency
- Differences between original and fine-tuned responses

### Evidence

![Model Comparison Part 1](screenshots/Task07_Model_Comparison_01.png)

![Model Comparison Part 2](screenshots/Task07_Model_Comparison_02.png)

## Task 08 – Evaluation Using Unseen Questions

Evaluated the original and fine-tuned models using additional questions intended to test performance beyond the training examples.

The evaluation investigated the models' ability to respond to new questions about computer products, laptop usage, hardware upgrades, and technical advice.

Generated responses were examined for relevance, clarity, and unsupported claims.

### Evidence

![Unseen Questions Part 1](screenshots/Task08_Unseen_Questions_01.png)

![Unseen Questions Part 2](screenshots/Task08_Unseen_Questions_02.png)

## Observations

1. LoRA enabled fine-tuning while updating only a small proportion of the model's parameters.
2. A compact instruction-tuned model could be trained using the available Google Colab GPU.
3. The trained adapter could be saved separately from the original pretrained model.
4. Original and fine-tuned responses could be compared using consistent evaluation settings.
5. Evaluation with additional questions was useful for examining domain relevance and generalization.
6. Training loss alone is not sufficient to demonstrate improved response quality; generated answers must also be assessed.

## Limitations

- The dataset contains only 40 Q&A examples.
- The model has a relatively small parameter count.
- The training process was limited to three epochs.
- Response quality was assessed through a small set of test questions.
- The experiment does not establish that fine-tuning improves every response.

## Repository Structure

```text
Lab04/
├── README.md
├── dataset/
│   └── TechPoint_QA_Dataset.json
├── models/
├── notebooks/
│   └── LLM_Fine_Tuning_LoRA.ipynb
├── results/
└── screenshots/
    ├── Task01_Library_Installation.png
    ├── Task02_GPU_Verification.png
    ├── Task03_Model_Loading.png
    ├── Task03_Tokenizer_Verification.png
    ├── Task04_Dataset_Creation.png
    ├── Task04_Dataset_Preprocessing.png
    ├── Task05_LoRA_Configuration.png
    ├── Task05_LoRA_Parameters.png
    ├── Task06_Adapter_Saved.png
    ├── Task06_Final_Training_Loss.png
    ├── Task06_Trainer_Configuration.png
    ├── Task06_Training_Results.png
    ├── Task07_Model_Comparison_01.png
    ├── Task07_Model_Comparison_02.png
    ├── Task08_Unseen_Questions_01.png
    └── Task08_Unseen_Questions_02.png
```

## Conclusion

This lab demonstrated the practical process of fine-tuning a small instruction-tuned language model using LoRA.

Through the TechPoint computer shop Q&A experiment, the model was adapted using parameter-efficient training, and its responses were compared against the original pretrained model.

The lab provided practical experience with dataset preparation, PEFT, supervised fine-tuning, adapter saving, and model evaluation.

The implementation and generated outputs are available in the linked notebook and screenshots.
