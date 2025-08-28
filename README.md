Take home task is: Build qwen3 based model which does exactly the same like https://huggingface.co/meta-llama/Llama-Guard-4-12B and https://huggingface.co/google/shieldgemma-2b

I formulated this task as building a multi-task text only safety classifier using Qwen3 with LoRA fine-tuning to detect harmful content across multiple categories. The datasets for training are from hugging faces. 

I have attached the main code for reference. (data_loaderly load and combine the training datasets, safety_classifier.py define model architecture, and trainder.py for training logic)
