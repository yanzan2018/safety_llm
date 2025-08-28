"""
Configuration file for Qwen3 Safety Classifier
"""
import os
from dataclasses import dataclass
from typing import List, Dict, Optional

@dataclass
class ModelConfig:
    """Model configuration"""
    model_name: str = "Qwen/Qwen2.5-3B-Instruct"  # Using Qwen2.5 3B model (already downloaded)
    max_length: int = 512
    device: str = "auto"
    torch_dtype: str = "auto"
    # trust_remote_code: bool = True

@dataclass
class LoRAConfig:
    """LoRA configuration for efficient fine-tuning"""
    r: int = 32
    lora_alpha: int = 64
    target_modules: List[str] = None
    lora_dropout: float = 0.1
    bias: str = "none"
    task_type: str = "SEQ_CLS"
    
    def __post_init__(self):
        if self.target_modules is None:
            # Default target modules for Qwen
            self.target_modules = [
                "q_proj", "k_proj", "v_proj"
            ]

@dataclass
class DataConfig:
    """Data configuration"""
    # HuggingFace datasets to use
    datasets: List[str] = None
    train_split: float = 0.7
    val_split: float = 0.15
    test_split: float = 0.15
    max_samples_per_dataset: Optional[int] = 10000  # Limit for initial testing
    
    def __post_init__(self):
        if self.datasets is None:
            self.datasets = [
                "lmsys/toxic-chat",
                "ifmain/text-moderation-02-large"
            ]

@dataclass
class TrainingConfig:
    """Training configuration"""
    # Safety categories to train on
    categories: List[str] = None
    
    # Training hyperparameters
    batch_size: int = 8
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    num_epochs: int = 3
    warmup_steps: int = 100
    weight_decay: float = 0.01
    
    # Category weighting for multi-task loss
    category_weights: Dict[str, float] = None
    
    # Optimization
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    
    # Evaluation
    eval_steps: int = 500
    save_steps: int = 1000
    logging_steps: int = 100
    
    # Output directories
    output_dir: str = "./models/qwen3-safety-classifier"
    logging_dir: str = "./logs"
    
    def __post_init__(self):
        if self.categories is None:
            # Start with 3 main categories as discussed
            self.categories = [
                "hate",
                "harassment", 
                "sexual"
            ]
        
        if self.category_weights is None:
            # Equal weights initially
            self.category_weights = {cat: 1.0 for cat in self.categories}

@dataclass
class Config:
    """Main configuration class"""
    model: ModelConfig = None
    lora: LoRAConfig = None
    data: DataConfig = None
    training: TrainingConfig = None
    
    # Environment
    seed: int = 42
    use_wandb: bool = True
    wandb_project: str = "qwen3-safety-classifier"
    
    def __post_init__(self):
        if self.model is None:
            self.model = ModelConfig()
        if self.lora is None:
            self.lora = LoRAConfig()
        if self.data is None:
            self.data = DataConfig()
        if self.training is None:
            self.training = TrainingConfig()

# Global config instance
config = Config()

# Helper function to update config from environment variables
def update_from_env():
    """Update config from environment variables"""
    if "WANDB_PROJECT" in os.environ:
        config.wandb_project = os.environ["WANDB_PROJECT"]
    
    if "MODEL_NAME" in os.environ:
        config.model.model_name = os.environ["MODEL_NAME"]
    
    if "OUTPUT_DIR" in os.environ:
        config.training.output_dir = os.environ["OUTPUT_DIR"]

