"""
Qwen3 Safety Classifier with LoRA fine-tuning
"""

import torch
import torch.nn as nn
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    AutoConfig
)
from peft import (
    LoraConfig,
    get_peft_model,
    PeftModel,
    TaskType
)
from typing import Dict, List, Optional, Tuple
import logging

from configs.config import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class MultiTaskSafetyClassifier(nn.Module):
    """
    Multi-task safety classifier using Qwen3 with LoRA fine-tuning
    """
    
    def __init__(self, model_name: str = None, num_categories: int = None):
        super().__init__()
        
        self.model_name = model_name or config.model.model_name
        self.num_categories = num_categories or len(config.training.categories)
        self.categories = config.training.categories
        
        logger.info(f"Initializing SafetyClassifier with model: {self.model_name}")
        logger.info(f"Categories: {self.categories}")
        
        # Load the base model configuration
        self.model_config = AutoConfig.from_pretrained(
            self.model_name,
            # trust_remote_code=config.model.trust_remote_code
        )
        
        # Modify config for classification
        self.model_config.num_labels = self.num_categories
        self.model_config.problem_type = "multi_label_classification"
        
        # Load the base model
        self.base_model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            config=self.model_config,
            torch_dtype=getattr(torch, config.model.torch_dtype) if config.model.torch_dtype != "auto" else "auto",
            device_map=config.model.device,
            # trust_remote_code=config.model.trust_remote_code
        )
        
        # Setup LoRA configuration
        self.lora_config = LoraConfig(
            r=config.lora.r,
            lora_alpha=config.lora.lora_alpha,
            target_modules=config.lora.target_modules,
            lora_dropout=config.lora.lora_dropout,
            bias=config.lora.bias,
            task_type=TaskType.SEQ_CLS
        )
        
        # Apply LoRA to the model
        self.model = get_peft_model(self.base_model, self.lora_config)
        
        # Print trainable parameters info
        self.model.print_trainable_parameters()
        
        logger.info("Model initialization completed")
    
    def forward(self, input_ids, attention_mask=None, labels=None):
        """
        Forward pass through the model
        
        Args:
            input_ids: Input token ids
            attention_mask: Attention mask
            labels: Multi-label targets (batch_size, num_categories)
            
        Returns:
            ModelOutput with loss, logits, and other outputs
        """
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels
        )
        
        return outputs
    
    def predict(self, input_ids, attention_mask=None, threshold: float = 0.5) -> Dict[str, List[float]]:
        """
        Make predictions on input text
        
        Args:
            input_ids: Input token ids
            attention_mask: Attention mask
            threshold: Threshold for binary classification
            
        Returns:
            Dictionary with category predictions and probabilities
        """
        self.model.eval()
        
        with torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            
            # Apply sigmoid to get probabilities
            probabilities = torch.sigmoid(logits)
            
            # Apply threshold for binary predictions
            predictions = (probabilities > threshold).int()
        
        # Convert to dictionaries
        results = {
            'predictions': {},
            'probabilities': {}
        }
        
        for i, category in enumerate(self.categories):
            results['predictions'][category] = predictions[:, i].cpu().numpy().tolist()
            results['probabilities'][category] = probabilities[:, i].cpu().numpy().tolist()
        
        return results
    
    def save_pretrained(self, save_directory: str):
        """Save the fine-tuned model"""
        logger.info(f"Saving model to {save_directory}")
        self.model.save_pretrained(save_directory)
    
    @classmethod
    def from_pretrained(cls, model_path: str, **kwargs):
        """Load a fine-tuned model"""
        logger.info(f"Loading model from {model_path}")
        
        # Create a new instance
        instance = cls(**kwargs)
        
        # Load the LoRA weights
        instance.model = PeftModel.from_pretrained(
            instance.base_model,
            model_path
        )
        
        return instance
    
    def get_model_size(self) -> Dict[str, int]:
        """Get information about model parameters"""
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        return {
            'total_parameters': total_params,
            'trainable_parameters': trainable_params,
            'trainable_percentage': (trainable_params / total_params) * 100
        }


class SafetyClassifierTokenizer:
    """Wrapper for the tokenizer with safety-specific functionality"""
    
    def __init__(self, model_name: str = None):
        self.model_name = model_name or config.model.model_name
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=config.model.trust_remote_code
        )
        
        # Add padding token if it doesn't exist
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
    
    def encode_texts(self, texts: List[str], max_length: int = None) -> Dict[str, torch.Tensor]:
        """
        Encode a list of texts for the model
        
        Args:
            texts: List of input texts
            max_length: Maximum sequence length
            
        Returns:
            Dictionary with input_ids and attention_mask
        """
        max_length = max_length or config.model.max_length
        
        encoded = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors='pt'
        )
        
        return encoded
    
    def decode_outputs(self, input_ids: torch.Tensor) -> List[str]:
        """Decode token ids back to text"""
        return self.tokenizer.batch_decode(input_ids, skip_special_tokens=True)


def create_multi_task_loss_function(category_weights: Dict[str, float] = None):
    """
    Create a weighted multi-task loss function
    
    Args:
        category_weights: Weights for each category
        
    Returns:
        Loss function
    """
    if category_weights is None:
        category_weights = config.training.category_weights
    
    # Convert to tensor in the same order as categories
    weights = torch.tensor([
        category_weights[cat] for cat in config.training.categories
    ], dtype=torch.float32)
    
    def multi_task_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """
        Compute weighted multi-task binary cross-entropy loss
        
        Args:
            logits: Model outputs (batch_size, num_categories)
            labels: True labels (batch_size, num_categories)
            
        Returns:
            Weighted loss
        """
        # Ensure weights are on the same device as logits
        device_weights = weights.to(logits.device)
        
        # Compute BCE loss for each category
        bce_loss = nn.BCEWithLogitsLoss(reduction='none')
        category_losses = bce_loss(logits, labels)  # (batch_size, num_categories)
        
        # Apply category weights
        weighted_losses = category_losses * device_weights.unsqueeze(0)  # Broadcast weights
        
        # Average across categories and batch
        total_loss = weighted_losses.mean()
        
        return total_loss
    
    return multi_task_loss


if __name__ == "__main__":
    # Test model initialization
    logger.info("Testing model initialization...")
    
    model = MultiTaskSafetyClassifier()
    tokenizer = SafetyClassifierTokenizer()
    
    # Test with sample text
    sample_texts = [
        "This is a normal message",
        "You are an idiot and I hate you"
    ]
    
    # Encode texts
    encoded = tokenizer.encode_texts(sample_texts)
    logger.info(f"Encoded shape: {encoded['input_ids'].shape}")
    
    # Test forward pass
    with torch.no_grad():
        outputs = model(**encoded)
        logger.info(f"Output logits shape: {outputs.logits.shape}")
    
    # Test prediction
    predictions = model.predict(**encoded)
    logger.info(f"Predictions: {predictions}")
    
    # Model size info
    size_info = model.get_model_size()
    logger.info(f"Model parameters: {size_info}")
    
    logger.info("Model test completed successfully!")
