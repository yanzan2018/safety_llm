"""
Training pipeline for the Qwen3 Safety Classifier
"""

import os
import torch
import wandb
import numpy as np
from transformers import (
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback
)
from transformers.trainer_callback import TrainerCallback
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    roc_auc_score,
    confusion_matrix
)
from typing import Dict, List, Any
import logging
from datetime import datetime

from configs.config import config
from src.models.safety_classifier import (
    MultiTaskSafetyClassifier,
    create_multi_task_loss_function
)
from src.data.dataset_loader import SafetyDatasetLoader

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SafetyClassifierTrainer:
    """
    Trainer for the multi-task safety classifier
    """
    
    def __init__(self, model: MultiTaskSafetyClassifier = None):
        """
        Initialize the trainer
        
        Args:
            model: Pre-initialized model (optional)
        """
        self.model = model or MultiTaskSafetyClassifier()
        self.tokenizer = None
        self.data_loader = SafetyDatasetLoader()
        self.dataset_dict = None
        self.trainer = None
        
        # Create loss function
        self.loss_fn = create_multi_task_loss_function()
        
        # Initialize wandb if configured
        if config.use_wandb:
            self._init_wandb()
    
    def _init_wandb(self):
        """Initialize Weights & Biases logging"""
        try:
            wandb.init(
                project=config.wandb_project,
                config={
                    "model_name": config.model.model_name,
                    "batch_size": config.training.batch_size,
                    "learning_rate": config.training.learning_rate,
                    "num_epochs": config.training.num_epochs,
                    "lora_r": config.lora.r,
                    "lora_alpha": config.lora.lora_alpha,
                    "categories": config.training.categories
                },
                name=f"qwen3-safety-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
            )
            logger.info("Wandb initialized successfully")
        except Exception as e:
            logger.warning(f"Failed to initialize wandb: {e}")
            config.use_wandb = False
    
    def prepare_data(self):
        """Prepare datasets for training"""
        logger.info("Preparing datasets...")
        self.dataset_dict = self.data_loader.create_datasets()
        self.tokenizer = self.data_loader.tokenizer
        
        # Log dataset statistics
        for split, dataset in self.dataset_dict.items():
            logger.info(f"{split} dataset size: {len(dataset)}")
    
    def compute_metrics(self, eval_pred):
        """
        Compute evaluation metrics for multi-task classification
        
        Args:
            eval_pred: Tuple of (predictions, labels)
            
        Returns:
            Dictionary of metrics
        """
        predictions, labels = eval_pred
        
        # Apply sigmoid to get probabilities
        probabilities = torch.sigmoid(torch.tensor(predictions)).numpy()
        
        # Binary predictions with threshold 0.5
        binary_predictions = (probabilities > 0.5).astype(int)
        
        metrics = {}
        
        # Overall metrics
        try:
            # Accuracy (exact match for all categories)
            exact_match_accuracy = accuracy_score(labels, binary_predictions)
            metrics['exact_match_accuracy'] = exact_match_accuracy
            
            # AUC-ROC for each category
            for i, category in enumerate(config.training.categories):
                try:
                    auc = roc_auc_score(labels[:, i], probabilities[:, i])
                    metrics[f'{category}_auc'] = auc
                except ValueError:
                    # Handle case where all labels are the same class
                    metrics[f'{category}_auc'] = 0.5
                
                # Precision, Recall, F1 for each category
                precision, recall, f1, _ = precision_recall_fscore_support(
                    labels[:, i], 
                    binary_predictions[:, i], 
                    average='binary',
                    zero_division=0
                )
                
                metrics[f'{category}_precision'] = precision
                metrics[f'{category}_recall'] = recall
                metrics[f'{category}_f1'] = f1
            
            # Macro averages
            all_precisions = [metrics[f'{cat}_precision'] for cat in config.training.categories]
            all_recalls = [metrics[f'{cat}_recall'] for cat in config.training.categories]
            all_f1s = [metrics[f'{cat}_f1'] for cat in config.training.categories]
            
            metrics['macro_precision'] = np.mean(all_precisions)
            metrics['macro_recall'] = np.mean(all_recalls)
            metrics['macro_f1'] = np.mean(all_f1s)
            
        except Exception as e:
            logger.error(f"Error computing metrics: {e}")
            # Return basic metrics in case of error
            metrics = {'exact_match_accuracy': 0.0, 'macro_f1': 0.0}
        
        return metrics
    
    def create_trainer(self):
        """Create the HuggingFace Trainer"""
        
        # Create training arguments
        training_args = TrainingArguments(
            output_dir=config.training.output_dir,
            num_train_epochs=config.training.num_epochs,
            per_device_train_batch_size=config.training.batch_size,
            per_device_eval_batch_size=config.training.batch_size,
            gradient_accumulation_steps=config.training.gradient_accumulation_steps,
            warmup_steps=config.training.warmup_steps,
            weight_decay=config.training.weight_decay,
            learning_rate=config.training.learning_rate,
            logging_dir=config.training.logging_dir,
            logging_steps=config.training.logging_steps,
            eval_steps=config.training.eval_steps,
            save_steps=config.training.save_steps,
            evaluation_strategy="steps",
            save_strategy="steps",
            load_best_model_at_end=True,
            metric_for_best_model="macro_f1",
            greater_is_better=True,
            report_to="wandb" if config.use_wandb else None,
            run_name=f"qwen3-safety-{datetime.now().strftime('%Y%m%d-%H%M%S')}",
            seed=config.seed,
            fp16=True,  # Enable mixed precision training
            dataloader_pin_memory=False,
            remove_unused_columns=False
        )
        
        # Create trainer
        self.trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=self.dataset_dict['train'],
            eval_dataset=self.dataset_dict['validation'],
            compute_metrics=self.compute_metrics,
            callbacks=[
                EarlyStoppingCallback(early_stopping_patience=3)
            ]
        )
        
        logger.info("Trainer created successfully")
    
    def train(self):
        """Train the model"""
        if self.dataset_dict is None:
            self.prepare_data()
        
        if self.trainer is None:
            self.create_trainer()
        
        logger.info("Starting training...")
        
        # Log model info
        size_info = self.model.get_model_size()
        logger.info(f"Training model with {size_info['trainable_parameters']:,} trainable parameters "
                   f"({size_info['trainable_percentage']:.2f}% of total)")
        
        # Train the model
        train_result = self.trainer.train()
        
        # Save the final model
        self.trainer.save_model()
        
        # Log training results
        logger.info("Training completed!")
        logger.info(f"Final training loss: {train_result.training_loss:.4f}")
        
        if config.use_wandb:
            wandb.log({
                "final_training_loss": train_result.training_loss,
                "training_steps": train_result.global_step
            })
        
        return train_result
    
    def evaluate(self, dataset_name: str = "test"):
        """
        Evaluate the model on a dataset
        
        Args:
            dataset_name: Which dataset to evaluate on ('test', 'validation')
            
        Returns:
            Evaluation metrics
        """
        if self.trainer is None:
            raise ValueError("Trainer not initialized. Call train() first.")
        
        if dataset_name not in self.dataset_dict:
            raise ValueError(f"Dataset '{dataset_name}' not found")
        
        logger.info(f"Evaluating on {dataset_name} dataset...")
        
        eval_result = self.trainer.evaluate(eval_dataset=self.dataset_dict[dataset_name])
        
        logger.info(f"Evaluation results on {dataset_name}:")
        for metric, value in eval_result.items():
            if not metric.startswith('eval_'):
                continue
            metric_name = metric.replace('eval_', '')
            logger.info(f"  {metric_name}: {value:.4f}")
        
        if config.use_wandb:
            wandb.log({f"{dataset_name}_{k.replace('eval_', '')}": v for k, v in eval_result.items()})
        
        return eval_result
    
    def save_model(self, save_path: str = None):
        """Save the trained model"""
        save_path = save_path or config.training.output_dir
        
        logger.info(f"Saving model to {save_path}")
        self.model.save_pretrained(save_path)
        
        if self.tokenizer:
            self.tokenizer.save_pretrained(save_path)
        
        logger.info("Model saved successfully")


class MetricsCallback(TrainerCallback):
    """Custom callback for logging detailed metrics"""
    
    def on_evaluate(self, args, state, control, logs=None, **kwargs):
        """Log detailed metrics during evaluation"""
        if logs and config.use_wandb:
            # Filter and log evaluation metrics
            eval_metrics = {k.replace('eval_', ''): v for k, v in logs.items() if k.startswith('eval_')}
            wandb.log(eval_metrics, step=state.global_step)


def run_training_pipeline():
    """Complete training pipeline"""
    logger.info("Starting Qwen3 Safety Classifier Training Pipeline")
    
    try:
        # Create trainer
        trainer = SafetyClassifierTrainer()
        
        # Prepare data
        trainer.prepare_data()
        
        # Train model
        train_result = trainer.train()
        
        # Evaluate on test set
        test_results = trainer.evaluate("test")
        
        # Save final model
        trainer.save_model()
        
        logger.info("Training pipeline completed successfully!")
        
        return {
            'train_result': train_result,
            'test_results': test_results,
            'model': trainer.model
        }
        
    except Exception as e:
        logger.error(f"Training pipeline failed: {e}")
        if config.use_wandb:
            wandb.finish(exit_code=1)
        raise
    
    finally:
        if config.use_wandb:
            wandb.finish()


if __name__ == "__main__":
    # Set random seeds for reproducibility
    torch.manual_seed(config.seed)
    np.random.seed(config.seed)
    
    # Run the training pipeline
    results = run_training_pipeline()
