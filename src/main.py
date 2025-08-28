#!/usr/bin/env python3
"""
Training script for the Qwen3 Safety Classifier
"""

import os
import sys
import argparse
import torch
import logging
from datetime import datetime

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.training.trainer import run_training_pipeline
from configs.config import config, update_from_env

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Train Qwen3 Safety Classifier")
    
    # Model arguments
    parser.add_argument(
        "--model-name",
        type=str,
        default=config.model.model_name,
        help="Name of the base model to use"
    )
    
    # Training arguments
    parser.add_argument(
        "--epochs",
        type=int,
        default=config.training.num_epochs,
        help="Number of training epochs"
    )
    
    parser.add_argument(
        "--batch-size",
        type=int,
        default=config.training.batch_size,
        help="Training batch size"
    )
    
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=config.training.learning_rate,
        help="Learning rate"
    )
    
    parser.add_argument(
        "--output-dir",
        type=str,
        default=config.training.output_dir,
        help="Output directory for saving model"
    )
    
    # Data arguments
    parser.add_argument(
        "--max-samples",
        type=int,
        default=config.data.max_samples_per_dataset,
        help="Maximum samples per dataset"
    )
    
    # LoRA arguments
    parser.add_argument(
        "--lora-r",
        type=int,
        default=config.lora.r,
        help="LoRA rank"
    )
    
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=config.lora.lora_alpha,
        help="LoRA alpha"
    )
    
    # Logging arguments
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable Weights & Biases logging"
    )
    
    parser.add_argument(
        "--wandb-project",
        type=str,
        default=config.wandb_project,
        help="Weights & Biases project name"
    )
    
    # Other arguments
    parser.add_argument(
        "--seed",
        type=int,
        default=config.seed,
        help="Random seed"
    )
    
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from"
    )
    
    return parser.parse_args()


def update_config_from_args(args):
    """Update config with command line arguments"""
    # Model config
    config.model.model_name = args.model_name
    
    # Training config
    config.training.num_epochs = args.epochs
    config.training.batch_size = args.batch_size
    config.training.learning_rate = args.learning_rate
    config.training.output_dir = args.output_dir
    
    # Data config
    config.data.max_samples_per_dataset = args.max_samples
    
    # LoRA config
    config.lora.r = args.lora_r
    config.lora.lora_alpha = args.lora_alpha
    
    # Wandb config
    config.use_wandb = not args.no_wandb
    config.wandb_project = args.wandb_project
    
    # Other
    config.seed = args.seed


def check_environment():
    """Check if the environment is set up correctly"""
    logger.info("Checking environment...")
    
    # Check if we're in the right conda environment
    conda_env = os.environ.get('CONDA_DEFAULT_ENV', 'unknown')
    logger.info(f"Current conda environment: {conda_env}")
    
    # Check CUDA availability
    if torch.cuda.is_available():
        logger.info(f"CUDA available: {torch.cuda.device_count()} devices")
        logger.info(f"Current device: {torch.cuda.current_device()}")
    else:
        logger.info("CUDA not available, using CPU")
    
    # Check disk space for model saving
    output_dir = config.training.output_dir
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        logger.info(f"Created output directory: {output_dir}")


def main():
    """Main training function"""
    logger.info("Starting Qwen3 Safety Classifier Training")
    
    # Parse arguments
    args = parse_args()
    
    # Update config from environment variables
    update_from_env()
    
    # Update config from command line arguments
    update_config_from_args(args)
    
    # Check environment
    check_environment()
    
    # Set random seed
    torch.manual_seed(config.seed)
    
    # Log configuration
    logger.info("Training Configuration:")
    logger.info(f"  Model: {config.model.model_name}")
    logger.info(f"  Categories: {config.training.categories}")
    logger.info(f"  Epochs: {config.training.num_epochs}")
    logger.info(f"  Batch size: {config.training.batch_size}")
    logger.info(f"  Learning rate: {config.training.learning_rate}")
    logger.info(f"  LoRA rank: {config.lora.r}")
    logger.info(f"  LoRA alpha: {config.lora.lora_alpha}")
    logger.info(f"  Output directory: {config.training.output_dir}")
    logger.info(f"  Max samples per dataset: {config.data.max_samples_per_dataset}")
    logger.info(f"  Wandb enabled: {config.use_wandb}")
    
    try:
        # Run training
        start_time = datetime.now()
        results = run_training_pipeline()
        
        # Calculate training time
        training_time = datetime.now() - start_time
        logger.info(f"Training completed in {training_time}")
        
        # Log final results
        if 'test_results' in results:
            test_results = results['test_results']
            logger.info("Final Test Results:")
            for metric, value in test_results.items():
                if metric.startswith('eval_'):
                    metric_name = metric.replace('eval_', '')
                    logger.info(f"  {metric_name}: {value:.4f}")
        
        logger.info(f"Model saved to: {config.training.output_dir}")
        logger.info("Training completed successfully!")
        
        return 0
        
    except KeyboardInterrupt:
        logger.info("Training interrupted by user")
        return 1
        
    except Exception as e:
        logger.error(f"Training failed with error: {e}")
        import traceback
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    exit_code = main()
    sys.exit(exit_code)
