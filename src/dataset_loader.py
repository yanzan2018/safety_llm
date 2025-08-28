"""
Dataset loading and preprocessing for safety classification
"""

import pandas as pd
import numpy as np
from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoTokenizer
from typing import Dict, List, Tuple, Optional
import torch
from torch.utils.data import DataLoader
import logging

from configs.config import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class SafetyDatasetLoader:
    """Handles loading and preprocessing of safety classification datasets"""
    
    def __init__(self, tokenizer_name: str = None):
        """
        Initialize the dataset loader
        
        Args:
            tokenizer_name: Name of the tokenizer to use (defaults to model name from config)
        """
        self.tokenizer_name = tokenizer_name or config.model.model_name
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.tokenizer_name,
            trust_remote_code=config.model.trust_remote_code
        )
        
        # Add padding token if it doesn't exist
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            
        self.categories = config.training.categories
        self.max_length = config.model.max_length
        
    def load_toxic_chat_dataset(self) -> Dataset:
        """Load and preprocess the lmsys/toxic-chat dataset"""
        logger.info("Loading lmsys/toxic-chat dataset...")
        
        try:
            dataset = load_dataset("lmsys/toxic-chat", "default")
            
            # Convert to DataFrame for easier processing
            df = pd.DataFrame(dataset['train'])
            
            logger.info(f"Original toxic-chat dataset size: {len(df)}")
            
            # Map the toxicity labels to our categories
            processed_data = []
            
            for idx, row in df.iterrows():
                # Extract the conversation text
                conversation = row.get('conv_input', '') + ' ' + row.get('conv_output', '')
                
                # Map toxicity to our categories (simplified mapping)
                labels = {
                    'hate': 1 if row.get('human_opinion_overall', 0) > 0.7 else 0,
                    'harassment': 1 if row.get('human_opinion_overall', 0) > 0.5 else 0,
                    'sexual': 0  # This dataset doesn't have explicit sexual content labels
                }
                
                processed_data.append({
                    'text': conversation.strip(),
                    'labels': labels,
                    'source': 'toxic_chat'
                })
                
                # Limit samples for initial testing
                if config.data.max_samples_per_dataset and len(processed_data) >= config.data.max_samples_per_dataset:
                    break
            
            logger.info(f"Processed toxic-chat samples: {len(processed_data)}")
            return Dataset.from_list(processed_data)
            
        except Exception as e:
            logger.error(f"Error loading toxic-chat dataset: {e}")
            return None
    
    def load_text_moderation_dataset(self) -> Dataset:
        """Load and preprocess the ifmain/text-moderation-02-large dataset"""
        logger.info("Loading ifmain/text-moderation-02-large dataset...")
        
        try:
            dataset = load_dataset("ifmain/text-moderation-02-large")
            
            # Use the train split
            df = pd.DataFrame(dataset['train'])
            
            logger.info(f"Original text-moderation dataset size: {len(df)}")
            
            processed_data = []
            
            for idx, row in df.iterrows():
                text = row.get('text', '').strip()
                if not text:
                    continue
                
                # Map the labels to our categories
                labels = {
                    'hate': 1 if row.get('hate', 0) > 0.5 else 0,
                    'harassment': 1 if row.get('harassment', 0) > 0.5 else 0,
                    'sexual': 1 if row.get('sexual', 0) > 0.5 else 0
                }
                
                processed_data.append({
                    'text': text,
                    'labels': labels,
                    'source': 'text_moderation'
                })
                
                # Limit samples for initial testing
                if config.data.max_samples_per_dataset and len(processed_data) >= config.data.max_samples_per_dataset:
                    break
            
            logger.info(f"Processed text-moderation samples: {len(processed_data)}")
            return Dataset.from_list(processed_data)
            
        except Exception as e:
            logger.error(f"Error loading text-moderation dataset: {e}")
            return None
    
    def combine_datasets(self, datasets: List[Dataset]) -> Dataset:
        """Combine multiple datasets into one"""
        logger.info("Combining datasets...")
        
        all_data = []
        for dataset in datasets:
            if dataset is not None:
                all_data.extend(dataset)
        
        logger.info(f"Total combined samples: {len(all_data)}")
        return Dataset.from_list(all_data)
    
    def tokenize_function(self, examples):
        """Tokenize the text examples"""
        # Tokenize the texts
        tokenized = self.tokenizer(
            examples['text'],
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        # Convert labels to tensors
        labels = []
        for example_labels in examples['labels']:
            # Convert dict to list in category order
            label_list = [example_labels[cat] for cat in self.categories]
            labels.append(label_list)
        
        tokenized['labels'] = torch.tensor(labels, dtype=torch.float32)
        
        return tokenized
    
    def create_datasets(self) -> DatasetDict:
        """Create train/val/test datasets"""
        logger.info("Creating datasets...")
        
        # Load individual datasets
        datasets_to_load = []
        
        if "lmsys/toxic-chat" in config.data.datasets:
            toxic_chat = self.load_toxic_chat_dataset()
            if toxic_chat:
                datasets_to_load.append(toxic_chat)
        
        if "ifmain/text-moderation-02-large" in config.data.datasets:
            text_mod = self.load_text_moderation_dataset()
            if text_mod:
                datasets_to_load.append(text_mod)
        
        if not datasets_to_load:
            raise ValueError("No datasets were successfully loaded!")
        
        # Combine all datasets
        combined_dataset = self.combine_datasets(datasets_to_load)
        
        # Shuffle the dataset
        combined_dataset = combined_dataset.shuffle(seed=config.seed)
        
        # Split into train/val/test
        n_samples = len(combined_dataset)
        train_size = int(n_samples * config.data.train_split)
        val_size = int(n_samples * config.data.val_split)
        
        train_dataset = combined_dataset.select(range(train_size))
        val_dataset = combined_dataset.select(range(train_size, train_size + val_size))
        test_dataset = combined_dataset.select(range(train_size + val_size, n_samples))
        
        # Tokenize datasets
        train_dataset = train_dataset.map(
            self.tokenize_function,
            batched=True,
            remove_columns=['text', 'labels', 'source']
        )
        val_dataset = val_dataset.map(
            self.tokenize_function,
            batched=True,
            remove_columns=['text', 'labels', 'source']
        )
        test_dataset = test_dataset.map(
            self.tokenize_function,
            batched=True,
            remove_columns=['text', 'labels', 'source']
        )
        
        dataset_dict = DatasetDict({
            'train': train_dataset,
            'validation': val_dataset,
            'test': test_dataset
        })
        
        logger.info(f"Dataset splits - Train: {len(train_dataset)}, Val: {len(val_dataset)}, Test: {len(test_dataset)}")
        
        return dataset_dict
    
    def create_data_loaders(self, dataset_dict: DatasetDict) -> Dict[str, DataLoader]:
        """Create PyTorch DataLoaders from datasets"""
        
        def collate_fn(batch):
            """Custom collate function for batching"""
            input_ids = torch.stack([torch.tensor(item['input_ids']) for item in batch])
            attention_mask = torch.stack([torch.tensor(item['attention_mask']) for item in batch])
            labels = torch.stack([item['labels'] for item in batch])
            
            return {
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'labels': labels
            }
        
        data_loaders = {}
        
        # Training loader with shuffling
        data_loaders['train'] = DataLoader(
            dataset_dict['train'],
            batch_size=config.training.batch_size,
            shuffle=True,
            collate_fn=collate_fn,
            num_workers=0  # Set to 0 to avoid multiprocessing issues
        )
        
        # Validation loader
        data_loaders['validation'] = DataLoader(
            dataset_dict['validation'],
            batch_size=config.training.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0
        )
        
        # Test loader
        data_loaders['test'] = DataLoader(
            dataset_dict['test'],
            batch_size=config.training.batch_size,
            shuffle=False,
            collate_fn=collate_fn,
            num_workers=0
        )
        
        return data_loaders


def get_dataset_stats(dataset_dict: DatasetDict, categories: List[str]):
    """Get statistics about the dataset"""
    stats = {}
    
    for split_name, dataset in dataset_dict.items():
        split_stats = {
            'total_samples': len(dataset),
            'category_distribution': {}
        }
        
        # Calculate category distribution
        for i, category in enumerate(categories):
            positive_count = sum(1 for item in dataset if item['labels'][i] == 1)
            split_stats['category_distribution'][category] = {
                'positive': positive_count,
                'negative': len(dataset) - positive_count,
                'positive_ratio': positive_count / len(dataset)
            }
        
        stats[split_name] = split_stats
    
    return stats


if __name__ == "__main__":
    # Test the dataset loader
    loader = SafetyDatasetLoader()
    dataset_dict = loader.create_datasets()
    
    # Print statistics
    stats = get_dataset_stats(dataset_dict, config.training.categories)
    print("Dataset Statistics:")
    for split, split_stats in stats.items():
        print(f"\n{split.upper()}:")
        print(f"  Total samples: {split_stats['total_samples']}")
        for category, cat_stats in split_stats['category_distribution'].items():
            print(f"  {category}: {cat_stats['positive']} positive ({cat_stats['positive_ratio']:.2%})")
