#!/usr/bin/env python
# coding: utf-8

# In[ ]:


"""
Utility functions for IMDB sentiment analysis experiments.
Contains data loading, preprocessing, evaluation, visualization, and analysis functions.
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
import tensorflow_datasets as tfds
from sklearn.metrics import confusion_matrix, classification_report
from scipy import stats
import pickle
from collections import Counter
import re
import pandas as pd

# Constants
MAX_FEATURES = 10000
MAX_LENGTH = 200
BATCH_SIZE = 32
DATA_DIR = './tensorflow-datasets/'

def set_random_seeds(seed=2025):
    """Set random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)

def load_and_preprocess_data():
    """Load and preprocess IMDB dataset."""
    print("Loading IMDB dataset...")
    
    # Load data splits
    train = tfds.load('imdb_reviews', split='train[:80%]', data_dir=DATA_DIR, as_supervised=True)
    validation = tfds.load('imdb_reviews', split='train[-20%:]', data_dir=DATA_DIR, as_supervised=True)
    test = tfds.load('imdb_reviews', split='test', data_dir=DATA_DIR, as_supervised=True)
    
    # Extract texts and labels
    train_texts, train_labels = extract_texts_labels(train)
    val_texts, val_labels = extract_texts_labels(validation)
    test_texts, test_labels = extract_texts_labels(test)
    
    print(f"Data loaded - Train: {len(train_texts)}, Val: {len(val_texts)}, Test: {len(test_texts)}")
    
    # Create and fit tokenizer
    tokenizer = tf.keras.preprocessing.text.Tokenizer(
        num_words=MAX_FEATURES,
        oov_token="<OOV>"
    )
    tokenizer.fit_on_texts(train_texts)
    
    # Convert to sequences and pad
    X_train = texts_to_padded_sequences(train_texts, tokenizer, MAX_LENGTH)
    X_val = texts_to_padded_sequences(val_texts, tokenizer, MAX_LENGTH)
    X_test = texts_to_padded_sequences(test_texts, tokenizer, MAX_LENGTH)
    
    y_train = np.array(train_labels)
    y_val = np.array(val_labels)
    y_test = np.array(test_labels)
    
    return (X_train, y_train), (X_val, y_val), (X_test, y_test), tokenizer

def extract_texts_labels(dataset):
    """Extract texts and labels from TensorFlow dataset."""
    texts = []
    labels = []
    for text, label in dataset:
        texts.append(text.numpy().decode('utf-8'))
        labels.append(label.numpy())
    return texts, labels

def texts_to_padded_sequences(texts, tokenizer, max_length):
    """Convert texts to padded sequences."""
    sequences = tokenizer.texts_to_sequences(texts)
    return tf.keras.preprocessing.sequence.pad_sequences(sequences, maxlen=max_length)

def train_model_keras(model, X_train, y_train, X_val, y_val, learning_rate=0.001, epochs=50, patience=5):
    """Train model using Keras built-in training."""
    optimizer = tf.keras.optimizers.Adam(learning_rate=learning_rate)
    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor='val_loss',
        patience=patience,
        restore_best_weights=True,
        verbose=1
    )
    
    history = model.fit(
        X_train, y_train,
        batch_size=BATCH_SIZE,
        validation_data=(X_val, y_val),
        epochs=epochs,
        callbacks=[early_stopping],
        verbose=1
    )
    
    return model, history

def evaluate_test_accuracy(model, X_test, y_test):
    """Evaluate model performance on test set."""
    test_predictions = model.predict(X_test, batch_size=BATCH_SIZE)
    predicted_classes = (test_predictions > 0.5).astype(int).flatten()
    test_acc = np.mean(predicted_classes == y_test)
    return test_acc, predicted_classes, y_test, test_predictions

def calculate_confidence_interval(accuracy, n_samples, confidence_level=0.95):
    """Calculate confidence interval for generalization error."""
    error_rate = 1 - accuracy
    se = np.sqrt(error_rate * (1 - error_rate) / n_samples)
    alpha = 1 - confidence_level
    z_score = stats.norm.ppf(1 - alpha/2)
    margin_of_error = z_score * se
    lower_error = max(0, error_rate - margin_of_error)
    upper_error = min(1, error_rate + margin_of_error)
    return lower_error, upper_error

def plot_confusion_matrix(y_true, y_pred, title):
    """Plot confusion matrix for binary classification."""
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm_normalized, annot=True, fmt='.2f', cmap='Blues',
                xticklabels=['Negative', 'Positive'], 
                yticklabels=['Negative', 'Positive'])
    plt.title(f"{title} - Confusion Matrix")
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.tight_layout()
    plt.show()
    
    print(f"\nClassification Report for {title}:")
    print(classification_report(y_true, y_pred, target_names=['Negative', 'Positive'], zero_division=0))
    
    return cm

def save_results(results, filename):
    """Save experiment results to pickle file."""
    with open(filename, 'wb') as f:
        pickle.dump(results, f)
    print(f"Results saved to {filename}")

def load_results(filename):
    """Load experiment results from pickle file."""
    try:
        with open(filename, 'rb') as f:
            return pickle.load(f)
    except FileNotFoundError:
        print(f"No results file found: {filename}")
        return {}

def create_experiment_combinations():
    """Create all experiment combinations."""
    model_types = ['lstm', 'transformer']
    architectures = [1, 2]
    hyperparameter_sets = [
        {
            'learning_rate': 0.001, 
            'dropout_rate': 0.3, 
            'regularizer': None,
            'hp_name': 'HP1',
            'reg_name': 'No_Reg'
        },
        {
            'learning_rate': 0.0005, 
            'dropout_rate': 0.5, 
            'regularizer': tf.keras.regularizers.l2(0.001),
            'hp_name': 'HP2',
            'reg_name': 'L2_Reg'
        },
        {
            'learning_rate': 0.001, 
            'dropout_rate': 0.3, 
            'regularizer': tf.keras.regularizers.l2(0.001),
            'hp_name': 'HP1',
            'reg_name': 'L2_Reg'
        },
        {
            'learning_rate': 0.0005, 
            'dropout_rate': 0.5, 
            'regularizer': None,
            'hp_name': 'HP2',
            'reg_name': 'No_Reg'
        }
    ]
    
    combinations = []
    for model_type in model_types:
        for arch in architectures:
            for hp_set in hyperparameter_sets:
                combinations.append({
                    'model_type': model_type,
                    'architecture': arch,
                    'hyperparameters': hp_set
                })
    
    return combinations

# ============================
# DATA EXPLORATION FUNCTIONS
# ============================

def run_data_exploration():
    """Run comprehensive exploratory data analysis on the IMDB dataset."""
    print("="*80)
    print("IMDB DATASET VISUALIZATION AND EXPLORATION")
    print("="*80)
    
    # Load the full dataset for exploration
    (train_ds, test_ds), ds_info = tfds.load(
        'imdb_reviews',
        split=['train', 'test'],
        data_dir=DATA_DIR,
        as_supervised=True,
        with_info=True
    )
    
    print(f"Dataset info: {ds_info}")
    print(f"Number of classes: {ds_info.features['label'].num_classes}")
    print(f"Class names: {ds_info.features['label'].names}")
    
    # Extract data for analysis
    print("\nExtracting training data...")
    train_texts, train_labels = extract_texts_labels(train_ds)
    print(f"Training samples: {len(train_texts)}")
    
    print("Extracting test data...")
    test_texts, test_labels = extract_texts_labels(test_ds)
    print(f"Test samples: {len(test_texts)}")
    
    # Combine for overall analysis
    all_texts = train_texts + test_texts
    all_labels = train_labels + test_labels
    print(f"Total samples: {len(all_texts)}")
    
    # Print comprehensive statistics
    print_dataset_statistics(train_texts, train_labels, test_texts, test_labels)
    
    # Display sample reviews
    display_sample_reviews(train_texts, train_labels, n_samples=2)
    
    # Create visualizations
    create_dataset_visualizations(train_texts, train_labels, test_texts, test_labels)
    
    print("\n" + "="*80)
    print("DATASET EXPLORATION COMPLETED!")
    print("="*80)

def analyze_text_lengths(texts, labels, dataset_name):
    """Analyze text lengths in the dataset."""
    lengths = [len(text.split()) for text in texts]
    char_lengths = [len(text) for text in texts]
    
    # Group by sentiment
    positive_lengths = [lengths[i] for i in range(len(lengths)) if labels[i] == 1]
    negative_lengths = [lengths[i] for i in range(len(lengths)) if labels[i] == 0]
    
    print(f"\n{dataset_name} Text Length Statistics (in words):")
    print(f"  Mean: {np.mean(lengths):.1f}")
    print(f"  Median: {np.median(lengths):.1f}")
    print(f"  Min: {np.min(lengths)}")
    print(f"  Max: {np.max(lengths)}")
    print(f"  Std: {np.std(lengths):.1f}")
    
    print(f"\n{dataset_name} Character Length Statistics:")
    print(f"  Mean: {np.mean(char_lengths):.1f}")
    print(f"  Median: {np.median(char_lengths):.1f}")
    print(f"  Min: {np.min(char_lengths)}")
    print(f"  Max: {np.max(char_lengths)}")
    
    print(f"\nBy Sentiment (word count):")
    print(f"  Positive reviews - Mean: {np.mean(positive_lengths):.1f}, Median: {np.median(positive_lengths):.1f}")
    print(f"  Negative reviews - Mean: {np.mean(negative_lengths):.1f}, Median: {np.median(negative_lengths):.1f}")
    
    return lengths, char_lengths, positive_lengths, negative_lengths

def analyze_vocabulary(texts, labels, sample_size=5000):
    """Analyze vocabulary characteristics."""
    sample_texts = texts[:sample_size] if len(texts) > sample_size else texts
    sample_labels = labels[:sample_size] if len(labels) > sample_size else labels
    
    all_words = []
    positive_words = []
    negative_words = []
    
    for i, text in enumerate(sample_texts):
        words = re.findall(r'\b[a-zA-Z]+\b', text.lower())
        all_words.extend(words)
        
        if sample_labels[i] == 1:
            positive_words.extend(words)
        else:
            negative_words.extend(words)
    
    all_word_freq = Counter(all_words)
    pos_word_freq = Counter(positive_words)
    neg_word_freq = Counter(negative_words)
    
    print(f"Vocabulary Analysis (sample size: {len(sample_texts)}):")
    print(f"  Total unique words: {len(all_word_freq)}")
    print(f"  Total words: {len(all_words)}")
    print(f"  Average words per review: {len(all_words)/len(sample_texts):.1f}")
    
    print(f"\nMost common words overall:")
    for word, count in all_word_freq.most_common(10):
        print(f"  '{word}': {count}")
    
    print(f"\nMost common words in positive reviews:")
    for word, count in pos_word_freq.most_common(10):
        print(f"  '{word}': {count}")
    
    print(f"\nMost common words in negative reviews:")
    for word, count in neg_word_freq.most_common(10):
        print(f"  '{word}': {count}")
    
    return all_word_freq, pos_word_freq, neg_word_freq

def display_sample_reviews(texts, labels, n_samples=3):
    """Display sample reviews from each class."""
    positive_samples = [(text, label) for text, label in zip(texts, labels) if label == 1]
    negative_samples = [(text, label) for text, label in zip(texts, labels) if label == 0]
    
    print(f"\n" + "="*60)
    print("SAMPLE REVIEWS")
    print("="*60)
    
    print(f"\nSample Positive Reviews:")
    print("-" * 40)
    for i, (text, label) in enumerate(positive_samples[:n_samples]):
        print(f"\nPositive Review {i+1} (Length: {len(text.split())} words):")
        print(text[:500] + "..." if len(text) > 500 else text)
    
    print(f"\nSample Negative Reviews:")
    print("-" * 40)
    for i, (text, label) in enumerate(negative_samples[:n_samples]):
        print(f"\nNegative Review {i+1} (Length: {len(text.split())} words):")
        print(text[:500] + "..." if len(text) > 500 else text)

def print_dataset_statistics(train_texts, train_labels, test_texts, test_labels):
    """Print comprehensive dataset statistics."""
    print("\n" + "="*60)
    print("BASIC DATASET STATISTICS")
    print("="*60)
    
    # Class distribution
    train_label_counts = Counter(train_labels)
    test_label_counts = Counter(test_labels)
    all_label_counts = Counter(train_labels + test_labels)
    
    print(f"\nClass Distribution:")
    print(f"Training set:")
    print(f"  Negative (0): {train_label_counts[0]} ({train_label_counts[0]/len(train_labels)*100:.1f}%)")
    print(f"  Positive (1): {train_label_counts[1]} ({train_label_counts[1]/len(train_labels)*100:.1f}%)")
    
    print(f"Test set:")
    print(f"  Negative (0): {test_label_counts[0]} ({test_label_counts[0]/len(test_labels)*100:.1f}%)")
    print(f"  Positive (1): {test_label_counts[1]} ({test_label_counts[1]/len(test_labels)*100:.1f}%)")
    
    # Analyze text lengths
    train_lengths, _, train_pos_lengths, train_neg_lengths = analyze_text_lengths(train_texts, train_labels, "Training")
    test_lengths, _, _, _ = analyze_text_lengths(test_texts, test_labels, "Test")
    
    # Length percentiles
    all_lengths = train_lengths + test_lengths
    percentiles = [50, 75, 80, 85, 90, 95, 99]
    
    print("\n" + "="*60)
    print("TEXT LENGTH PERCENTILES (for preprocessing decisions)")
    print("="*60)
    
    print("Word count percentiles:")
    for p in percentiles:
        print(f"  {p}th percentile: {np.percentile(all_lengths, p):.0f} words")
    
    print(f"\nRecommended sequence lengths for different coverage:")
    for p in [80, 90, 95]:
        length = int(np.percentile(all_lengths, p))
        coverage = p
        print(f"  Length {length}: covers {coverage}% of reviews")
    
    # Vocabulary analysis
    all_word_freq, pos_word_freq, neg_word_freq = analyze_vocabulary(train_texts, train_labels)
    
    print(f"\nDataset Summary:")
    print(f"  Total reviews: {len(train_texts + test_texts):,}")
    print(f"  Balanced dataset: {'Yes' if abs(all_label_counts[0] - all_label_counts[1]) < 1000 else 'No'}")
    print(f"  Average review length: {np.mean(all_lengths):.1f} words")
    print(f"  Vocabulary size (estimated): {len(all_word_freq):,} unique words")
    
    return all_lengths, all_word_freq

def create_dataset_visualizations(train_texts, train_labels, test_texts, test_labels):
    """Create comprehensive dataset visualizations."""
    # Set style for better plots
    plt.style.use('default')
    sns.set_palette("husl")
    
    # Analyze text lengths
    train_lengths, train_char_lengths, train_pos_lengths, train_neg_lengths = analyze_text_lengths(train_texts, train_labels, "Training")
    test_lengths, test_char_lengths, _, _ = analyze_text_lengths(test_texts, test_labels, "Test")
    
    # Class distribution
    train_label_counts = Counter(train_labels)
    test_label_counts = Counter(test_labels)
    all_label_counts = Counter(train_labels + test_labels)
    
    # Vocabulary analysis
    all_word_freq, pos_word_freq, neg_word_freq = analyze_vocabulary(train_texts, train_labels)
    
    # Visualization 1: Class Distribution and Text Analysis
    plt.figure(figsize=(15, 12))
    
    # Class distribution
    plt.subplot(2, 3, 1)
    datasets = ['Train', 'Test', 'Combined']
    negative_counts = [train_label_counts[0], test_label_counts[0], all_label_counts[0]]
    positive_counts = [train_label_counts[1], test_label_counts[1], all_label_counts[1]]
    
    x = np.arange(len(datasets))
    width = 0.35
    
    plt.bar(x - width/2, negative_counts, width, label='Negative', alpha=0.8, color='lightcoral')
    plt.bar(x + width/2, positive_counts, width, label='Positive', alpha=0.8, color='lightblue')
    
    plt.xlabel('Dataset')
    plt.ylabel('Number of Reviews')
    plt.title('Class Distribution Across Datasets')
    plt.xticks(x, datasets)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for i, (neg, pos) in enumerate(zip(negative_counts, positive_counts)):
        plt.text(i - width/2, neg + 200, str(neg), ha='center', va='bottom', fontweight='bold')
        plt.text(i + width/2, pos + 200, str(pos), ha='center', va='bottom', fontweight='bold')
    
    # Text length distribution
    plt.subplot(2, 3, 2)
    plt.hist(train_lengths, bins=50, alpha=0.7, label='Training', color='skyblue', density=True)
    plt.hist(test_lengths, bins=50, alpha=0.7, label='Test', color='orange', density=True)
    plt.xlabel('Text Length (words)')
    plt.ylabel('Density')
    plt.title('Text Length Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 1000)
    
    # Box plot of text lengths by sentiment
    plt.subplot(2, 3, 3)
    data_for_box = [train_neg_lengths, train_pos_lengths]
    bp = plt.boxplot(data_for_box, labels=['Negative', 'Positive'], patch_artist=True)
    colors = ['lightcoral', 'lightblue']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    plt.ylabel('Text Length (words)')
    plt.title('Text Length by Sentiment (Training)')
    plt.grid(True, alpha=0.3)
    
    # Character length distribution
    plt.subplot(2, 3, 4)
    plt.hist(train_char_lengths, bins=50, alpha=0.7, label='Training', color='skyblue', density=True)
    plt.hist(test_char_lengths, bins=50, alpha=0.7, label='Test', color='orange', density=True)
    plt.xlabel('Character Length')
    plt.ylabel('Density')
    plt.title('Character Length Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 5000)
    
    # Length comparison by dataset
    plt.subplot(2, 3, 5)
    plt.scatter(range(len(train_lengths[:1000])), sorted(train_lengths[:1000]), 
               alpha=0.6, s=10, label='Training (sample)', color='blue')
    plt.scatter(range(len(test_lengths[:1000])), sorted(test_lengths[:1000]), 
               alpha=0.6, s=10, label='Test (sample)', color='red')
    plt.xlabel('Sample Index (sorted)')
    plt.ylabel('Text Length (words)')
    plt.title('Text Length Distribution (Sorted Sample)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Cumulative distribution
    plt.subplot(2, 3, 6)
    plt.hist(train_lengths, bins=100, cumulative=True, density=True, 
             alpha=0.7, label='Training', color='skyblue')
    plt.hist(test_lengths, bins=100, cumulative=True, density=True, 
             alpha=0.7, label='Test', color='orange')
    plt.xlabel('Text Length (words)')
    plt.ylabel('Cumulative Probability')
    plt.title('Cumulative Text Length Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 1000)
    
    plt.tight_layout()
    plt.show()
    
    # Visualization 2: Vocabulary Analysis
    plt.figure(figsize=(16, 10))
    
    # Word frequency distribution
    plt.subplot(2, 3, 1)
    frequencies = list(all_word_freq.values())
    plt.hist(frequencies, bins=50, alpha=0.7, color='skyblue')
    plt.xlabel('Word Frequency')
    plt.ylabel('Number of Words')
    plt.title('Word Frequency Distribution')
    plt.yscale('log')
    plt.xscale('log')
    plt.grid(True, alpha=0.3)
    
    # Top words comparison
    plt.subplot(2, 3, 2)
    top_words = [word for word, _ in all_word_freq.most_common(15)]
    top_freqs = [freq for _, freq in all_word_freq.most_common(15)]
    
    plt.barh(range(len(top_words)), top_freqs, alpha=0.8, color='lightgreen')
    plt.yticks(range(len(top_words)), top_words)
    plt.xlabel('Frequency')
    plt.title('Top 15 Most Common Words')
    plt.grid(True, alpha=0.3)
    
    # Positive vs Negative word frequencies
    plt.subplot(2, 3, 3)
    common_words = [word for word, _ in all_word_freq.most_common(20)]
    pos_freqs = [pos_word_freq.get(word, 0) for word in common_words]
    neg_freqs = [neg_word_freq.get(word, 0) for word in common_words]
    
    x = np.arange(len(common_words))
    width = 0.35
    
    plt.bar(x - width/2, pos_freqs, width, label='Positive', alpha=0.8, color='lightblue')
    plt.bar(x + width/2, neg_freqs, width, label='Negative', alpha=0.8, color='lightcoral')
    
    plt.xlabel('Words')
    plt.ylabel('Frequency')
    plt.title('Word Frequency: Positive vs Negative Reviews')
    plt.xticks(x, common_words, rotation=45, ha='right')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Unique words in positive vs negative
    plt.subplot(2, 3, 4)
    pos_unique = set(pos_word_freq.keys()) - set(neg_word_freq.keys())
    neg_unique = set(neg_word_freq.keys()) - set(pos_word_freq.keys())
    common_words_set = set(pos_word_freq.keys()) & set(neg_word_freq.keys())
    
    categories = ['Positive Only', 'Negative Only', 'Common']
    counts = [len(pos_unique), len(neg_unique), len(common_words_set)]
    colors = ['lightblue', 'lightcoral', 'lightgreen']
    
    plt.pie(counts, labels=categories, autopct='%1.1f%%', colors=colors)
    plt.title('Vocabulary Distribution by Sentiment')
    
    # Text length by sentiment (detailed)
    plt.subplot(2, 3, 5)
    plt.hist(train_pos_lengths, bins=30, alpha=0.6, label='Positive', color='lightblue', density=True)
    plt.hist(train_neg_lengths, bins=30, alpha=0.6, label='Negative', color='lightcoral', density=True)
    plt.xlabel('Text Length (words)')
    plt.ylabel('Density')
    plt.title('Text Length Distribution by Sentiment')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xlim(0, 800)
    
    # Review length statistics
    plt.subplot(2, 3, 6)
    length_stats = {
        'Dataset': ['Positive', 'Negative'],
        'Mean': [np.mean(train_pos_lengths), np.mean(train_neg_lengths)],
        'Median': [np.median(train_pos_lengths), np.median(train_neg_lengths)],
        'Std': [np.std(train_pos_lengths), np.std(train_neg_lengths)]
    }
    
    x = np.arange(len(length_stats['Dataset']))
    width = 0.25
    
    plt.bar(x - width, length_stats['Mean'], width, label='Mean', alpha=0.8)
    plt.bar(x, length_stats['Median'], width, label='Median', alpha=0.8)
    plt.bar(x + width, length_stats['Std'], width, label='Std Dev', alpha=0.8)
    
    plt.xlabel('Sentiment')
    plt.ylabel('Words')
    plt.title('Text Length Statistics by Sentiment')
    plt.xticks(x, length_stats['Dataset'])
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

# ============================
# ANALYSIS AND VISUALIZATION FUNCTIONS
# ============================

def plot_training_curves(all_results):
    """Plot training curves for all experiments."""
    n_experiments = len(all_results)
    n_cols = 4
    n_rows = (n_experiments + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 5*n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    axes = axes.flatten()
    
    for i, (exp_name, result) in enumerate(all_results.items()):
        ax = axes[i]
        
        epochs = range(1, len(result['train_accs']) + 1)
        
        ax.plot(epochs, result['train_accs'], 'o-', color='blue', 
                linewidth=2, markersize=3, label='Train Acc', alpha=0.8)
        ax.plot(epochs, result['val_accs'], 's--', color='red', 
                linewidth=2, markersize=3, label='Val Acc', alpha=0.8)
        ax.axhline(y=result['test_acc'], color='green', linestyle=':', 
                   linewidth=2, label=f"Test: {result['test_acc']:.3f}", alpha=0.8)
        
        ax.set_title(f"{exp_name}", fontsize=9, fontweight='bold')
        ax.set_xlabel('Epochs')
        ax.set_ylabel('Accuracy')
        ax.legend(loc='lower right', fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1.0)
    
    # Hide unused subplots
    for i in range(len(all_results), len(axes)):
        axes[i].set_visible(False)
    
    plt.tight_layout()
    plt.show()

def plot_comparison_summary(all_results):
    """Create summary comparison plots."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    
    # 1. Model Type Comparison
    lstm_accs = [v['test_acc'] for k, v in all_results.items() if v['model_type'] == 'lstm']
    transformer_accs = [v['test_acc'] for k, v in all_results.items() if v['model_type'] == 'transformer']
    
    bp1 = axes[0, 0].boxplot([lstm_accs, transformer_accs], 
                      labels=['LSTM', 'Transformer'], patch_artist=True)
    colors = ['lightblue', 'lightcoral']
    for patch, color in zip(bp1['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    axes[0, 0].set_ylabel('Test Accuracy')
    axes[0, 0].set_title('Model Type Comparison', fontweight='bold')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2a. Architecture Comparison
    arch1_accs = [v['test_acc'] for k, v in all_results.items() if v['architecture'] == 1]
    arch2_accs = [v['test_acc'] for k, v in all_results.items() if v['architecture'] == 2]
    
    bp2a = axes[0, 1].boxplot([arch1_accs, arch2_accs], 
                      labels=['Shallower', 'Deeper'], patch_artist=True)
    for patch in bp2a['boxes']:
        patch.set_facecolor('lightblue')
        patch.set_alpha(0.7)
    
    axes[0, 1].set_ylabel('Test Accuracy')
    axes[0, 1].set_title('Architecture Depth Comparison', fontweight='bold')
    axes[0, 1].grid(True, alpha=0.3)
    
    # 2b. Depth Comparison by Model Type
    lstm_shallow = [v['test_acc'] for k, v in all_results.items() if v['model_type'] == 'lstm' and v['architecture'] == 1]
    lstm_deeper = [v['test_acc'] for k, v in all_results.items() if v['model_type'] == 'lstm' and v['architecture'] == 2]
    transformer_shallow = [v['test_acc'] for k, v in all_results.items() if v['model_type'] == 'transformer' and v['architecture'] == 1]
    transformer_deeper = [v['test_acc'] for k, v in all_results.items() if v['model_type'] == 'transformer' and v['architecture'] == 2]
    
    bp2b = axes[0, 2].boxplot([lstm_shallow, lstm_deeper, transformer_shallow, transformer_deeper], 
                      labels=['LSTM\n(Shallow)', 'LSTM\n(Deep)', 'Transformer\n(Shallow)', 'Transformer\n(Deep)'], 
                      patch_artist=True)
    colors = ['lightblue', 'blue', 'lightcoral', 'red']
    for patch, color in zip(bp2b['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    axes[0, 2].set_ylabel('Test Accuracy')
    axes[0, 2].set_title('Depth Comparison by Model Type', fontweight='bold')
    axes[0, 2].grid(True, alpha=0.3)
    
    # 3. Hyperparameter Set Comparison
    hp1_accs = [v['test_acc'] for k, v in all_results.items() if 'HP1' in k]
    hp2_accs = [v['test_acc'] for k, v in all_results.items() if 'HP2' in k]
    
    bp3 = axes[1, 0].boxplot([hp1_accs, hp2_accs], 
                      labels=['HP Set 1', 'HP Set 2'], patch_artist=True)
    colors = ['lightgreen', 'lightpink']
    for patch, color in zip(bp3['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    axes[1, 0].set_ylabel('Test Accuracy')
    axes[1, 0].set_title('Hyperparameter Set Comparison', fontweight='bold')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Regularization Comparison
    no_reg_accs = [v['test_acc'] for k, v in all_results.items() if v['regularizer'] == 'No_Reg']
    l2_reg_accs = [v['test_acc'] for k, v in all_results.items() if v['regularizer'] == 'L2_Reg']
    
    bp4 = axes[1, 1].boxplot([no_reg_accs, l2_reg_accs], 
                      labels=['Without L2 Reg', 'With L2 Reg'], patch_artist=True)
    colors = ['lightcoral', 'lightyellow']
    for patch, color in zip(bp4['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)
    
    axes[1, 1].set_ylabel('Test Accuracy')
    axes[1, 1].set_title('Regularization Comparison', fontweight='bold')
    axes[1, 1].grid(True, alpha=0.3)
    
    # 5. Overall Performance Distribution
    all_accs = [v['test_acc'] for v in all_results.values()]
    
    axes[1, 2].hist(all_accs, bins=10, alpha=0.7, color='lightsteelblue', edgecolor='black')
    axes[1, 2].axvline(np.mean(all_accs), color='red', linestyle='--', linewidth=2, 
                       label=f'Mean: {np.mean(all_accs):.3f}')
    axes[1, 2].axvline(np.median(all_accs), color='green', linestyle='--', linewidth=2, 
                       label=f'Median: {np.median(all_accs):.3f}')
    axes[1, 2].set_xlabel('Test Accuracy')
    axes[1, 2].set_ylabel('Frequency')
    axes[1, 2].set_title('Overall Performance Distribution', fontweight='bold')
    axes[1, 2].legend()
    axes[1, 2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def plot_validation_curves(all_results):
    """Plot validation curves for all models."""
    # Plot 1: All models on single plot
    plt.figure(figsize=(14, 10))
    
    colors = ['blue', 'red', 'green', 'orange', 'purple', 'brown', 'pink', 'gray', 
              'olive', 'cyan', 'magenta', 'yellow', 'black', 'navy', 'teal', 'lime']
    markers = ['o', 's', '^', 'v', 'D', 'p', '*', 'h', 
               'X', 'P', 'd', '>', '<', '8', 'H', '+']
    
    for i, (exp_name, result) in enumerate(all_results.items()):
        epochs = range(1, len(result['val_accs']) + 1)
        label = f"{exp_name} (Test: {result['test_acc']:.3f})"
        
        plt.plot(epochs, result['val_accs'], 
                marker=markers[i % len(markers)], color=colors[i % len(colors)], 
                linewidth=2, markersize=4, alpha=0.8, label=label)
    
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Validation Accuracy', fontsize=12)
    plt.title(f'Validation Accuracy Curves for All {len(all_results)} Models', fontsize=14, fontweight='bold')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.ylim(0.5, 1.0)
    
    plt.tight_layout()
    plt.show()
    
    # Plot 2: Grouped by model type
    plt.figure(figsize=(16, 8))
    
    # LSTM models subplot
    plt.subplot(1, 2, 1)
    lstm_results = {k: v for k, v in all_results.items() if v['model_type'] == 'lstm'}
    for i, (exp_name, result) in enumerate(lstm_results.items()):
        epochs = range(1, len(result['val_accs']) + 1)
        label = f"{exp_name} (Test: {result['test_acc']:.3f})"
        plt.plot(epochs, result['val_accs'], 
                marker=markers[i % len(markers)], linewidth=2, markersize=4, alpha=0.8,
                label=label)
    
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Validation Accuracy', fontsize=12)
    plt.title('LSTM Models - Validation Curves', fontsize=13, fontweight='bold')
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.ylim(0.5, 1.0)
    
    # Transformer models subplot
    plt.subplot(1, 2, 2)
    transformer_results = {k: v for k, v in all_results.items() if v['model_type'] == 'transformer'}
    for i, (exp_name, result) in enumerate(transformer_results.items()):
        epochs = range(1, len(result['val_accs']) + 1)
        label = f"{exp_name} (Test: {result['test_acc']:.3f})"
        plt.plot(epochs, result['val_accs'], 
                marker=markers[i % len(markers)], linewidth=2, markersize=4, alpha=0.8,
                label=label)
    
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Validation Accuracy', fontsize=12)
    plt.title('Transformer Models - Validation Curves', fontsize=13, fontweight='bold')
    plt.legend(fontsize=9)
    plt.grid(True, alpha=0.3)
    plt.ylim(0.5, 1.0)
    
    plt.tight_layout()
    plt.show()

def plot_top5_models(all_results):
    """Create visualizations for top 5 models."""
    sorted_results = sorted(all_results.items(), key=lambda x: x[1]['test_acc'], reverse=True)
    top5_results = dict(sorted_results[:5])
    
    plt.figure(figsize=(14, 8))
    
    # Top 5 Test Accuracies
    names = list(top5_results.keys())
    accs = [result['test_acc'] for result in top5_results.values()]
    colors = ['gold', 'silver', '#CD7F32', 'lightblue', 'lightgreen']
    
    bars = plt.bar(range(len(names)), accs, color=colors, alpha=0.8)
    plt.xlabel('Top 5 Models', fontsize=12)
    plt.ylabel('Test Accuracy', fontsize=12)
    plt.title('Top 5 Model Accuracies', fontsize=14, fontweight='bold')
    plt.xticks(range(len(names)), [f"#{i+1}" for i in range(len(names))], fontsize=10)
    plt.grid(True, alpha=0.3)
    
    # Add accuracy values on bars
    for bar, acc, name in zip(bars, accs, names):
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.002,
                f'{acc:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
        plt.text(bar.get_x() + bar.get_width()/2., height - 0.02,
                name.replace('_', '\n'), ha='center', va='top', fontsize=8, rotation=0)
    
    plt.tight_layout()
    plt.show()
    
    # Top 5 validation curves
    plt.figure(figsize=(12, 8))
    for i, (name, result) in enumerate(top5_results.items()):
        epochs = range(1, len(result['train_accs']) + 1)
        plt.plot(epochs, result['val_accs'], 'o-', label=f"#{i+1}: {name} ({result['test_acc']:.3f})", 
                linewidth=2, markersize=3, alpha=0.8)
    
    plt.xlabel('Epochs', fontsize=12)
    plt.ylabel('Validation Accuracy', fontsize=12)
    plt.title('Top 5 Models - Validation Curves', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_ranked_performance(all_results):
    """Create enhanced visualization showing all models ranked by performance."""
    sorted_results = sorted(all_results.items(), key=lambda x: x[1]['test_acc'], reverse=True)
    
    plt.figure(figsize=(14, max(8, len(all_results) * 0.4)))
    
    exp_names = [result[0] for result in sorted_results]
    accuracies = [result[1]['test_acc'] for result in sorted_results]
    
    # Reverse for top-down display
    exp_names = exp_names[::-1]
    accuracies = accuracies[::-1]
    
    # Enhanced color scheme
    colors = []
    for name in exp_names:
        if 'LSTM' in name:
            if 'HP1' in name and 'No_Reg' in name:
                colors.append('darkblue')
            elif 'HP1' in name and 'L2_Reg' in name:
                colors.append('blue')
            elif 'HP2' in name and 'No_Reg' in name:
                colors.append('lightblue')
            else:
                colors.append('skyblue')
        else:  # Transformer
            if 'HP1' in name and 'No_Reg' in name:
                colors.append('darkred')
            elif 'HP1' in name and 'L2_Reg' in name:
                colors.append('red')
            elif 'HP2' in name and 'No_Reg' in name:
                colors.append('lightcoral')
            else:
                colors.append('pink')
    
    bars = plt.barh(range(len(exp_names)), accuracies, alpha=0.8, height=0.7, color=colors)
    
    plt.ylabel('Experiments (Best to Worst)', fontsize=12)
    plt.xlabel('Test Accuracy', fontsize=12)
    plt.title(f'Test Accuracy for All {len(all_results)} Experiments (Ranked)', fontsize=14, fontweight='bold')
    
    plt.yticks(range(len(exp_names)), exp_names, fontsize=9)
    plt.grid(True, alpha=0.3, axis='x')
    
    # Add accuracy values as labels
    for i, (name, acc) in enumerate(zip(exp_names, accuracies)):
        plt.text(acc + 0.001, i, f'{acc:.4f}', 
                 ha='left', va='center', fontsize=8, fontweight='bold')
    
    # Add rank numbers
    for i, rank in enumerate(range(len(exp_names), 0, -1)):
        plt.text(min(accuracies) - 0.005, i, f'#{rank}', 
                 ha='right', va='center', fontsize=8, fontweight='bold', color='gray')
    
    # Enhanced legend
    legend_elements = [
        plt.Rectangle((0, 0), 1, 1, facecolor='darkblue', alpha=0.8, label='LSTM HP1 No_Reg'),
        plt.Rectangle((0, 0), 1, 1, facecolor='blue', alpha=0.8, label='LSTM HP1 L2_Reg'),
        plt.Rectangle((0, 0), 1, 1, facecolor='lightblue', alpha=0.8, label='LSTM HP2 No_Reg'),
        plt.Rectangle((0, 0), 1, 1, facecolor='skyblue', alpha=0.8, label='LSTM HP2 L2_Reg'),
        plt.Rectangle((0, 0), 1, 1, facecolor='darkred', alpha=0.8, label='Transformer HP1 No_Reg'),
        plt.Rectangle((0, 0), 1, 1, facecolor='red', alpha=0.8, label='Transformer HP1 L2_Reg'),
        plt.Rectangle((0, 0), 1, 1, facecolor='lightcoral', alpha=0.8, label='Transformer HP2 No_Reg'),
        plt.Rectangle((0, 0), 1, 1, facecolor='pink', alpha=0.8, label='Transformer HP2 L2_Reg')
    ]
    
    plt.legend(handles=legend_elements, bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=9)
    plt.tight_layout()
    plt.show()

def plot_generalization_error_analysis(all_results):
    """Analyze and plot generalization errors with confidence intervals."""
    print("\nGeneralization Error Analysis")
    print("="*60)
    
    generalization_data = []
    for exp_name, result in all_results.items():
        test_acc = result['test_acc']
        ci_lower, ci_upper = result['confidence_interval']
        
        gen_error = 1 - test_acc
        margin_of_error = (ci_upper - ci_lower) / 2
        hp_set = 'HP1' if 'HP1' in exp_name else 'HP2'
        
        generalization_data.append({
            'experiment': exp_name,
            'test_accuracy': test_acc,
            'generalization_error': gen_error,
            'ci_lower': ci_lower,
            'ci_upper': ci_upper,
            'margin_of_error': margin_of_error,
            'model_type': result['model_type'],
            'architecture': result['architecture'],
            'hyperparameter_set': hp_set,
            'regularizer': result['regularizer']
        })
    
    df = pd.DataFrame(generalization_data)
    df = df.sort_values('generalization_error')
    
    # Print detailed results
    print(f"{'Experiment':<25} {'Gen Error':<10} {'95% CI':<20} {'Margin':<8} {'HP Set':<6} {'Regularizer':<8}")
    print("-" * 85)
    for _, row in df.iterrows():
        ci_str = f"[{row['ci_lower']:.4f}, {row['ci_upper']:.4f}]"
        print(f"{row['experiment']:<25} {row['generalization_error']:<10.4f} {ci_str:<20} ±{row['margin_of_error']:<7.4f} {row['hyperparameter_set']:<6} {row['regularizer']:<8}")
    
    # Visualization: Generalization Error with Confidence Intervals
    plt.figure(figsize=(max(14, len(df) * 0.8), 8))
    
    x_pos = range(len(df))
    plt.errorbar(x_pos, df['generalization_error'], 
                 yerr=df['margin_of_error'], 
                 fmt='o', capsize=5, capthick=2, elinewidth=2,
                 markersize=8, alpha=0.8)
    
    colors = ['blue' if mt == 'lstm' else 'red' for mt in df['model_type']]
    plt.scatter(x_pos, df['generalization_error'], c=colors, s=100, alpha=0.7, zorder=5)
    
    plt.xlabel('Experiments (ranked by generalization error)', fontsize=12)
    plt.ylabel('Generalization Error', fontsize=12)
    plt.title(f'Generalization Error with 95% Confidence Intervals for All {len(df)} Models\n(Lower is Better)', 
              fontsize=14, fontweight='bold')
    plt.xticks(x_pos, [f"{i+1}" for i in range(len(df))], rotation=0)
    plt.grid(True, alpha=0.3)
    
    # Add legend
    lstm_patch = plt.scatter([], [], c='blue', s=100, alpha=0.7, label='LSTM')
    transformer_patch = plt.scatter([], [], c='red', s=100, alpha=0.7, label='Transformer')
    plt.legend(handles=[lstm_patch, transformer_patch], fontsize=10)
    
    # Add experiment names
    font_size = max(6, 10 - len(df) // 4)
    for i, exp_name in enumerate(df['experiment']):
        if i >= len(df) - 5:
            plt.text(i, df.iloc[i]['generalization_error'] - df.iloc[i]['margin_of_error'] - 0.005,
                     exp_name.replace('_', '\n'), ha='center', va='top', fontsize=font_size, rotation=0)
        else:
            plt.text(i, df.iloc[i]['generalization_error'] + df.iloc[i]['margin_of_error'] + 0.005,
                     exp_name.replace('_', '\n'), ha='center', va='bottom', fontsize=font_size, rotation=0)
    
    plt.tight_layout()
    plt.show()
    
    return df

def print_comprehensive_summary(all_results):
    """Print comprehensive analysis summary."""
    sorted_results = sorted(all_results.items(), key=lambda x: x[1]['test_acc'], reverse=True)
    
    print("\n" + "="*80)
    print("COMPREHENSIVE PERFORMANCE ANALYSIS")
    print("="*80)
    
    # TOP 5 ACCURACY MODELS
    print("\n" + "="*60)
    print("TOP 5 PERFORMING MODELS")
    print("="*60)
    
    for i, (exp_name, result) in enumerate(sorted_results[:5]):
        ci_lower, ci_upper = result['confidence_interval']
        overfitting = result['train_accs'][-1] - result['val_accs'][-1]
        
        print(f"\n{i+1}. {exp_name}:")
        print(f"   Test Accuracy: {result['test_acc']:.4f}")
        print(f"   Model Type: {result['model_type'].upper()}")
        print(f"   Architecture: {result['architecture']}")
        print(f"   Learning Rate: {result['hyperparameters']['learning_rate']}")
        print(f"   Dropout Rate: {result['hyperparameters']['dropout_rate']}")
        print(f"   Regularization: {result['regularizer']}")
        print(f"   Epochs Trained: {result['epochs_trained']}")
        print(f"   Generalization Error 95% CI: [{ci_lower:.4f}, {ci_upper:.4f}]")
        print(f"   Overfitting Gap: {overfitting:.4f}")
    
    # Analysis by categories
    lstm_accs = [v['test_acc'] for k, v in all_results.items() if v['model_type'] == 'lstm']
    transformer_accs = [v['test_acc'] for k, v in all_results.items() if v['model_type'] == 'transformer']
    
    arch1_accs = [v['test_acc'] for k, v in all_results.items() if v['architecture'] == 1]
    arch2_accs = [v['test_acc'] for k, v in all_results.items() if v['architecture'] == 2]
    
    hp1_accs = [v['test_acc'] for k, v in all_results.items() if 'HP1' in k]
    hp2_accs = [v['test_acc'] for k, v in all_results.items() if 'HP2' in k]
    
    no_reg_accs = [v['test_acc'] for k, v in all_results.items() if v['regularizer'] == 'No_Reg']
    l2_reg_accs = [v['test_acc'] for k, v in all_results.items() if v['regularizer'] == 'L2_Reg']
    
    print(f"\n" + "="*80)
    print("FINAL ANALYSIS SUMMARY")
    print("="*80)
    
    print(f"\nModel Type Performance:")
    if lstm_accs:
        print(f"  LSTM: {np.mean(lstm_accs):.4f} ± {np.std(lstm_accs):.4f} (n={len(lstm_accs)})")
    if transformer_accs:
        print(f"  Transformer: {np.mean(transformer_accs):.4f} ± {np.std(transformer_accs):.4f} (n={len(transformer_accs)})")
    
    print(f"\nArchitecture Performance:")
    if arch1_accs:
        print(f"  Architecture 1 (Simple): {np.mean(arch1_accs):.4f} ± {np.std(arch1_accs):.4f} (n={len(arch1_accs)})")
    if arch2_accs:
        print(f"  Architecture 2 (Deeper): {np.mean(arch2_accs):.4f} ± {np.std(arch2_accs):.4f} (n={len(arch2_accs)})")
    
    print(f"\nHyperparameter Set Performance:")
    if hp1_accs:
        print(f"  HP Set 1 (LR=0.001, DR=0.3): {np.mean(hp1_accs):.4f} ± {np.std(hp1_accs):.4f} (n={len(hp1_accs)})")
    if hp2_accs:
        print(f"  HP Set 2 (LR=0.0005, DR=0.5): {np.mean(hp2_accs):.4f} ± {np.std(hp2_accs):.4f} (n={len(hp2_accs)})")
    
    print(f"\nRegularization Performance:")
    if no_reg_accs:
        print(f"  No Regularization: {np.mean(no_reg_accs):.4f} ± {np.std(no_reg_accs):.4f} (n={len(no_reg_accs)})")
    if l2_reg_accs:
        print(f"  L2 Regularization: {np.mean(l2_reg_accs):.4f} ± {np.std(l2_reg_accs):.4f} (n={len(l2_reg_accs)})")
    
    all_accs = [v['test_acc'] for v in all_results.values()]
    total_epochs = sum([v['epochs_trained'] for v in all_results.values()])
    early_stopped = len([v for v in all_results.values() if v['epochs_trained'] < 30])
    
    print(f"\nOverall Performance:")
    print(f"  Mean Test Accuracy: {np.mean(all_accs):.4f} ± {np.std(all_accs):.4f}")
    print(f"  Best Test Accuracy: {np.max(all_accs):.4f}")
    print(f"  Total Training Epochs: {total_epochs}")
    print(f"  Early Stopping Rate: {early_stopped}/{len(all_results)} ({early_stopped/len(all_results)*100:.1f}%)")
    
    print(f"\nModel Count Summary:")
    print(f"  Total models: {len(all_results)}")
    print(f"  LSTM models: {len(lstm_accs)}")
    print(f"  Transformer models: {len(transformer_accs)}")
    
    # Best and worst models
    best_exp = max(all_results.items(), key=lambda x: x[1]['test_acc'])
    worst_exp = min(all_results.items(), key=lambda x: x[1]['test_acc'])
    
    print(f"\nBEST PERFORMING MODEL:")
    print(f"  Experiment: {best_exp[0]}")
    print(f"  Test Accuracy: {best_exp[1]['test_acc']:.4f}")
    print(f"  Model Type: {best_exp[1]['model_type'].upper()}")
    print(f"  Architecture: {best_exp[1]['architecture']}")
    print(f"  Hyperparameters: {best_exp[1]['hyperparameters']}")
    print(f"  Regularization: {best_exp[1]['regularizer']}")
    
    print(f"\nWORST PERFORMING MODEL:")
    print(f"  Experiment: {worst_exp[0]}")
    print(f"  Test Accuracy: {worst_exp[1]['test_acc']:.4f}")

def run_comprehensive_analysis(all_results):
    """Run complete analysis with all visualizations and summaries."""
    print("="*80)
    print("COMPREHENSIVE ANALYSIS AND VISUALIZATION")
    print("="*80)
    
    print(f"Analyzing {len(all_results)} experiments...")
    
    # Print summary first
    print_comprehensive_summary(all_results)
    
    # Generate visualizations
    print("\n1. Plotting training curves...")
    plot_training_curves(all_results)
    
    print("\n2. Plotting comparison summary...")
    plot_comparison_summary(all_results)
    
    print("\n3. Plotting validation curves...")
    plot_validation_curves(all_results)
    
    print("\n4. Plotting top 5 models...")
    plot_top5_models(all_results)
    
    print("\n5. Plotting ranked performance...")
    plot_ranked_performance(all_results)
    
    print("\n6. Analyzing generalization errors...")
    df = plot_generalization_error_analysis(all_results)
    
    print("\n" + "="*80)
    print("ANALYSIS COMPLETED SUCCESSFULLY!")
    print("="*80)
    
    return df

