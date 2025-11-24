#!/usr/bin/env python
# coding: utf-8

# In[ ]:


"""
Main training loop for IMDB sentiment analysis experiments.
Runs all model combinations and saves results for analysis.
"""

import os
import warnings
warnings.filterwarnings('ignore')

import tensorflow as tf
from util import (
    set_random_seeds, load_and_preprocess_data, train_model_keras,
    evaluate_test_accuracy, calculate_confidence_interval, plot_confusion_matrix,
    save_results, load_results, create_experiment_combinations,
    run_data_exploration, run_comprehensive_analysis
)
from model import create_model

def run_single_experiment(experiment_config, data, experiment_counter, total_experiments):
    """
    Run a single experiment with given configuration.
    
    Args:
        experiment_config (dict): Configuration for the experiment
        data (tuple): (train_data, val_data, test_data)
        experiment_counter (int): Current experiment number
        total_experiments (int): Total number of experiments
    
    Returns:
        tuple: (experiment_name, results_dict)
    """
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = data
    
    model_type = experiment_config['model_type']
    architecture = experiment_config['architecture']
    hyperparams = experiment_config['hyperparameters']
    
    # Generate experiment name
    exp_name = f"{model_type.upper()}{architecture}_{hyperparams['hp_name']}_{hyperparams['reg_name']}"
    
    print(f"\n{'='*60}")
    print(f"EXPERIMENT {experiment_counter}/{total_experiments}: {exp_name}")
    print(f"Model Type: {model_type.upper()}, Architecture: {architecture}")
    print(f"Learning Rate: {hyperparams['learning_rate']}, Dropout: {hyperparams['dropout_rate']}")
    print(f"Regularization: {'L2(0.001)' if hyperparams['regularizer'] else 'None'}")
    attention_type = 'Bahdanau-style' if model_type in ['lstm', 'gru'] else 'Multi-Head Self-Attention'
    print(f"Attention: {attention_type}")
    print(f"{'='*60}")
    
    # Create model
    model = create_model(
        model_type=model_type,
        variant=architecture,
        regularizer=hyperparams['regularizer'],
        dropout_rate=hyperparams['dropout_rate']
    )
    
    print(f"\nModel Architecture Summary:")
    model.summary()
    
    # Train model
    model, history = train_model_keras(
        model, X_train, y_train, X_val, y_val,
        learning_rate=hyperparams['learning_rate'],
        epochs=50,
        patience=5
    )
    
    # Evaluate on test set
    test_acc, test_pred, test_true, test_probs = evaluate_test_accuracy(model, X_test, y_test)
    
    # Calculate confidence intervals
    n_test_samples = len(test_true)
    ci_lower, ci_upper = calculate_confidence_interval(test_acc, n_test_samples)
    
    # Plot confusion matrix
    print(f"\nGenerating confusion matrix for {exp_name}...")
    cm = plot_confusion_matrix(test_true, test_pred, exp_name)
    
    # Store results
    results = {
        'model_type': model_type,
        'architecture': architecture,
        'optimizer': 'adam',
        'hyperparameters': hyperparams,
        'regularizer': hyperparams['reg_name'],
        'train_losses': history.history['loss'],
        'val_losses': history.history['val_loss'],
        'train_accs': history.history['accuracy'],
        'val_accs': history.history['val_accuracy'],
        'test_acc': test_acc,
        'test_predictions': test_pred,
        'test_labels': test_true,
        'test_probabilities': test_probs.flatten(),
        'confidence_interval': (ci_lower, ci_upper),
        'epochs_trained': len(history.history['loss']),
        'confusion_matrix': cm,
        'attention_type': attention_type
    }
    
    print(f"\nFinal Results:")
    print(f"  Test Accuracy: {test_acc:.4f}")
    print(f"  Generalization Error 95% CI: [{ci_lower:.4f}, {ci_upper:.4f}]")
    print(f"  Epochs Trained: {len(history.history['loss'])}")
    print(f"  Attention Type: {attention_type}")
    
    # Clear memory
    del model
    tf.keras.backend.clear_session()
    
    return exp_name, results

def main():
    """Main function to run all experiments."""
    # Set random seeds for reproducibility
    set_random_seeds(2025)
    
    print("="*80)
    print("IMDB SENTIMENT ANALYSIS - COMPREHENSIVE EXPERIMENTS")
    print("Testing 2 architectures × 2 model types × 4 hyperparameter sets = 16 experiments")
    print("="*80)
    
    # Ask user what they want to do
    print("\nWhat would you like to do?")
    print("1. Run data exploration only")
    print("2. Run training experiments only")
    print("3. Run analysis on existing results only")
    print("4. Run everything (exploration + experiments + analysis)")
    print("5. Run experiments + analysis (skip exploration)")
    
    choice = input("\nEnter your choice (1-5): ").strip()
    
    if choice == '1':
        # Run data exploration only
        run_data_exploration()
        return
    
    elif choice == '3':
        # Run analysis only
        results_file = 'imdb_all_results_with_attention_complete.pkl'
        all_results = load_results(results_file)
        
        if not all_results:
            print("No results found. Please run experiments first.")
            return
        
        run_comprehensive_analysis(all_results)
        return
    
    # For choices 2, 4, 5 - we need to run experiments
    if choice == '4':
        # Run exploration first
        run_data_exploration()
    
    # Load and preprocess data
    print("\nLoading and preprocessing data...")
    (X_train, y_train), (X_val, y_val), (X_test, y_test), tokenizer = load_and_preprocess_data()
    data = ((X_train, y_train), (X_val, y_val), (X_test, y_test))
    
    # Load existing results if available
    results_file = 'imdb_all_results_with_attention_complete.pkl'
    all_results = load_results(results_file)
    
    # Create experiment combinations
    experiment_combinations = create_experiment_combinations()
    total_experiments = len(experiment_combinations)
    
    print(f"\nTotal experiments to run: {total_experiments}")
    print(f"Existing results: {len(all_results)}")
    
    # Run experiments
    experiment_counter = 0
    new_experiments = 0
    
    for experiment_config in experiment_combinations:
        experiment_counter += 1
        
        # Generate experiment name to check if it already exists
        exp_name = f"{experiment_config['model_type'].upper()}{experiment_config['architecture']}_{experiment_config['hyperparameters']['hp_name']}_{experiment_config['hyperparameters']['reg_name']}"
        
        # Skip if already exists
        if exp_name in all_results:
            print(f"\nSkipping {exp_name} - already exists ({experiment_counter}/{total_experiments})")
            continue
        
        # Run the experiment
        exp_name, results = run_single_experiment(
            experiment_config, data, experiment_counter, total_experiments
        )
        
        # Store results
        all_results[exp_name] = results
        new_experiments += 1
        
        # Save results periodically (every 2 experiments)
        if new_experiments % 2 == 0:
            save_results(all_results, results_file)
            print(f"Intermediate save completed. Total experiments: {len(all_results)}")
    
    # Final save
    save_results(all_results, results_file)
    
    print(f"\n{'='*80}")
    print("ALL EXPERIMENTS COMPLETED!")
    print(f"New experiments run: {new_experiments}")
    print(f"Total experiments: {len(all_results)}")
    print(f"Results saved to '{results_file}'")
    print(f"{'='*80}")
    
    # Print summary of all experiments
    print(f"\nEXPERIMENT SUMMARY:")
    print("-" * 80)
    sorted_results = sorted(all_results.items(), key=lambda x: x[1]['test_acc'], reverse=True)
    
    for i, (exp_name, result) in enumerate(sorted_results, 1):
        print(f"{i:2d}. {exp_name}: {result['test_acc']:.4f} accuracy "
              f"({result['epochs_trained']} epochs)")
    
    # Show top 3 models
    print(f"\nTOP 3 MODELS:")
    for i, (exp_name, result) in enumerate(sorted_results[:3], 1):
        ci_lower, ci_upper = result['confidence_interval']
        print(f"\n{i}. {exp_name}:")
        print(f"   Test Accuracy: {result['test_acc']:.4f}")
        print(f"   95% CI: [{ci_lower:.4f}, {ci_upper:.4f}]")
        print(f"   Model: {result['model_type'].upper()} Architecture {result['architecture']}")
        print(f"   Hyperparameters: {result['hyperparameters']['learning_rate']} LR, {result['hyperparameters']['dropout_rate']} DR")
        print(f"   Regularization: {result['regularizer']}")
        print(f"   Epochs: {result['epochs_trained']}")
    
    # Run analysis if requested
    if choice in ['4', '5']:
        print(f"\nRunning comprehensive analysis...")
        run_comprehensive_analysis(all_results)
    else:
        # Ask user if they want to run analysis
        run_analysis = input(f"\nRun comprehensive analysis and visualization? (y/n): ").lower().strip() == 'y'
        if run_analysis:
            run_comprehensive_analysis(all_results)

if __name__ == "__main__":
    main()

