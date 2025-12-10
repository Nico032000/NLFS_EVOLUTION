Neural Loss Function Evolution with Graph Neural Networks (PyTorch)

Acknowledgments
This is a PyTorch port of the original TensorFlow implementation by Brandon Morgan and Dean Hougen. The core evolutionary algorithm and loss function representation remain unchanged, with adaptations for:

PyTorch framework
Graph Isomorphism Network (GIN) architecture
Graph classification on TU datasets
Real time TensorBoard monitoring
Automatic checkpoint resume


This project implements a genetic search over symbolic loss functions for graph classification with Graph Isomorphism Networks (GIN) on TU datasets (MUTAG, PROTEINS, PTC_MR, NCI1). Loss candidates are evolved using a robust fitness scheme that penalizes overfitting, evaluating generalization performance across multiple graph datasets.

Requirements and data
Python 3.10+ with PyTorch, numpy and TensorBoard installed. TU datasets (MUTAG, PROTEINS, etc.) are downloaded automatically by the data loaders. A CUDA capable GPU is assumed for the full evolution run.

High level workflow
Loss function evolution uses a large random initial population of candidate losses, evaluates them on graph classification tasks with GIN models, keeps the best candidates, then evolves them for 40 stages using a robust fitness function that penalizes overfitting. The algorithm runs for 40 stages of 100 iterations each (4000 total iterations), saving checkpoints after each stage. Fitness evaluation uses a two stage approach: initial screening with smaller GIN models, followed by evaluation with larger models and cross dataset validation.

Main files and their role

gin_model.py
Defines the Graph Isomorphism Network (GIN) architectures used in the project (GIN Tiny, GIN Small, GIN Medium) with configurable hidden dimensions and number of layers. These models are used both during evolution and for final evaluation on graph classification tasks.

tu_data_loader.py
Provides TU dataset loaders for graph classification datasets (MUTAG, PROTEINS, PTC_MR, NCI1). Handles automatic download, graph data preprocessing, train/val/test splits, and batching for graph neural networks.

loss_function_evolution.py
Implements the core evolutionary algorithm: representation of symbolic loss functions as graphs, mutation and selection operators, and the main loop over stages/iterations. It orchestrates initialization, selection of top candidates and progressive evolution of the population.

gin_fitness_functions.py
Defines the fitness functions used by the genetic algorithm. Contains fitness evaluation functions for different GIN model sizes and a robust fitness calculation that penalizes overfitting by considering the gap between training and validation accuracy. Supports evaluation on multiple datasets for better generalization assessment.

tensorboard_logger.py
Utility module for logging evolution metrics, loss expressions and training statistics to TensorBoard. Used to monitor convergence, population diversity and best fitness over time during evolution.

run_auto.sh
Convenience script that sets up the device, logging directories and configuration, then launches the evolution with TensorBoard logging enabled. Handles automatic checkpoint detection and resume. Use this to reproduce the full search over loss functions on graph classification datasets.

How to reproduce the experiments (high level)
Use run_auto.sh to run the loss function evolution on TU datasets (default: MUTAG) until a best loss function has been identified and saved. The script will initialize 1000 random loss functions, screen them with smaller GIN models, select the top candidates, then evolve them for 40 stages (4000 iterations total). Checkpoints are saved automatically after each stage. Monitor progress with TensorBoard by running `tensorboard   logdir=runs` in a separate terminal. The evolution uses a robust fitness function that penalizes overfitting, encouraging better generalization across different graph datasets.

