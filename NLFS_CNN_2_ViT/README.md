Neural Loss Function Evolution with CNNs and ViTs (PyTorch)

Acknowledgments
This is a PyTorch port of the original TensorFlow implementation by Brandon Morgan and Dean Hougen. The core evolutionary algorithm and loss function representation remain unchanged, with adaptations for:

PyTorch framework
CNN and Vision Transformer architectures
Real-time TensorBoard monitoring
Automatic checkpoint resume


This project implements a genetic search over symbolic loss functions for image classification with CNNs and Vision Transformers on CIFAR-10. Loss candidates are evolved using a two-stage fitness scheme: initial screening with smaller models, followed by evaluation with larger models and RandAugment.

Requirements and data
Python 3.10+ with PyTorch, torchvision, numpy and TensorBoard installed. CIFAR-10 is downloaded automatically by the data loaders. A CUDA-capable GPU is assumed for the full evolution run.

High-level workflow
Loss function evolution uses a large random initial population of candidate losses, evaluates them on CIFAR-10 with a short training run using smaller models, keeps the best candidates, then evolves them for several stages using stronger models with RandAugment. The algorithm runs for 8 stages of 100 iterations each (800 total iterations), saving checkpoints after each stage.

Main files and their role

cnn_model.py
Defines CNN architectures used in the project. These models are used during evolution for fitness evaluation.

vit_model.py
Defines the Vision Transformer architectures used in the project (ViT-Tiny, ViT-Small, ViT-Base) with configurable image size and number of classes. These models are used both during evolution and for final evaluation.

data_augmentation.py
Provides CIFAR-10 data loaders, resizing utilities and RandAugment; includes options for standard training and RandAug pipelines.

loss_function_evolution.py
Implements the core evolutionary algorithm: representation of symbolic loss functions as graphs, mutation and selection operators, and the main loop over stages/iterations. It orchestrates initialization, selection of top candidates and progressive evolution of the population.

fitness_functions.py
Defines the fitness functions used by the genetic algorithm. Contains the two-stage fitness: a fast screening phase with smaller models on smaller images, followed by a more expensive evaluation with larger models and RandAugment on CIFAR-10. These fitness values drive selection during evolution.

tensorboard_logger.py and add_tensorboard.py
Utility modules for logging evolution metrics, loss expressions and training statistics to TensorBoard. They are used by loss_function_evolution.py and the evolution runner to monitor convergence, population diversity and best fitness over time.

run_evolution_with_tensorboard.py
Convenience script that sets up the device, logging directories and configuration, then launches loss_function_evolution.py with TensorBoard logging enabled. Use this to reproduce the full search over loss functions on CIFAR-10.

final_loss_testing.py
Script for evaluating one or more selected loss functions (e.g. cross-entropy and the best evolved loss) outside the GA loop. It runs controlled training jobs on models using the fitness-style configurations and records validation accuracy, enabling a clean comparison independent of the evolution process.

loss_projection.py
Experimental script for testing how evolved loss functions behave under alternative evaluation setups (for example, different model sizes or training schedules) without re-running the entire evolutionary search. Intended for transfer and robustness analysis.

How to reproduce the experiments (high level)
Use run_evolution_with_tensorboard.py to run the loss-function evolution on CIFAR-10 until a best loss function has been identified and saved. The script will initialize 1000 random loss functions, screen them with smaller models, select the top candidates, then evolve them for 8 stages. Checkpoints are saved automatically after each stage. Monitor progress with TensorBoard by running `tensorboard --logdir=runs` in a separate terminal. After evolution completes, use final_loss_testing.py to evaluate the best evolved loss function against cross-entropy.
