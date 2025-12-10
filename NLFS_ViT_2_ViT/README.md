Neural Loss Function Evolution with ViTs (PyTorch)

Acknowledgments
This is a PyTorch port of the original TensorFlow implementation by Brandon Morgan and Dean Hougen. The core evolutionary algorithm and loss function representation remain unchanged, with adaptations for:

PyTorch framework
Vision Transformer architecture
Real-time TensorBoard monitoring
Automatic checkpoint resume


This project implements a genetic search over symbolic loss functions for image classification with Vision Transformers on CIFAR-10. Loss candidates are evolved using a two-stage fitness scheme, and the best evolved loss is then compared to cross-entropy on long training runs with both clean labels and 30% noisy labels, for a small ViT and a RandAugmented ViT-Tiny configuration. 

Requirements and data
Python 3.10+ with PyTorch, torchvision, numpy and TensorBoard installed. CIFAR-10 is downloaded automatically by the data loaders; CIFAR-100 support is included but not required for the main experiments. A CUDA-capable GPU is assumed for the full evolution run.

High-level workflow
Loss function evolution uses a large random initial population of candidate losses, evaluates them on CIFAR-10 with a short ViT-Tiny run, keeps the best candidates, then evolves them for several stages using a stronger ViT-Small model with RandAugment. The final best loss expression is then taken and re-evaluated on long 100-epoch runs, side by side with cross-entropy, first on clean labels and then on a version of CIFAR-10 where 30% of training labels are randomly corrupted. Validation accuracy curves and checkpoints are saved for analysis.

Main files and their role

vit_model.py
Defines the Vision Transformer architectures used in the project (ViT-Nano, ViT-Tiny, ViT-Small, ViT-Base) with configurable image size and number of classes. These models are used both during evolution and in the final clean/noisy label experiments. 

data_augmentation.py
Provides CIFAR-10 / CIFAR-100 data loaders, resizing utilities and RandAugment; includes options for standard training, RandAug pipelines and (in this project) injecting label noise for the noisy-label experiments.

loss_function_evolution.py
Implements the core evolutionary algorithm: representation of symbolic loss functions as graphs, mutation and selection operators, and the main loop over stages/iterations. It orchestrates initialization, selection of top candidates and progressive evolution of the population. 

fitness_functions.py
Defines the fitness functions used by the genetic algorithm. In particular, it contains the two-stage ViT fitness: a fast screening phase with ViT-Tiny on smaller images, followed by a more expensive evaluation with ViT-Small and RandAugment on CIFAR-10. These fitness values drive selection during evolution. 

tensorboard_logger.py and add_tensorboard.py
Utility modules for logging evolution metrics, loss expressions and training statistics to TensorBoard. They are used by loss_function_evolution.py and the evolution runner to monitor convergence, population diversity and best fitness over time. 

run_evolution_with_tensorboard.py
Convenience script that sets up the device, logging directories and configuration, then launches loss_function_evolution.py with TensorBoard logging enabled. Use this to reproduce the full search over loss functions on CIFAR-10.

final_loss_testing.py
Script for evaluating one or more selected loss functions (e.g. cross-entropy and the best evolved loss) outside the GA loop. It runs controlled training jobs on ViT models using the fitness-style configurations and records validation accuracy, enabling a clean comparison independent of the evolution process.

run_vit_long_ce_vs_best.py
Runs long (e.g. 100-epoch) training on CIFAR-10 with clean labels for two configurations: a smaller ViT (without RandAugment) and a RandAugmented ViT-Tiny. For each configuration it trains with standard cross-entropy and with the best evolved loss, logs accuracy, and saves model checkpoints and validation-accuracy plots.

run_vit_long_noisy_ce_vs_best.py
Same structure as run_vit_long_ce_vs_best.py, but uses CIFAR-10 with 30% randomly corrupted labels in the training set. This script is used to study how well the evolved loss transfers from the clean-label regime to noisy labels, and to compare the accuracy gap between cross-entropy and the evolved loss under noise.

inspect_vit_population.py
Utility for loading saved evolution checkpoints, inspecting the current population of loss functions, and printing their fitness values and symbolic expressions. This is helpful for selecting which candidate loss to evaluate in final_loss_testing.py or the long-run ViT scripts.

loss_projection.py
Experimental script for testing how evolved loss functions behave under alternative evaluation setups (for example, different ViT sizes or training schedules) without re-running the entire evolutionary search. Intended for transfer and robustness analysis.

How to reproduce the experiments (high level)
Use run_evolution_with_tensorboard.py to run the loss-function evolution on CIFAR-10 with ViT models until a best loss function has been identified and saved. Then use run_vit_long_ce_vs_best.py to compare this best evolved loss to cross-entropy on clean labels, and run_vit_long_noisy_ce_vs_best.py to repeat the comparison with 30% noisy labels. The scripts will reuse the same ViT architectures and data loaders defined in vit_model.py and data_augmentation.py, and will save training logs and plots needed to reproduce the reported accuracy curves.
