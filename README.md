Neural Loss Function Evolution (PyTorch)

Acknowledgments
This is a PyTorch port of the original TensorFlow implementation by Brandon Morgan and Dean Hougen. The core evolutionary algorithm and loss function representation remain unchanged, with adaptations for:

PyTorch framework
Multiple neural network architectures
Real time TensorBoard monitoring
Automatic checkpoint resume


This project implements a genetic search over symbolic loss functions for different neural network architectures and tasks. The framework uses evolutionary algorithms to discover optimal loss functions by representing them as directed acyclic graphs (DAGs) and evolving them through mutation and selection operators.

Project structure

NLFS_CNN_2_ViT
Image classification with CNNs and Vision Transformers on CIFAR-10. Evolves loss functions using a two stage fitness scheme with smaller models for screening and larger models with RandAugment for evaluation. See NLFS_CNN_2_ViT/README.md for details.

NLFS_ViT_2_ViT
Image classification with Vision Transformers on CIFAR-10, including long run experiments comparing evolved losses to cross entropy on both clean and noisy labels. See NLFS_ViT_2_ViT/Readme.md for details.

NLFS_GNN
Graph classification with Graph Isomorphism Networks (GIN) on TU datasets (MUTAG, PROTEINS, PTC_MR, NCI1). Uses a robust fitness function that penalizes overfitting to encourage better generalization. See NLFS_GNN/README.md for details.

Requirements
Python 3.12+ with PyTorch, torchvision, numpy, TensorBoard and other dependencies as specified in pyproject.toml. CUDA capable GPUs are recommended for running the full evolution experiments. Datasets are downloaded automatically by the respective data loaders.

How to get started
Each subdirectory contains its own implementation with specific instructions. Navigate to the subdirectory of interest and follow the README for that implementation. All implementations share the same core evolutionary algorithm but differ in model architectures, datasets, and fitness evaluation strategies.

