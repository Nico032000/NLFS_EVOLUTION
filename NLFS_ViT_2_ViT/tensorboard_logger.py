from torch.utils.tensorboard import SummaryWriter
import numpy as np
from typing import List, Dict, Optional
import matplotlib.pyplot as plt
import io
from PIL import Image


class EvolutionLogger:
    """
    TensorBoard logger for loss function evolution.

    Args:
        log_dir: Directory to save TensorBoard logs
        experiment_name: Name of the experiment
    """

    def __init__(self, log_dir: str = './runs', experiment_name: str = 'evolution'):
        self.writer = SummaryWriter(log_dir=f"{log_dir}/{experiment_name}")
        self.log_dir = log_dir
        self.experiment_name = experiment_name

    def log_initialization(self, init_fitness: np.ndarray, init_size: int, gen_size: int):
        """
        Log initialization statistics.

        Args:
            init_fitness: Initial fitness values
            init_size: Initial population size
            gen_size: Final generation size
        """
        # Filter out failures
        valid_fitness = init_fitness[init_fitness > 0]

        self.writer.add_scalar('Init/Best_Fitness', np.max(valid_fitness), 0)
        self.writer.add_scalar('Init/Mean_Fitness', np.mean(valid_fitness), 0)
        self.writer.add_scalar('Init/Worst_Fitness', np.min(valid_fitness), 0)
        self.writer.add_scalar('Init/Success_Rate', len(valid_fitness) / init_size, 0)

        # Log fitness distribution
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.hist(valid_fitness, bins=50, edgecolor='black', alpha=0.7)
        ax.set_xlabel('Fitness (Validation Accuracy)')
        ax.set_ylabel('Count')
        ax.set_title(f'Initial Population Fitness Distribution (n={len(valid_fitness)})')
        ax.grid(True, alpha=0.3)
        self.writer.add_figure('Init/Fitness_Distribution', fig, 0)
        plt.close(fig)

    def log_iteration(
        self,
        iteration: int,
        fitness: np.ndarray,
        child_fitness: float,
        mutation_success: bool,
        best_loss_msg: str,
        generation_ages: Optional[np.ndarray] = None
    ):
        """
        Log a single evolution iteration.

        Args:
            iteration: Current iteration number
            fitness: Current population fitness values
            child_fitness: Fitness of the child
            mutation_success: Whether mutation was successful
            best_loss_msg: Description of best loss function
            generation_ages: Ages of individuals in population
        """
        # Filter out failures
        valid_fitness = fitness[fitness > 0] if isinstance(fitness, np.ndarray) else fitness

        # Population statistics
        self.writer.add_scalar('Evolution/Best_Fitness', np.max(valid_fitness), iteration)
        self.writer.add_scalar('Evolution/Mean_Fitness', np.mean(valid_fitness), iteration)
        self.writer.add_scalar('Evolution/Median_Fitness', np.median(valid_fitness), iteration)
        self.writer.add_scalar('Evolution/Worst_Fitness', np.min(valid_fitness), iteration)
        self.writer.add_scalar('Evolution/Std_Fitness', np.std(valid_fitness), iteration)

        # Diversity metrics
        fitness_range = np.max(valid_fitness) - np.min(valid_fitness)
        self.writer.add_scalar('Diversity/Fitness_Range', fitness_range, iteration)
        self.writer.add_scalar('Diversity/Fitness_Std', np.std(valid_fitness), iteration)

        # Child statistics
        if child_fitness > 0:
            self.writer.add_scalar('Child/Fitness', child_fitness, iteration)
            self.writer.add_scalar('Child/Better_Than_Mean',
                                 int(child_fitness > np.mean(valid_fitness)), iteration)
            self.writer.add_scalar('Child/Better_Than_Best',
                                 int(child_fitness > np.max(valid_fitness)), iteration)

        # Mutation statistics
        self.writer.add_scalar('Mutation/Success_Rate', int(mutation_success), iteration)

        # Age statistics
        if generation_ages is not None:
            self.writer.add_scalar('Population/Mean_Age', np.mean(generation_ages), iteration)
            self.writer.add_scalar('Population/Max_Age', np.max(generation_ages), iteration)

        # Log best loss function structure (periodically)
        if iteration % 100 == 0:
            self.writer.add_text('Best_Loss_Function', best_loss_msg, iteration)

    def log_perplexity(
        self,
        iteration: int,
        perplexity: np.ndarray,
        child_perplexity: float
    ):
        """
        Log perplexity metrics (for text transformers).

        Args:
            iteration: Current iteration number
            perplexity: Current population perplexity values
            child_perplexity: Perplexity of the child
        """
        valid_ppl = perplexity[perplexity < float('inf')]

        self.writer.add_scalar('Perplexity/Best', np.min(valid_ppl), iteration)
        self.writer.add_scalar('Perplexity/Mean', np.mean(valid_ppl), iteration)
        self.writer.add_scalar('Perplexity/Median', np.median(valid_ppl), iteration)
        self.writer.add_scalar('Perplexity/Worst', np.max(valid_ppl), iteration)

        if child_perplexity < float('inf'):
            self.writer.add_scalar('Child/Perplexity', child_perplexity, iteration)

    def log_stage_completion(
        self,
        stage: int,
        total_stages: int,
        time_elapsed: float,
        best_fitness: float,
        best_loss_msg: str
    ):
        """
        Log completion of an evolution stage.

        Args:
            stage: Stage number
            total_stages: Total number of stages
            time_elapsed: Time elapsed in minutes
            best_fitness: Best fitness achieved
            best_loss_msg: Best loss function description
        """
        self.writer.add_scalar('Stage/Time_Elapsed_Min', time_elapsed, stage)
        self.writer.add_scalar('Stage/Best_Fitness', best_fitness, stage)
        self.writer.add_text(f'Stage_{stage}/Best_Loss', best_loss_msg, stage)

    def log_fitness_history(self, history: Dict[str, List[float]], step: int):
        """
        Log training history from fitness evaluation.

        Args:
            history: Dictionary with training history
            step: Current step/iteration
        """
        if 'train_acc' in history:
            self.writer.add_scalar('Training/Train_Accuracy',
                                 history['train_acc'][-1], step)
        if 'val_acc' in history:
            self.writer.add_scalar('Training/Val_Accuracy',
                                 history['val_acc'][-1], step)
        if 'train_loss' in history:
            self.writer.add_scalar('Training/Train_Loss',
                                 history['train_loss'][-1], step)
        if 'val_loss' in history:
            self.writer.add_scalar('Training/Val_Loss',
                                 history['val_loss'][-1], step)
        if 'train_perplexity' in history:
            self.writer.add_scalar('Training/Train_Perplexity',
                                 history['train_perplexity'][-1], step)
        if 'val_perplexity' in history:
            self.writer.add_scalar('Training/Val_Perplexity',
                                 history['val_perplexity'][-1], step)

    def log_population_distribution(self, iteration: int, fitness: np.ndarray):
        """
        Log population fitness distribution.

        Args:
            iteration: Current iteration
            fitness: Population fitness values
        """
        if iteration % 500 == 0:  # Log every 500 iterations
            valid_fitness = fitness[fitness > 0]

            fig, ax = plt.subplots(figsize=(10, 6))
            ax.hist(valid_fitness, bins=30, edgecolor='black', alpha=0.7)
            ax.axvline(np.mean(valid_fitness), color='r', linestyle='--',
                      label=f'Mean: {np.mean(valid_fitness):.4f}')
            ax.axvline(np.median(valid_fitness), color='g', linestyle='--',
                      label=f'Median: {np.median(valid_fitness):.4f}')
            ax.set_xlabel('Fitness')
            ax.set_ylabel('Count')
            ax.set_title(f'Population Fitness Distribution (Iteration {iteration})')
            ax.legend()
            ax.grid(True, alpha=0.3)

            self.writer.add_figure('Population/Distribution', fig, iteration)
            plt.close(fig)

    def log_evolution_progress(
        self,
        iterations: List[int],
        best_fitness: List[float],
        mean_fitness: List[float],
        worst_fitness: List[float]
    ):
        """
        Log overall evolution progress.

        Args:
            iterations: List of iteration numbers
            best_fitness: List of best fitness values
            mean_fitness: List of mean fitness values
            worst_fitness: List of worst fitness values
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        ax.plot(iterations, best_fitness, label='Best', linewidth=2)
        ax.plot(iterations, mean_fitness, label='Mean', linewidth=2)
        ax.plot(iterations, worst_fitness, label='Worst', linewidth=2)

        ax.set_xlabel('Iteration')
        ax.set_ylabel('Fitness')
        ax.set_title('Evolution Progress')
        ax.legend()
        ax.grid(True, alpha=0.3)

        self.writer.add_figure('Evolution/Progress', fig, len(iterations))
        plt.close(fig)

    def log_hyperparameters(self, hparams: Dict, metrics: Dict):
        """
        Log hyperparameters and final metrics.

        Args:
            hparams: Hyperparameter dictionary
            metrics: Final metrics dictionary
        """
        self.writer.add_hparams(hparams, metrics)

    def close(self):
        """Close the TensorBoard writer."""
        self.writer.close()

    def __enter__(self):
        """Context manager entry."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
