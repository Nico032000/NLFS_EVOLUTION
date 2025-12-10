import copy
import torch
import numpy as np
import time
import logging
import pickle
import argparse
import os
from datetime import datetime
from loss_function_evolution import Loss, GeneticAlgorithmRegularized
from fitness_functions import fitness_function_vit_standard, fitness_function_vit_rand_aug
from fitness_functions import fitness_function_vit_nano_ultrafast
from tensorboard_logger import EvolutionLogger
from typing import Optional

class EnhancedGeneticAlgorithm(GeneticAlgorithmRegularized):
    """
    Genetic Algorithm with TensorBoard logging.

    Extends the base GeneticAlgorithmRegularized with comprehensive logging.
    """

    def __init__(self, gen_size: int, log_dir: str = './runs', experiment_name: str = 'vit_evolution'):
        super().__init__(gen_size)
        self.logger = EvolutionLogger(log_dir, experiment_name)
        print(f"TensorBoard logging enabled: {log_dir}/{experiment_name}")
        print(f"   Start TensorBoard with: tensorboard --logdir {log_dir}")

    def initialize(self, fitness_function_1, fitness_function_2, init_size: int,
                   device: Optional[torch.device] = None):
        """Initialize with TensorBoard logging."""
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        msg = "TRAINING INITIAL POPULATION\nUsing Fitness Function 1"
        print(msg)
        logging.info(msg)
        start = time.time()

        self.init_gen = []
        self.init_fitness = []

        for i in range(0, init_size):
            self.init_gen.append(Loss())
            result = fitness_function_1(self.init_gen[i].call, device)

            if result is None:
                msg = " INIT MODEL ARCHITECTURE FAILED..."
                self.init_fitness.append(0)
            else:
                f, v, t, hist = result
                self.init_gen[i].hist = hist
                msg = f" MODEL {i} -> Val Acc: {f:.4f}, Val Loss: {v:.4f}, Time: {t:.1f}s"
                self.init_fitness.append(f)

                # Log individual fitness evaluation
                if i % 50 == 0:
                    self.logger.writer.add_scalar('Init/Current_Best',
                                                 np.max([x for x in self.init_fitness if x > 0]), i)

            print(msg)
            logging.info(msg)

        self.init_fitness = np.asarray(self.init_fitness)
        self.init_gen = np.asarray(self.init_gen)

        # Log initialization statistics
        self.logger.log_initialization(self.init_fitness, init_size, self.gen_size)

        bst = np.argsort(-self.init_fitness)[0:self.gen_size]
        self.fitness = self.init_fitness[bst]
        self.gen = self.init_gen[bst]

        msg = f"TAKING BEST {self.gen_size}\nUSING FITNESS FUNCTION 2"
        print(msg)
        logging.info(msg)

        for i in range(0, self.gen_size):
            result = fitness_function_2(self.gen[i].call, device)
            if result is None:
                msg = " MODEL ARCHITECTURE FAILED..."
                self.fitness[i] = 0
            else:
                f, v, t, hist = result
                self.gen[i].hist = hist
                msg = f" MODEL {i} -> Val Acc: {f:.4f}, Val Loss: {v:.4f}, Time: {t:.1f}s"
                self.fitness[i] = f

                # Log fitness history
                self.logger.log_fitness_history(hist, i)

            print(msg)
            logging.info(msg)

        finish = time.time()
        msg = f" Time Elapsed: {(finish - start) / 60.0:.1f} min"
        print(msg)
        logging.info(msg)

        # Log final initialization summary
        self.logger.writer.add_scalar('Init/Final_Best', np.max(self.fitness), 0)
        self.logger.writer.add_scalar('Init/Final_Mean', np.mean(self.fitness), 0)

    def evolve(self, max_iter: int, fitness_function,
               device: Optional[torch.device] = None):
        """Evolve with comprehensive TensorBoard logging."""
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        start = time.time()

        # Log hyperparameters
        if self.index == 0:
            hparams = {
                'gen_size': self.gen_size,
                'max_iterations': max_iter,
                'device': str(device)
            }
            self.logger.writer.add_hparams(hparams, {'placeholder': 0})

        for k in range(self.index, self.index + max_iter):
            # Tournament selection
            inds = np.random.choice(range(0, self.gen_size), 20)
            fits = self.fitness[inds]
            bst = np.argmax(fits)
            chosen = self.gen[inds[bst]]

            max_redo = 7
            f = 0

            while max_redo > 0:
                # Attempt mutation
                done_mutating = 2500
                while done_mutating > 0:
                    child = copy.deepcopy(chosen)
                    child.age = 0
                    if child.mutate([ind.msg for ind in self.gen],
                                   [ind.phenotype for ind in self.gen]):
                        break
                    done_mutating -= 1

                # Evaluate child
                result = fitness_function(child.call, device)
                if result is None:
                    max_redo -= 1
                    if max_redo == 0:
                        msg = f"CHILD ARCHITECTURE FAILED... {child.msg}"
                        f = 0
                        child.hist = None
                else:
                    f, v, t, hist = result
                    child.hist = hist
                    msg = f"CHILD {k}-> Val Acc: {f:.4f}, Val Loss: {v:.4f}, Time: {t:.1f}s"

                    # Log child training history
                    self.logger.log_fitness_history(hist, k)
                    break

            msg = f" -> Mutation From: {chosen.msg[:50]}... <-> " + msg
            print(msg)
            logging.info(msg)

            # Age all individuals
            for i in range(0, self.gen_size):
                self.gen[i].age += 1

            # If child failed, just record stats
            if f == 0:
                fit_mean = np.mean(self.fitness)
                fit_median = np.median(self.fitness)
                fit_min = np.min(self.fitness)
                fit_best = np.max(self.fitness)
                self.best_fit.append(fit_best)
                self.mean_fit.append(fit_mean)
                self.median_fit.append(fit_median)
                self.min_fit.append(fit_min)
                self.prev_individuals.append(child)

                # Log iteration with failed child
                ages = np.asarray([ind.age for ind in self.gen])
                best_idx = np.argmax(self.fitness)
                self.logger.log_iteration(
                    iteration=k,
                    fitness=self.fitness,
                    child_fitness=0,
                    mutation_success=False,
                    best_loss_msg=self.gen[best_idx].msg,
                    generation_ages=ages
                )
                continue

            # Replace oldest worst individual
            ages = np.asarray([ind.age for ind in self.gen])
            oldest = np.max(ages)
            oldest = np.where(ages == oldest)[0]
            worst = np.argmin(self.fitness[oldest])
            self.prev_individuals.append(self.gen[oldest[worst]])
            self.fitness[oldest[worst]] = f
            self.gen[oldest[worst]] = child

            # Record statistics
            fit_mean = np.mean(self.fitness)
            fit_median = np.median(self.fitness)
            fit_min = np.min(self.fitness)
            fit_best = np.max(self.fitness)
            self.best_fit.append(fit_best)
            self.mean_fit.append(fit_mean)
            self.median_fit.append(fit_median)
            self.min_fit.append(fit_min)

            # Log iteration statistics
            ages = np.asarray([ind.age for ind in self.gen])
            best_idx = np.argmax(self.fitness)
            self.logger.log_iteration(
                iteration=k,
                fitness=self.fitness,
                child_fitness=f,
                mutation_success=True,
                best_loss_msg=self.gen[best_idx].msg,
                generation_ages=ages
            )

            # Log population distribution periodically
            self.logger.log_population_distribution(k, self.fitness)

            msg = f"  Best Fit: {fit_best:.4f}, Mean: {fit_mean:.4f}, Median: {fit_median:.4f}, Min: {fit_min:.4f}"
            print(msg)
            logging.info(msg)

        finish = time.time()
        time_elapsed = (finish - start) / 60.0
        msg = f" Time Elapsed: {time_elapsed:.1f} min"
        print(msg)
        logging.info(msg)

        # Log stage completion
        stage = self.index // max_iter
        best_idx = np.argmax(self.fitness)
        self.logger.log_stage_completion(
            stage=stage,
            total_stages=8,
            time_elapsed=time_elapsed,
            best_fitness=np.max(self.fitness),
            best_loss_msg=self.gen[best_idx].msg
        )

        # Log overall progress
        if len(self.best_fit) > 0:
            iterations = list(range(len(self.best_fit)))
            self.logger.log_evolution_progress(
                iterations=iterations,
                best_fitness=self.best_fit,
                mean_fitness=self.mean_fit,
                worst_fitness=self.min_fit
            )

        self.index += max_iter

    def close_logger(self):
        """Close the TensorBoard logger."""
        if self.logger is not None:
            self.logger.close()


def create_parser():
    """Create command line parser for the evolution experiment."""
    parser = argparse.ArgumentParser(description='Neural Loss Evolution with TensorBoard for ViT')
    parser.add_argument('--logs_file', type=str, default='nas_loss_vit_pytorch_tb.log',
                       help='Output File For Logging')
    parser.add_argument('--save_dir', type=str, default='nas_loss_vit_pytorch_tb',
                       help='Save Directory for saving Logs/Checkpoints')
    parser.add_argument('--save_file', type=str, default='nas_loss_vit_pytorch_tb',
                       help='Save File for Algorithm')
    parser.add_argument('--tensorboard_dir', type=str, default='./runs',
                       help='TensorBoard log directory')
    parser.add_argument('--experiment_name', type=str, default=None,
                       help='Experiment name (defaults to timestamp)')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda or cpu)')
    parser.add_argument(
        "--noise_rate",
        type=float,
        default=0.0,
        help="Fraction of training labels to corrupt with symmetric noise",
    )

    return parser

def save_ga(algo, path: str):
    """
    Save a copy of the GA without the logger (SummaryWriter has thread locks
    that cannot be pickled).
    """
    tmp = copy.copy(algo)
    tmp.logger = None
    with open(path, "wb") as f:
        pickle.dump(tmp, f)



if __name__ == "__main__":
    parser = create_parser()
    args = parser.parse_args()
    gen_size = 16  #debug 8 instead of 100

    num_stages = 4
    iterations_per_stage = 25 #250

    logging.basicConfig(filename=args.logs_file, level=logging.DEBUG)

    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Create experiment name with timestamp
    if args.experiment_name is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        experiment_name = f'vit_evolution_{timestamp}'
    else:
        experiment_name = args.experiment_name

    print(f"\n{'='*70}")
    print(f"Starting Loss Function Evolution with TensorBoard Logging")
    print(f"{'='*70}")
    print(f"TensorBoard: tensorboard --logdir {args.tensorboard_dir}")
    print(f"Experiment: {experiment_name}")
    print(f"Save directory: {args.save_dir}")
    print(f"{'='*70}\n")

    # Create algorithm with TensorBoard logging
    algo = EnhancedGeneticAlgorithm(
        gen_size=gen_size,
        log_dir=args.tensorboard_dir,
        experiment_name=experiment_name
    )

    # Initialize
    algo.initialize(
        fitness_function_1=fitness_function_vit_standard,
        fitness_function_2=fitness_function_vit_rand_aug,
        init_size=150,#500,#1000
        device=device
    )
   #pickle.dump(algo, open(args.save_dir + "/" + args.save_file + "_init", "wb"))
    save_ga(algo, args.save_dir + "/" + args.save_file + "_init")

    start = time.time()
    msg = "--- Starting Evolution ---"
    logging.info(msg)
    print(msg)

    msg = "--- Vision Transformer ----"
    print(msg)

    # Evolve for 8 stages
    for i in range(0, 6):
        print(f"\n{'='*70}")
        print(f"Evolution Stage {i+1}/{num_stages}")
        print(f"{'='*70}\n")

        algo.evolve(max_iter=iterations_per_stage, fitness_function=fitness_function_vit_rand_aug, device=device)
        #pickle.dump(algo, open(args.save_dir + "/" + args.save_file + f"_vit_{i}", "wb"))
        save_ga(algo, args.save_dir + "/" + args.save_file + f"_vit_{i}")

    finish = time.time()
    msg = "--- ENDING Evolution ---"
    print(msg)
    logging.info(msg)
    msg = f"--- Total Time Taken: {(finish - start) / 60.0:.1f} min ---"
    logging.info(msg)
    print(msg)

    # Log final metrics
    final_metrics = {
        'final_best_fitness': float(np.max(algo.fitness)),
        'final_mean_fitness': float(np.mean(algo.fitness)),
        'total_time_minutes': (finish - start) / 60.0
    }
    algo.logger.log_hyperparameters(
        {
            'gen_size': gen_size,
            'total_iterations': iterations_per_stage * num_stages,
            'device': str(device)
        },
        final_metrics
    )

    # Close logger
    algo.close_logger()

    print(f"\n{'='*70}")
    print(f"Evolution Complete!")
    print(f"View results: tensorboard --logdir {args.tensorboard_dir}")
    print(f"Checkpoints saved to: {args.save_dir}")
    print(f"{'='*70}\n")
