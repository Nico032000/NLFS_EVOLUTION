import torch
import numpy as np
import time
import logging
import pickle
import argparse
import os
import glob
import copy
from typing import Optional
from datetime import datetime
from loss_function_evolution import Loss, GeneticAlgorithmRegularized
from fitness_functions import fitness_function_vit_standard, fitness_function_vit_rand_aug
from tensorboard_logger import EvolutionLogger


class EnhancedGeneticAlgorithm(GeneticAlgorithmRegularized):
    """
    Genetic Algorithm with TensorBoard logging.
    Includes pickle-safe methods to handle file writers.
    """

    def __init__(self, gen_size: int, log_dir: str = './runs', experiment_name: str = 'vit_evolution'):
        super().__init__(gen_size)
        self.log_dir = log_dir
        self.experiment_name = experiment_name
        self.logger = EvolutionLogger(log_dir, experiment_name)
        print(f"TensorBoard logging enabled: {log_dir}/{experiment_name}")

    def __getstate__(self):
        """Called when pickling: remove the logger (file handle)."""
        state = self.__dict__.copy()
        if 'logger' in state:
            del state['logger']
        return state

    def __setstate__(self, state):
        """Called when unpickling: restore state and mark logger as None."""
        self.__dict__.update(state)
        self.logger = None  

    def ensure_logger(self):
        """Re-create the logger if it doesn't exist (e.g. after loading)."""
        if not hasattr(self, 'logger') or self.logger is None:
            print("Re-initializing TensorBoard logger...")
            self.logger = EvolutionLogger(self.log_dir, self.experiment_name)

    def initialize(self, fitness_function_1, fitness_function_2, init_size: int,
                   device: Optional[torch.device] = None):
        """Initialize with TensorBoard logging."""
        self.ensure_logger()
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

                if i % 50 == 0:
                    self.logger.writer.add_scalar('Init/Current_Best',
                                                 np.max([x for x in self.init_fitness if x > 0]), i)

            print(msg)
            logging.info(msg)

        self.init_fitness = np.asarray(self.init_fitness)
        self.init_gen = np.asarray(self.init_gen)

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
                self.logger.log_fitness_history(hist, i)

            print(msg)
            logging.info(msg)

        finish = time.time()
        msg = f" Time Elapsed: {(finish - start) / 60.0:.1f} min"
        print(msg)
        logging.info(msg)

        self.logger.writer.add_scalar('Init/Final_Best', np.max(self.fitness), 0)
        self.logger.writer.add_scalar('Init/Final_Mean', np.mean(self.fitness), 0)

    def evolve(self, max_iter: int, fitness_function,
               device: Optional[torch.device] = None):
        """Evolve with comprehensive TensorBoard logging."""
        self.ensure_logger()
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        start = time.time()

        if self.index == 0:
            hparams = {
                'gen_size': self.gen_size,
                'max_iterations': max_iter,
                'device': str(device)
            }
            self.logger.writer.add_hparams(hparams, {'placeholder': 0})

        for k in range(self.index, self.index + max_iter):
            inds = np.random.choice(range(0, self.gen_size), 20)
            fits = self.fitness[inds]
            bst = np.argmax(fits)
            chosen = self.gen[inds[bst]]

            max_redo = 7
            f = 0
            msg = "" 

            while max_redo > 0:
                done_mutating = 2500
                while done_mutating > 0:
                    child = copy.deepcopy(chosen)
                    child.age = 0
                    if child.mutate([ind.msg for ind in self.gen],
                                   [ind.phenotype for ind in self.gen]):
                        break
                    done_mutating -= 1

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
                    self.logger.log_fitness_history(hist, k)
                    break

            msg = f" -> Mutation From: {chosen.msg[:50]}... <-> " + msg
            print(msg)
            logging.info(msg)

            for i in range(0, self.gen_size):
                self.gen[i].age += 1

            ages = np.asarray([ind.age for ind in self.gen])
            best_idx = np.argmax(self.fitness)

            if f == 0:
                self.logger.log_iteration(
                    iteration=k,
                    fitness=self.fitness,
                    child_fitness=0,
                    mutation_success=False,
                    best_loss_msg=self.gen[best_idx].msg,
                    generation_ages=ages
                )
                continue

            oldest = np.max(ages)
            oldest = np.where(ages == oldest)[0]
            worst = np.argmin(self.fitness[oldest])
            self.prev_individuals.append(self.gen[oldest[worst]])
            self.fitness[oldest[worst]] = f
            self.gen[oldest[worst]] = child

            self.logger.log_iteration(
                iteration=k,
                fitness=self.fitness,
                child_fitness=f,
                mutation_success=True,
                best_loss_msg=self.gen[best_idx].msg,
                generation_ages=ages
            )
            self.logger.log_population_distribution(k, self.fitness)

            fit_mean = np.mean(self.fitness)
            msg = f"  Best Fit: {np.max(self.fitness):.4f}, Mean: {fit_mean:.4f}"
            print(msg)
            logging.info(msg)

        finish = time.time()
        time_elapsed = (finish - start) / 60.0
        msg = f" Time Elapsed: {time_elapsed:.1f} min"
        print(msg)
        logging.info(msg)

        stage = self.index // max_iter
        best_idx = np.argmax(self.fitness)
        self.logger.log_stage_completion(
            stage=stage,
            total_stages=8,
            time_elapsed=time_elapsed,
            best_fitness=np.max(self.fitness),
            best_loss_msg=self.gen[best_idx].msg
        )

        self.index += max_iter

    def close_logger(self):
        if self.logger is not None:
            self.logger.close()


def create_parser():
    parser = argparse.ArgumentParser(description='Neural Loss Evolution with TensorBoard for ViT')
    parser.add_argument('--logs_file', type=str, default='nas_loss_vit_pytorch_tb.log')
    parser.add_argument('--save_dir', type=str, default='nas_loss_vit_pytorch_tb')
    parser.add_argument('--save_file', type=str, default='nas_loss_vit_pytorch_tb')
    parser.add_argument('--tensorboard_dir', type=str, default='./runs')
    parser.add_argument('--experiment_name', type=str, default=None)
    parser.add_argument('--device', type=str, default='cuda')
    return parser


if __name__ == "__main__":
    parser = create_parser()
    args = parser.parse_args()
    gen_size = 50

    logging.basicConfig(filename=args.logs_file, level=logging.DEBUG)
    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    if args.experiment_name is None:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        experiment_name = f'vit_evolution_{timestamp}'
    else:
        experiment_name = args.experiment_name

    print(f"\n{'='*70}\nStarting Evolution with TensorBoard\n{'='*70}")

    algo = EnhancedGeneticAlgorithm(
        gen_size=gen_size,
        log_dir=args.tensorboard_dir,
        experiment_name=experiment_name
    )

    algo.initialize(
        fitness_function_1=fitness_function_vit_standard,
        fitness_function_2=fitness_function_vit_rand_aug,
        init_size=1000,
        device=device
    )
    pickle.dump(algo, open(args.save_dir + "/" + args.save_file + "_init", "wb"))

    start = time.time()
    for i in range(0, 8):
        print(f"\nEvolution Stage {i+1}/8")
        algo.evolve(max_iter=100, fitness_function=fitness_function_vit_rand_aug, device=device)
        pickle.dump(algo, open(args.save_dir + "/" + args.save_file + f"_vit_{i}", "wb"))

    finish = time.time()
    algo.close_logger()
    print(f"Evolution Complete. Time: {(finish - start) / 60.0:.1f} min")