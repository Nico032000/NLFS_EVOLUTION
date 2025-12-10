import torch
import numpy as np
import networkx as nx
import copy
import time
import logging
import pickle
import argparse
import os
import glob
from typing import Tuple, Optional, Callable, List
from scipy.spatial import cKDTree
from fitness_functions import fitness_function_vit_standard, fitness_function_vit_rand_aug
from tensorboard_logger import EvolutionLogger


class Node:
    """
    Represents a computational node in the loss function graph.

    Each node can perform either a unary or binary operation on its inputs.

    Args:
        un_bin_perc: Probability distribution [unary_prob, binary_prob]
        ID: Node identifier
    """

    def __init__(self, un_bin_perc: List[float], ID: int):
        self.un_bin_perc = un_bin_perc
        self.op_un_bin = np.random.choice(range(0, 2), p=un_bin_perc)
        self.un = np.random.choice(range(0, 27))
        self.bin = np.random.choice(range(0, 7))
        self.id = ID

    def call(self, in1: torch.Tensor, in2: Optional[torch.Tensor],
             name1: str, name2: Optional[str]) -> Tuple[torch.Tensor, str]:
        """
        Execute the node's operation.

        Args:
            in1: First input tensor
            in2: Second input tensor (None for unary operations)
            name1: Name of first input (for display)
            name2: Name of second input (for display)

        Returns:
            Tuple of (result_tensor, operation_description)
        """
        eps = 1e-7

        if self.op_un_bin == 0:  # unary operations
            if self.un == 0:
                total = -in1
                msg = "-({})".format(name1)
            elif self.un == 1:
                total = torch.log(torch.abs(in1) + eps)
                msg = "ln(|{}|)".format(name1)
            elif self.un == 2:
                total = torch.log10(torch.abs(in1) + eps)
                msg = "log(|{}|)".format(name1)
            elif self.un == 3:
                total = torch.exp(in1)
                msg = "exp({})".format(name1)
            elif self.un == 4:
                total = torch.abs(in1)
                msg = "|{}|".format(name1)
            elif self.un == 5:
                total = 1.0 / (1.0 + torch.exp(-in1))
                msg = "1/(1+exp(-{})".format(name1)
            elif self.un == 6:
                total = 1.0 / (1.0 + torch.abs(in1))
                msg = "deriv_soft({})".format(name1)
            elif self.un == 7:
                total = torch.log(torch.abs(1.0 + torch.exp(in1)) + eps)
                msg = "ln(|1+exp({})|)".format(name1)
            elif self.un == 8:
                total = torch.erf(in1)
                msg = "erf({})".format(name1)
            elif self.un == 9:
                total = torch.erfc(in1)
                msg = "erfc({})".format(name1)
            elif self.un == 10:
                total = torch.sin(in1)
                msg = "sin({})".format(name1)
            elif self.un == 11:
                total = torch.sinh(in1)
                msg = "sinh({})".format(name1)
            elif self.un == 12:
                total = torch.asinh(in1)
                msg = "arcsinh({})".format(name1)
            elif self.un == 13:
                total = torch.tanh(in1)
                msg = "tanh({})".format(name1)
            elif self.un == 14:
                total = torch.atan(in1)
                msg = "arctan({})".format(name1)
            elif self.un == 15:
                total = 1.0 / (in1 + eps)
                msg = "1/({})".format(name1)
            elif self.un == 16:
                total = torch.i0(in1)
                msg = "bessel_i0({})".format(name1)
            elif self.un == 17:
                # i0e = i0(x) * exp(-|x|)
                total = torch.i0(in1) * torch.exp(-torch.abs(in1))
                msg = "bessel_i0e({})".format(name1)
            elif self.un == 18:
                # PyTorch doesn't have i1, approximate with i0 derivative
                total = torch.i0(in1) * torch.sign(in1)
                msg = "bessel_i1({})".format(name1)
            elif self.un == 19:
                # i1e approximation
                total = torch.i0(in1) * torch.sign(in1) * torch.exp(-torch.abs(in1))
                msg = "bessel_i1e({})".format(name1)
            elif self.un == 20:
                total = torch.maximum(in1, torch.tensor(0.0, device=in1.device))
                msg = "max({}, 0)".format(name1)
            elif self.un == 21:
                total = torch.minimum(in1, torch.tensor(0.0, device=in1.device))
                msg = "min({}, 0)".format(name1)
            elif self.un == 22:
                total = torch.pow(in1, 2)
                msg = "({})^2".format(name1)
            elif self.un == 23:
                total = torch.sqrt(torch.abs(in1))
                msg = "sqrt({})".format(name1)
            elif self.un == 24:
                total = in1 / (1.0 + torch.abs(in1))
                msg = "{}/(1+|{}|)".format(name1, name1)
            elif self.un == 25:
                total = 1.0 - torch.tanh(in1) * torch.tanh(in1)
                msg = "deriv_tanh({})".format(name1)
            elif self.un == 26:
                sig = torch.sigmoid(in1)
                total = sig * (1.0 - sig)
                msg = "deriv_sig({})".format(name1)
            else:
                total = in1
                msg = "un_error"
                print("UNARY: ERROR")

        else:  # binary operations
            if self.bin == 0:
                total = in1 + in2
                msg = "({})+({})".format(name1, name2)
            elif self.bin == 1:
                total = in1 - in2
                msg = "({})-({})".format(name1, name2)
            elif self.bin == 2:
                total = in1 * in2
                msg = "({})*({})".format(name1, name2)
            elif self.bin == 3:
                total = torch.maximum(in1, in2)
                msg = "max({}, {})".format(name1, name2)
            elif self.bin == 4:
                total = torch.minimum(in1, in2)
                msg = "min({}, {})".format(name1, name2)
            elif self.bin == 5:
                total = in1 / (in2 + eps)
                msg = "({}) / ({})".format(name1, name2)
            elif self.bin == 6:
                total = in1 / torch.sqrt(1.0 + torch.pow(in2, 2))
                msg = "({}) / (sqrt(1+({})^2))".format(name1, name2)
            else:
                print("BINARY: ERROR")
                total = in1
                msg = "bin_err"

        return total, msg


class Loss:
    """
    Represents a loss function as a directed acyclic graph (DAG).

    The loss function consists of 4 internal nodes + 1 root node,
    with inputs y_true and y_pred.

    Args:
        label_smoothing: Label smoothing factor (0.0 = no smoothing)
    """

    def __init__(self, label_smoothing: float = 0.0):
        self.nodes = []
        self.root = None
        self.flip = False
        self.age = 0
        self.un_bin_percs = [
            [0.7, 0.3],
            [0.7, 0.3],
            [0.7, 0.3],
            [0.7, 0.3],
        ]
        self.root_un_bin_perc = [0.20, 0.80]
        self.msg = None
        self.adj = None
        self.active_nodes = None
        self.label_smoothing = label_smoothing
        self.phenotype = None
        self.threshold = 0.10
        self.hist = None
        self.setup()

    def setup(self):
        """Initialize a valid random loss function graph."""
        while True:
            self.nodes = []
            self.adj = np.zeros(shape=(9, 9))

            # Create 4 internal nodes
            for i in range(0, 4):
                self.nodes.append(Node(un_bin_perc=self.un_bin_percs[i], ID=i))
                if self.nodes[-1].op_un_bin == 0:  # unary
                    idx = np.random.choice(np.concatenate((
                        np.arange(0, i + 4),
                        np.arange(i + 4 + 1, 4 + 4)
                    )))
                    self.adj[i + 4, idx] = 1
                else:  # binary
                    idx = np.random.choice(np.concatenate((
                        np.arange(0, i + 4),
                        np.arange(i + 4 + 1, 4 + 4)
                    )))
                    self.adj[i + 4, idx] = 1
                    if idx < i + 4:
                        idx = np.random.choice(np.concatenate((
                            np.arange(0, idx),
                            np.arange(idx + 1, i + 4),
                            np.arange(i + 4 + 1, 4 + 4)
                        )))
                    else:
                        idx = np.random.choice(np.concatenate((
                            np.arange(0, i + 4),
                            np.arange(i + 4 + 1, idx),
                            np.arange(idx + 1, 4 + 4)
                        )))
                    self.adj[i + 4, idx] = 2

            # Create root node
            self.root = Node(un_bin_perc=self.root_un_bin_perc, ID=4)
            if self.root.op_un_bin == 0:  # unary
                idx = np.random.choice(np.arange(4, 4 + 4))
                self.adj[-1, idx] = 1
            else:  # binary
                idx = np.random.choice(np.arange(4, 4 + 4))
                self.adj[-1, idx] = 1
                idx = np.random.choice(np.concatenate((
                    np.arange(4, idx),
                    np.arange(idx + 1, 4 + 4)
                )))
                self.adj[-1, idx] = 2

            # Validate the graph
            msg = self.print_nodes()
            self.set_active()
            active_adj = self.adj[self.active_nodes >= 1][:, self.active_nodes >= 1]
            g = nx.from_numpy_array(active_adj, create_using=nx.DiGraph)

            # Check for cycles
            try:
                nx.find_cycle(g)
                continue
            except nx.NetworkXNoCycle:
                pass

            # Check that both y and yhat are used
            if self.active_nodes[0] == 0 or self.active_nodes[1] == 0:
                continue

            # Check integrity (monotonicity properties)
            if not self.check_integrity():
                continue

            return

    def mutate(self, msgs: List[str], phenotypes: List[np.ndarray]) -> bool:
        """
        Mutate the loss function.

        Args:
            msgs: List of existing loss function descriptions (to avoid duplicates)
            phenotypes: List of existing phenotypes (to avoid near-duplicates)

        Returns:
            True if mutation was successful and valid, False otherwise
        """
        r = np.random.uniform(0, 1)
        idx = np.random.choice(np.where(self.active_nodes[4:] >= 1)[0].tolist())

        if idx == 4:  # root
            node = self.root
        else:
            node = self.nodes[idx]

        if r >= 0.30:  # change operation
            if node.op_un_bin == 0:  # unary
                node.un = np.random.choice(np.concatenate((
                    np.arange(0, node.un),
                    np.arange(node.un + 1, 27)
                )))
            else:
                node.bin = np.random.choice(np.concatenate((
                    np.arange(0, node.bin),
                    np.arange(node.bin + 1, 7)
                )))

        elif r >= 0.15:  # change connection
            c = np.random.choice(np.where(self.adj[idx + 4] == 0)[0])
            if node.op_un_bin == 0:  # unary
                self.adj[idx + 4][self.adj[idx + 4] == 1] = 0
                self.adj[idx + 4][c] = 1
            else:
                if np.random.uniform(0, 1) <= 0.20:  # swap connections
                    idx1 = np.where(self.adj[idx + 4] == 1)[0][0]
                    idx2 = np.where(self.adj[idx + 4] == 2)[0][0]
                    self.adj[idx + 4][idx1] = 2
                    self.adj[idx + 4][idx2] = 1
                else:
                    if np.random.uniform(0, 1) < 0.5:  # change 1st conn
                        self.adj[idx + 4][self.adj[idx + 4] == 1] = 0
                        self.adj[idx + 4][c] = 1
                    else:  # change 2nd conn
                        self.adj[idx + 4][self.adj[idx + 4] == 2] = 0
                        self.adj[idx + 4][c] = 2

        else:  # change unary <-> binary
            c = np.random.choice(np.where(self.adj[idx + 4] == 0)[0])
            if node.op_un_bin == 0:  # unary -> binary
                node.op_un_bin = 1
                if np.random.uniform(0, 1) <= 0.5:  # add right conn
                    self.adj[idx + 4][c] = 2
                else:
                    self.adj[idx + 4][self.adj[idx + 4] == 1] = 2
                    self.adj[idx + 4][c] = 1
            else:  # binary -> unary
                node.op_un_bin = 0
                if np.random.uniform(0, 1) <= 0.5:  # delete right conn
                    self.adj[idx + 4][self.adj[idx + 4] == 2] = 0
                else:
                    self.adj[idx + 4][self.adj[idx + 4] == 1] = 0
                    self.adj[idx + 4][self.adj[idx + 4] == 2] = 1

        # Validate mutation
        self.set_active()
        active_adj = self.adj[self.active_nodes >= 1][:, self.active_nodes >= 1]
        g = nx.from_numpy_array(active_adj, create_using=nx.DiGraph)

        # Check for cycles
        try:
            nx.find_cycle(g)
            return False
        except nx.NetworkXNoCycle:
            pass

        # Check that both y and yhat are used
        if self.active_nodes[0] == 0 or self.active_nodes[1] == 0:
            return False

        # Check integrity
        if not self.check_integrity():
            return False

        # Check for duplicate structure
        if self.msg in msgs:
            return False

        # Check for similar phenotype (using L2 norm for consistency)
        for pheno in phenotypes:
            if np.linalg.norm(pheno - self.phenotype, ord=2) <= 0.01:
                return False

        return True

    def print_nodes(self) -> str:
        """Return a string representation of the loss function graph."""
        idx = np.where(self.adj[-1] >= 1)[0]
        if self.root.op_un_bin == 0:
            msg = "root: unary(node{})".format(idx[0] - 4)
        else:
            idx1 = np.where(self.adj[-1] == 1)[0][0]
            idx2 = np.where(self.adj[-1] == 2)[0][0]
            msg = "root: bin(node{}, node{})".format(idx1 - 4, idx2 - 4)

        for i in [3, 2, 1, 0]:
            msg = msg + "\n"
            idx = np.where(self.adj[4 + i] >= 1)[0]
            if self.nodes[i].op_un_bin == 0:  # unary
                if idx >= 4:
                    msg = msg + "node{}: unary(node{})".format(i, idx[0] - 4)
                else:
                    msg = msg + "node{}: unary({})".format(i, idx[0])
            else:  # binary
                idx1 = np.where(self.adj[4 + i] == 1)[0][0]
                idx2 = np.where(self.adj[4 + i] == 2)[0][0]
                if idx1 >= 4 and idx2 >= 4:
                    msg = msg + "node{}: binary(node{}, node{})".format(i, idx1 - 4, idx2 - 4)
                elif idx1 >= 4:
                    msg = msg + "node{}: binary(node{}, {})".format(i, idx1 - 4, idx2)
                elif idx2 >= 4:
                    msg = msg + "node{}: binary({}, node{})".format(i, idx1, idx2 - 4)
                else:
                    msg = msg + "node{}: binary({}, {})".format(i, idx1, idx2)
        return msg + "\n"

    def set_active(self):
        """Mark which nodes are active (connected to the root)."""
        self.root.active = True
        queue = []
        visited = [10]
        queue = np.concatenate((queue, np.where(self.adj[-1] != 0)[0].flatten())).tolist()
        self.active_nodes = np.zeros(shape=(9,))
        self.active_nodes[-1] = 1

        while queue:
            node = int(queue.pop(0))
            if node in visited:
                continue
            visited.append(node)
            queue = np.concatenate((queue, np.where(self.adj[node] != 0)[0].flatten())).tolist()
            self.active_nodes[node] = 1

        self.active_nodes = np.asarray(self.active_nodes, dtype=int)
        return

    @staticmethod
    def normalize(x: np.ndarray) -> np.ndarray:
        """Normalize array to [0, 1] range."""
        if np.abs(x.max() - x.min()) < 1e-4:
            return x
        return (x - x.min()) / (x.max() - x.min())

    def check_integrity(self) -> bool:
        """
        Check if the loss function has valid monotonicity properties.

        Returns:
            True if the loss function is valid, False otherwise
        """
        eps = 1e-7
        yhat = torch.tensor(
            np.vstack((np.linspace(0 + eps, 1 - eps, 1000),
                      1 - np.linspace(0 + eps, 1 - eps, 1000))).T,
            dtype=torch.float32
        )
        y = torch.tensor(
            np.asarray([[0, 1] * 1000]).reshape(1000, 2),
            dtype=torch.float32
        )

        p = self.call(y, yhat, pred=False).detach().cpu().numpy()
        self.phenotype = self.normalize(p)

        # Check if minimum is too close to 0.5
        if np.argmin(p) in range(490, 510) or np.argmin(-p) in range(490, 510):
            return False

        # Check monotonicity
        diff = np.diff(p)
        if np.all(diff < 0):
            self.flip = True
            self.phenotype = self.normalize(-p)
            return True
        elif np.all(diff > 0):
            self.flip = False
            return True
        else:
            t = np.sign(diff)
            sz = t == 0  # any zeros
            if np.sum(sz) > 10:  # get rid of plateaus
                return False
            if np.all(t == 0):  # all zeros
                return False

            # Fill in zeros
            while sz.any():
                t[sz] = np.roll(t, 1)[sz]
                sz = t == 0

            # Check for too many oscillations
            if np.sum((np.roll(t, 1) - t) != 0) > 2:
                return False
            else:
                if t[2] == -1:
                    self.flip = False
                else:  # parabola is upside down, so flip
                    self.flip = True
                    self.phenotype = self.normalize(-p)
                return True

    def call(self, y_true: torch.Tensor, yhat: torch.Tensor,
             cross_entropy: bool = False, pred: bool = True) -> torch.Tensor:
        """
        Compute the loss function.

        Args:
            y_true: True labels (one-hot encoded)
            yhat: Predicted probabilities
            cross_entropy: If True, use cross-entropy instead of evolved loss
            pred: If True, return mean reduction; if False, return per-sample loss

        Returns:
            Loss value
        """
        # Label smoothing
        num_classes = y_true.shape[-1]
        y = y_true * (1.0 - self.label_smoothing) + (self.label_smoothing / num_classes)

        # Cross-entropy baseline
        if cross_entropy:
            return -torch.sum(y * torch.log(yhat + 1e-7), dim=-1)

        # Constants
        one = torch.ones_like(y)
        neg_one = torch.ones_like(y) * -1.0

        # Initialize computation graph
        res = [y, yhat, one, neg_one] + [None] * 4
        msgs = ["y", "yhat", "1", "-1"] + [None] * 4

        # Compute intermediate nodes
        while np.any([j is None for j in res]):
            for i in range(4, 8):
                if res[i] is not None:
                    continue
                if self.active_nodes[i] != 1:
                    res[i] = torch.tensor(-1.0)
                    continue

                inds = np.where(self.adj[i] >= 1)[0]
                if len(inds) == 2:
                    if res[inds[0]] is None or res[inds[1]] is None:
                        continue
                    idx1 = np.where(self.adj[i] == 1)[0][0]
                    idx2 = np.where(self.adj[i] == 2)[0][0]
                    t, msg = self.nodes[i - 4].call(res[idx1], res[idx2], msgs[idx1], msgs[idx2])
                else:
                    if res[inds[0]] is None:
                        continue
                    t, msg = self.nodes[i - 4].call(res[inds[0]], None, msgs[inds[0]], None)
                res[i] = t
                msgs[i] = msg

        # Compute root node
        inds = np.where(self.adj[-1] >= 1)[0]
        if len(inds) == 2:
            idx1 = np.where(self.adj[-1] == 1)[0][0]
            idx2 = np.where(self.adj[-1] == 2)[0][0]
            t, msg = self.root.call(res[idx1], res[idx2], msgs[idx1], msgs[idx2])
        else:
            t, msg = self.root.call(res[inds[0]], None, msgs[inds[0]], None)

        self.msg = msg

        # Compute result
        if self.flip:
            if pred:
                result = -torch.mean(torch.sum(t, dim=-1))
            else:
                result = -torch.sum(t, dim=-1)
        else:
            if pred:
                result = torch.mean(torch.sum(t, dim=-1))
            else:
                result = torch.sum(t, dim=-1)

        # Clamp to prevent extreme values (broken loss functions)
        result = torch.clamp(result, min=1e-7, max=100.0)
        return result


class GeneticAlgorithmRegularized:
    """
    Regularized evolutionary algorithm for loss function search.

    Args:
        gen_size: Population size
    """

    def __init__(self, gen_size: int):
        self.gen_size = gen_size
        self.gen = []
        self.fitness = []
        self.prev_individuals = []
        self.best_individuals = []
        self.best_fit = []
        self.mean_fit = []
        self.median_fit = []
        self.min_fit = []
        self.similarities = []
        self.phenotypes = []
        self.functions = []
        self.index = 0

        self.init_gen = []
        self.init_fitness = []

        # KDTree for efficient phenotype distance checking
        self.phenotype_tree = None
        self.phenotype_rebuild_interval = 10  # Rebuild every 10 iterations

    def initialize(self, fitness_function_1: Callable, fitness_function_2: Callable,
                   init_size: int, device: Optional[torch.device] = None):
        """
        Initialize the population.

        Args:
            fitness_function_1: First fitness function (for screening)
            fitness_function_2: Second fitness function (for main evaluation)
            init_size: Number of initial candidates to evaluate
            device: Device to use for training
        """
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        msg = "TRAINING INITIAL POPULATION\nUsing Fitness Function 1"
        print(msg)
        logging.info(msg)
        start = time.time()

        self.init_gen = []
        self.init_fitness = []

        for i in range(0, init_size):
            self.init_gen.append(Loss())  # random loss
            result = fitness_function_1(self.init_gen[i].call, device)

            if result is None:
                msg = " INIT MODEL ARCHITECTURE FAILED..."
                self.init_fitness.append(0)
            else:
                f, v, t, hist = result
                self.init_gen[i].hist = hist
                msg = " MODEL {} -> Val Acc: {}, Val Loss: {}, Time: {}, Fun: {}".format(
                    i, f, v, t, self.init_gen[i].msg
                )
                self.init_fitness.append(f)
            print(msg)
            logging.info(msg)

        self.init_fitness = np.asarray(self.init_fitness)
        self.init_gen = np.asarray(self.init_gen)
        bst = np.argsort(-self.init_fitness)[0:self.gen_size]
        self.fitness = self.init_fitness[bst]
        self.gen = self.init_gen[bst]

        msg = "TAKING BEST {}\nUSING FITNESS FUNCTION 2".format(self.gen_size)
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
                msg = " MODEL {} -> Val Acc: {}, Val Loss: {}, Time: {}, Fun: {}".format(
                    i, f, v, t, self.gen[i].msg
                )
                self.fitness[i] = f
            print(msg)
            logging.info(msg)

        finish = time.time()
        msg = " Time Elapsed: {} min".format((finish - start) / 60.0)
        print(msg)
        logging.info(msg)

    def evolve(self, max_iter: int, fitness_function: Callable,
               device: Optional[torch.device] = None):
        """
        Evolve the population for a number of iterations.

        Args:
            max_iter: Number of evolution iterations
            fitness_function: Fitness function to use
            device: Device to use for training
        """
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        start = time.time()

        for k in range(self.index, self.index + max_iter):
            # Rebuild KDTree periodically for efficient phenotype checking
            if k % self.phenotype_rebuild_interval == 0:
                phenotypes = np.array([ind.phenotype for ind in self.gen if ind.phenotype is not None])
                if len(phenotypes) > 0:
                    self.phenotype_tree = cKDTree(phenotypes)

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

                    if not child.mutate([ind.msg for ind in self.gen], []):
                        done_mutating -= 1
                        continue

                    # Use KDTree for efficient O(log n) phenotype distance checking
                    if self.phenotype_tree is not None and child.phenotype is not None:
                        distances, _ = self.phenotype_tree.query(child.phenotype, k=1)
                        if distances <= 0.01:
                            done_mutating -= 1
                            continue

                    break

                # Evaluate child
                result = fitness_function(child.call, device)
                if result is None:
                    max_redo -= 1
                    if max_redo == 0:
                        msg = "CHILD ARCHITECTURE FAILED... {}".format(child.msg)
                        f = 0
                        child.hist = None
                else:
                    f, v, t, hist = result
                    child.hist = hist
                    msg = "CHILD {}-> Val Acc: {}, Val Loss: {}, Time: {}, Fun: {}".format(
                        k, f, v, t, child.msg
                    )
                    break

            msg = " -> Mutation From: {} <-> ".format(chosen.msg) + msg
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

            msg = "  Best Fit: {}, Mean Fit: {}, Median Fit: {}, Min Fit: {}".format(
                fit_best, fit_mean, fit_median, fit_min
            )
            print(msg)
            logging.info(msg)

        finish = time.time()
        msg = " Time Elapsed: {} min".format((finish - start) / 60.0)
        print(msg)
        logging.info(msg)
        self.index += max_iter


def create_parser():
    """Create command line parser for the evolution experiment."""
    parser = argparse.ArgumentParser(description='Neural Loss Evolution with ViT in PyTorch')
    parser.add_argument('--logs_file', type=str, default='nas_loss_vit_pytorch.log',
                       help='Output File For Logging')
    parser.add_argument('--save_dir', type=str, default='nas_loss_vit_pytorch',
                       help='Save Directory for saving Logs/Checkpoints')
    parser.add_argument('--save_file', type=str, default='nas_loss_vit_pytorch',
                       help='Save File for Algorithm')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda or cpu)')
    parser.add_argument('--resume', type=str, default=None,
                       help='Path to checkpoint file to resume from')
    parser.add_argument('--tensorboard', action='store_true', default=True,
                       help='Enable TensorBoard logging (default: True)')
    parser.add_argument('--tensorboard_dir', type=str, default='runs',
                       help='TensorBoard log directory (default: runs)')
    return parser


def find_latest_checkpoint(save_dir: str, save_file: str) -> Optional[str]:
    """Find the latest checkpoint file."""
    checkpoints = glob.glob(os.path.join(save_dir, f"{save_file}_vit_*"))
    if not checkpoints:
        init_file = os.path.join(save_dir, f"{save_file}_init")
        if os.path.exists(init_file):
            return init_file
        return None

    # Sort by stage number
    checkpoints.sort(key=lambda x: int(x.split('_')[-1]) if x.split('_')[-1].isdigit() else -1)
    return checkpoints[-1] if checkpoints else None


if __name__ == "__main__":
    parser = create_parser()
    args = parser.parse_args()
    gen_size = 100

    logging.basicConfig(
        filename=args.logs_file,
        level=logging.DEBUG,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )

    if not os.path.exists(args.save_dir):
        os.makedirs(args.save_dir)

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Initialize TensorBoard logger
    tb_logger = None
    if args.tensorboard:
        tb_logger = EvolutionLogger(
            log_dir=args.tensorboard_dir,
            experiment_name='vit_evolution'
        )
        print(f"TensorBoard logging enabled. Run: tensorboard --logdir={args.tensorboard_dir}")

    # Resume from checkpoint or start fresh
    start_stage = 0
    if args.resume:
        checkpoint_path = args.resume
        print(f"Resuming from checkpoint: {checkpoint_path}")
        with open(checkpoint_path, 'rb') as f:
            algo = pickle.load(f)
        # Determine which stage we're at
        if '_init' in checkpoint_path:
            start_stage = 0
        else:
            try:
                start_stage = int(checkpoint_path.split('_')[-1]) + 1
            except (ValueError, IndexError):
                start_stage = 0
        print(f"Resuming from stage {start_stage}")
    elif args.save_dir:
        # Try to auto-resume from latest checkpoint
        latest = find_latest_checkpoint(args.save_dir, args.save_file)
        if latest:
            print(f"Found existing checkpoint: {latest}")
            response = input("Resume from this checkpoint? [y/N]: ")
            if response.lower() == 'y':
                with open(latest, 'rb') as f:
                    algo = pickle.load(f)
                if '_init' in latest:
                    start_stage = 0
                else:
                    try:
                        start_stage = int(latest.split('_')[-1]) + 1
                    except (ValueError, IndexError):
                        start_stage = 0
                print(f"Resuming from stage {start_stage}")
            else:
                algo = None
                start_stage = 0
        else:
            algo = None
            start_stage = 0
    else:
        algo = None
        start_stage = 0

    # Initialize if not resuming
    if algo is None:
        print("Starting fresh evolution...")
        algo = GeneticAlgorithmRegularized(gen_size=gen_size)
        algo.initialize(
            fitness_function_1=fitness_function_vit_standard,
            fitness_function_2=fitness_function_vit_rand_aug,
            init_size=1000,
            device=device
        )
        checkpoint_path = os.path.join(args.save_dir, f"{args.save_file}_init")
        pickle.dump(algo, open(checkpoint_path, "wb"))
        print(f"Saved initialization checkpoint: {checkpoint_path}")

        if tb_logger:
            tb_logger.log_initialization(algo.init_fitness, 1000, gen_size)

    start = time.time()
    msg = "--- Starting Evolution ---"
    logging.info(msg)
    print(msg)

    msg = "--- Vision Transformer ----"
    print(msg)

    total_stages = 8
    for i in range(start_stage, total_stages):
        stage_start = time.time()
        print(f"\n{'='*60}")
        print(f"Stage {i+1}/{total_stages} (500 iterations)")
        print(f"{'='*60}")

        algo.evolve(max_iter=500, fitness_function=fitness_function_vit_rand_aug, device=device)

        checkpoint_path = os.path.join(args.save_dir, f"{args.save_file}_vit_{i}")
        pickle.dump(algo, open(checkpoint_path, "wb"))
        print(f"Saved checkpoint: {checkpoint_path}")

        stage_time = (time.time() - stage_start) / 60.0
        best_fitness = np.max(algo.fitness[algo.fitness > 0])
        best_idx = np.argmax(algo.fitness)
        best_loss_msg = algo.gen[best_idx].msg

        print(f"Stage {i+1} completed in {stage_time:.1f} min")
        print(f"Best fitness: {best_fitness:.4f}")
        print(f"Best loss: {best_loss_msg}")

        if tb_logger:
            tb_logger.log_stage_completion(
                stage=i,
                total_stages=total_stages,
                time_elapsed=stage_time,
                best_fitness=best_fitness,
                best_loss_msg=best_loss_msg
            )

    finish = time.time()
    msg = "--- ENDING Evolution ---"
    print(msg)
    logging.info(msg)
    total_time = (finish - start) / 60.0
    msg = f"--- Total Time Taken: {total_time:.1f} min ---"
    logging.info(msg)
    print(msg)

    if tb_logger:
        # Log final hyperparameters and metrics
        hparams = {
            'gen_size': gen_size,
            'total_stages': total_stages,
            'iterations_per_stage': 500,
            'device': str(device)
        }
        metrics = {
            'final_best_fitness': float(np.max(algo.fitness[algo.fitness > 0])),
            'final_mean_fitness': float(np.mean(algo.fitness[algo.fitness > 0])),
            'total_time_min': total_time
        }
        tb_logger.log_hyperparameters(hparams, metrics)
        tb_logger.close()
        print(f"\nTensorBoard logs saved to: {args.tensorboard_dir}/vit_evolution")
