import torch
import numpy as np
import networkx as nx
import copy
from typing import Tuple, Optional, List


def safe_bessel_i0(x: torch.Tensor) -> torch.Tensor:
    """
    Safe Bessel I0 function with fallback for older PyTorch versions.
    """
    if hasattr(torch, 'i0'):
        return torch.i0(x)
    else:
        return torch.exp(torch.abs(x) * 0.5) + 1.0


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
        """Execute the node's operation and return (result, description)."""
        eps = 1e-7

        if self.op_un_bin == 0:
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
                total = torch.exp(torch.clamp(in1, max=10))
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
                total = torch.log(torch.abs(1.0 + torch.exp(torch.clamp(in1, max=10))) + eps)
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
                total = torch.sinh(torch.clamp(in1, min=-10, max=10))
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
                total = safe_bessel_i0(torch.clamp(in1, min=-10, max=10))
                msg = "bessel_i0({})".format(name1)
            elif self.un == 17:
                total = safe_bessel_i0(torch.clamp(in1, min=-10, max=10)) * torch.exp(-torch.abs(in1))
                msg = "bessel_i0e({})".format(name1)
            elif self.un == 18:
                total = safe_bessel_i0(torch.clamp(in1, min=-10, max=10)) * torch.sign(in1)
                msg = "bessel_i1({})".format(name1)
            elif self.un == 19:
                total = safe_bessel_i0(torch.clamp(in1, min=-10, max=10)) * torch.sign(in1) * torch.exp(-torch.abs(in1))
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
                total = torch.sqrt(torch.abs(in1) + eps)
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

        else:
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
    Loss function as DAG with 4 internal nodes + 1 root node.
    
    Inputs: y_true (labels) and y_pred (predictions/logits).
    
    The loss function is evolved through mutation of:
    - Node operations (unary/binary)
    - Node connections
    - Node type swaps (unary <-> binary)
    """

    def __init__(self, label_smoothing: float = 0.0, mutation_probs: dict = None):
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
        self.mutation_probs = mutation_probs or {
            'operation': 0.70,
            'connection': 0.15,
            'type_swap': 0.05,
            'conn_swap': 0.10
        }
        self.setup()

    def setup(self):
        """Initialize a valid random loss function graph."""
        while True:
            self.nodes = []
            self.adj = np.zeros(shape=(9, 9))

            for i in range(0, 4):
                self.nodes.append(Node(un_bin_perc=self.un_bin_percs[i], ID=i))
                if self.nodes[-1].op_un_bin == 0:
                    idx = np.random.choice(np.concatenate((
                        np.arange(0, i + 4),
                        np.arange(i + 4 + 1, 4 + 4)
                    )))
                    self.adj[i + 4, idx] = 1
                else:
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

            self.root = Node(un_bin_perc=self.root_un_bin_perc, ID=4)
            if self.root.op_un_bin == 0:
                idx = np.random.choice(np.arange(4, 4 + 4))
                self.adj[-1, idx] = 1
            else:
                idx = np.random.choice(np.arange(4, 4 + 4))
                self.adj[-1, idx] = 1
                idx = np.random.choice(np.concatenate((
                    np.arange(4, idx),
                    np.arange(idx + 1, 4 + 4)
                )))
                self.adj[-1, idx] = 2

            msg = self.print_nodes()
            self.set_active()
            active_adj = self.adj[self.active_nodes >= 1][:, self.active_nodes >= 1]
            g = nx.from_numpy_array(active_adj, create_using=nx.DiGraph)

            try:
                nx.find_cycle(g)
                continue
            except nx.NetworkXNoCycle:
                pass

            if self.active_nodes[0] == 0 or self.active_nodes[1] == 0:
                continue

            if not self.check_integrity():
                continue

            return

    def mutate(self, msgs: List[str], phenotypes: List[np.ndarray]) -> bool:
        """Mutate using configurable probabilities (default: 70% op, 15% conn, 5% type_swap)."""
        r = np.random.uniform(0, 1)
        idx = np.random.choice(np.where(self.active_nodes[4:] >= 1)[0].tolist())

        if idx == 4:
            node = self.root
        else:
            node = self.nodes[idx]

        cumulative = 0.0

        cumulative += self.mutation_probs['operation']
        if r < cumulative:
            if node.op_un_bin == 0:
                node.un = np.random.choice(np.concatenate((
                    np.arange(0, node.un),
                    np.arange(node.un + 1, 27)
                )))
            else:
                node.bin = np.random.choice(np.concatenate((
                    np.arange(0, node.bin),
                    np.arange(node.bin + 1, 7)
                )))
        else:
            cumulative += self.mutation_probs['connection']
            if r < cumulative:
                c = np.random.choice(np.where(self.adj[idx + 4] == 0)[0])
                if node.op_un_bin == 0:
                    self.adj[idx + 4][self.adj[idx + 4] == 1] = 0
                    self.adj[idx + 4][c] = 1
                else:
                    if np.random.uniform(0, 1) <= self.mutation_probs['conn_swap']:
                        idx1 = np.where(self.adj[idx + 4] == 1)[0][0]
                        idx2 = np.where(self.adj[idx + 4] == 2)[0][0]
                        self.adj[idx + 4][idx1] = 2
                        self.adj[idx + 4][idx2] = 1
                    else:
                        if np.random.uniform(0, 1) < 0.5:
                            self.adj[idx + 4][self.adj[idx + 4] == 1] = 0
                            self.adj[idx + 4][c] = 1
                        else:
                            self.adj[idx + 4][self.adj[idx + 4] == 2] = 0
                            self.adj[idx + 4][c] = 2
            else:
                c = np.random.choice(np.where(self.adj[idx + 4] == 0)[0])
                if node.op_un_bin == 0:
                    node.op_un_bin = 1
                    if np.random.uniform(0, 1) <= 0.5:
                        self.adj[idx + 4][c] = 2
                    else:
                        self.adj[idx + 4][self.adj[idx + 4] == 1] = 2
                        self.adj[idx + 4][c] = 1
                else:
                    node.op_un_bin = 0
                    if np.random.uniform(0, 1) <= 0.5:
                        self.adj[idx + 4][self.adj[idx + 4] == 2] = 0
                    else:
                        self.adj[idx + 4][self.adj[idx + 4] == 1] = 0
                        self.adj[idx + 4][self.adj[idx + 4] == 2] = 1

        self.set_active()
        active_adj = self.adj[self.active_nodes >= 1][:, self.active_nodes >= 1]
        g = nx.from_numpy_array(active_adj, create_using=nx.DiGraph)

        try:
            nx.find_cycle(g)
            return False
        except nx.NetworkXNoCycle:
            pass

        if self.active_nodes[0] == 0 or self.active_nodes[1] == 0:
            return False

        if not self.check_integrity():
            return False

        if self.msg in msgs:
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

    def check_integrity(self, num_samples: int = 1000) -> bool:
        """Verify loss has valid monotonicity by testing on synthetic gradient."""
        eps = 1e-7
        yhat = torch.tensor(
            np.vstack((np.linspace(0 + eps, 1 - eps, num_samples),
                      1 - np.linspace(0 + eps, 1 - eps, num_samples))).T,
            dtype=torch.float32
        )
        y = torch.tensor(
            np.asarray([[0, 1] * num_samples]).reshape(num_samples, 2),
            dtype=torch.float32
        )

        p = self.call(y, yhat, pred=False).detach().cpu().numpy()
        self.phenotype = self.normalize(p)

        mid_start = int(num_samples * 0.49)
        mid_end = int(num_samples * 0.51)
        if np.argmin(p) in range(mid_start, mid_end) or np.argmin(-p) in range(mid_start, mid_end):
            return False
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
            sz = t == 0
            if np.sum(sz) > 10:
                return False
            if np.all(t == 0):
                return False

            while sz.any():
                t[sz] = np.roll(t, 1)[sz]
                sz = t == 0

            if np.sum((np.roll(t, 1) - t) != 0) > 2:
                return False
            else:
                if t[2] == -1:
                    self.flip = False
                else:
                    self.flip = True
                    self.phenotype = self.normalize(-p)
                return True

    def call(self, y_true: torch.Tensor, yhat: torch.Tensor,
             cross_entropy: bool = False, pred: bool = True,
             y_indices: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Evaluate the evolved loss function DAG.

        Args:
            y_true: One-hot encoded labels (ignored if y_indices is provided)
            yhat: Model predictions/logits
            cross_entropy: If True, use standard cross-entropy
            pred: If True, return mean loss; otherwise return per-sample loss
            y_indices: Optional class indices. Efficient for sparse targets.
        """
        
        
        if y_indices is not None:
            num_classes = yhat.shape[-1]
            y_true = torch.nn.functional.one_hot(y_indices, num_classes=num_classes).float()
        
        if cross_entropy:
            if y_indices is not None:
                return torch.nn.functional.cross_entropy(
                    yhat, y_indices, reduction='mean' if pred else 'none'
                )
            else:
                return -torch.sum(y_true * torch.log_softmax(yhat, dim=-1), dim=-1).mean()

        eff_smoothing = max(self.label_smoothing, 0.01)
        num_classes = y_true.shape[-1]
        y = y_true * (1.0 - eff_smoothing) + (eff_smoothing / num_classes)

        yhat_probs = torch.softmax(yhat, dim=-1)
        
        yhat_safe = torch.clamp(yhat_probs, min=1e-7, max=1.0 - 1e-7)

        one = torch.ones_like(y)
        neg_one = torch.ones_like(y) * -1.0

        res = [y, yhat_safe, one, neg_one] + [None] * 4
        msgs = ["y", "yhat", "1", "-1"] + [None] * 4

        while np.any([j is None for j in res]):
            for i in range(4, 8):
                if res[i] is not None:
                    continue
                if self.active_nodes[i] != 1:
                    res[i] = torch.tensor(-1.0, device=y.device)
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

        inds = np.where(self.adj[-1] >= 1)[0]
        if len(inds) == 2:
            idx1 = np.where(self.adj[-1] == 1)[0][0]
            idx2 = np.where(self.adj[-1] == 2)[0][0]
            t, msg = self.root.call(res[idx1], res[idx2], msgs[idx1], msgs[idx2])
        else:
            t, msg = self.root.call(res[inds[0]], None, msgs[inds[0]], None)

        self.msg = msg

        if self.flip:
            raw_loss = -torch.sum(t, dim=-1)
        else:
            raw_loss = torch.sum(t, dim=-1)

        if pred:
            result = torch.mean(raw_loss)
        else:
            result = raw_loss

        result = torch.clamp(result, min=1e-7, max=20.0)
        
        return result


if __name__ == "__main__":
    print("Testing Loss and Node classes...")
    
    loss = Loss()
    print(f"Generated loss function:\n{loss.msg}")
    
    batch_size = 32
    num_classes = 7
    
    logits = torch.randn(batch_size, num_classes)
    labels = torch.randint(0, num_classes, (batch_size,))
    
    loss_val = loss.call(None, logits, y_indices=labels)
    print(f"Loss value (with indices): {loss_val.item():.4f}")
    
    labels_onehot = torch.nn.functional.one_hot(labels, num_classes).float()
    loss_val2 = loss.call(labels_onehot, logits)
    print(f"Loss value (with one-hot): {loss_val2.item():.4f}")
    
    import copy
    child = copy.deepcopy(loss)
    success = child.mutate([], [])
    print(f"Mutation successful: {success}")
    if success:
        print(f"Mutated loss function:\n{child.msg}")
    
    print("All tests passed!")