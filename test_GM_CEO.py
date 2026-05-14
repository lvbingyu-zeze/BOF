import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random

# ==================== MLP Network ====================
class MLP(nn.Module):
    """MLP for predicting importance weights for selection, crossover, and mutation"""
    def __init__(self, input_dim, hidden_dim=64):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, 3)  # Ws, Wc, Wm
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.sigmoid(self.fc3(x))
        return x  # [Ws, Wc, Wm]


# ==================== GRA (Greedy Routing Algorithm) ====================
class GRA:
    """Greedy Routing Algorithm for UAV allocation"""
    def __init__(self, n_c, n_b, n_m_u, Tf_max, q_max, customer_positions, warehouse_positions):
        self.n_c = n_c
        self.n_b = n_b
        self.n_m_u = n_m_u
        self.Tf_max = Tf_max
        self.q_max = q_max
        self.customer_positions = customer_positions
        self.warehouse_positions = warehouse_positions

    def calculate_distance(self, pos1, pos2):
        return np.sqrt(np.sum((pos1 - pos2) ** 2))

    def run(self):
        C = set(range(self.n_c))
        k = 0
        allocations = []

        while C and k < self.n_m_u:
            k += 1
            current_pos = self.warehouse_positions[0].copy()
            allocated_customers = []
            Tf_cum = 0
            q_cum = 0

            while C:
                min_dist = float('inf')
                nearest_customer = None
                for c in C:
                    dist = self.calculate_distance(current_pos, self.customer_positions[c])
                    if dist < min_dist:
                        min_dist = dist
                        nearest_customer = c

                if nearest_customer is None:
                    break

                new_Tf = Tf_cum + min_dist
                new_q = q_cum + 1

                if new_Tf <= self.Tf_max[k-1] and new_q <= self.q_max[k-1]:
                    allocated_customers.append(nearest_customer)
                    current_pos = self.customer_positions[nearest_customer].copy()
                    Tf_cum = new_Tf
                    q_cum = new_q
                    C.remove(nearest_customer)
                else:
                    break

            allocations.append(allocated_customers)

        n_m_u_prime = k
        total_cost = self.calculate_total_cost(allocations)

        # Try adding more UAVs
        for s in range(n_m_u_prime + 1, self.n_m_u + 1):
            C_temp = set(range(self.n_c))
            temp_allocations = []
            temp_k = 0

            while C_temp and temp_k < s:
                temp_k += 1
                current_pos = self.warehouse_positions[0].copy()
                allocated_customers = []
                Tf_cum = 0
                q_cum = 0

                while C_temp:
                    min_dist = float('inf')
                    nearest_customer = None
                    for c in C_temp:
                        dist = self.calculate_distance(current_pos, self.customer_positions[c])
                        if dist < min_dist:
                            min_dist = dist
                            nearest_customer = c

                    if nearest_customer is None:
                        break

                    new_Tf = Tf_cum + min_dist
                    new_q = q_cum + 1

                    if new_Tf <= self.Tf_max[temp_k-1] and new_q <= self.q_max[temp_k-1]:
                        allocated_customers.append(nearest_customer)
                        current_pos = self.customer_positions[nearest_customer].copy()
                        Tf_cum = new_Tf
                        q_cum = new_q
                        C_temp.remove(nearest_customer)
                    else:
                        break

                temp_allocations.append(allocated_customers)

            Fs = self.calculate_total_cost(temp_allocations)
            if Fs <= total_cost:
                total_cost = Fs
                n_m_u_prime = s
                allocations = temp_allocations

        return n_m_u_prime, allocations, total_cost

    def calculate_total_cost(self, allocations):
        total_cost = 0
        for alloc in allocations:
            if len(alloc) == 0:
                continue
            pos = self.warehouse_positions[0].copy()
            for c in alloc:
                total_cost += self.calculate_distance(pos, self.customer_positions[c])
                pos = self.customer_positions[c].copy()
            total_cost += self.calculate_distance(pos, self.warehouse_positions[0])
        return total_cost


# ==================== GM-CEO (Upper Level) ====================
class GM_CEO:
    def __init__(self, func, Np, Dim, Varmin, Varmax, N, MaxFES,
                 n_c=10, n_b=1, n_m_u=5, Tf_max=None, q_max=None,
                 customer_positions=None, warehouse_positions=None,
                 epsilon=1e-8, W=1e6, penalty_weight=1e6,
                 mlp_hidden_dim=64, mlp_lr=0.001, device='cpu'):

        self.func = func
        self.Np = Np
        self.Dim = Dim
        self.Varmin = Varmin
        self.Varmax = Varmax
        self.N = N
        self.MaxFES = MaxFES
        self.epsilon = epsilon
        self.W = W
        self.penalty_weight = penalty_weight
        self.device = device

        self.n_c = n_c
        self.n_b = n_b
        self.n_m_u = n_m_u
        self.Tf_max = Tf_max if Tf_max is not None else np.ones(n_m_u) * 100
        self.q_max = q_max if q_max is not None else np.ones(n_m_u) * 10
        self.customer_positions = customer_positions
        self.warehouse_positions = warehouse_positions

        if Np % 2 != 0:
            raise ValueError("Np must be even!")

        # Run GRA
        if customer_positions is not None and warehouse_positions is not None:
            self.gra = GRA(n_c, n_b, n_m_u, self.Tf_max, self.q_max,
                          customer_positions, warehouse_positions)
            self.n_m_u_prime, self.allocation, self.gra_cost = self.gra.run()
            print(f"GRA result: optimal UAVs={self.n_m_u_prime}, cost={self.gra_cost:.4f}")
        else:
            self.gra = None
            self.n_m_u_prime = n_m_u
            self.allocation = None
            self.gra_cost = None

        # Initialize population
        self.Population = np.random.rand(Np, Dim) * (Varmax - Varmin) + Varmin

        # If GRA provides initial solution, encode it into first individual
        if self.allocation is not None:
            self.Population[0, :] = self.encode_allocation(self.allocation)
            # Ensure all individuals are valid for UAV problem
            for i in range(1, Np):
                self.Population[i, :] = self.repair_constraints(self.Population[i, :])

        self.fit = self.fitness(self.Population)
        self.fBest = np.min(self.fit)
        self.index_best = np.argmin(self.fit)
        self.Best = self.Population[self.index_best, :]
        self.history = [self.fBest]

        self.low_chacos = np.array([-0.5, -0.25])
        self.up_chacos = np.array([0.5, 0.25])

        self.FEvals = Np
        self.t = 1

        # MLP
        self.mlp_input_dim = 2 * Dim + 1
        self.mlp = MLP(self.mlp_input_dim, mlp_hidden_dim).to(device)
        self.mlp_optimizer = optim.Adam(self.mlp.parameters(), lr=mlp_lr)

        self.training_data = deque(maxlen=1000)
        self.batch_size = 32
        self.counter = 0

    def encode_allocation(self, allocation):
        """Encode allocation scheme to binary vector"""
        D = self.n_m_u * self.n_c
        encoded = np.zeros(D)
        for u_idx, customers in enumerate(allocation):
            for c in customers:
                if u_idx < self.n_m_u and c < self.n_c:
                    encoded[u_idx * self.n_c + c] = 1

        if D < self.Dim:
            encoded = np.pad(encoded, (0, self.Dim - D), mode='constant')
        elif D > self.Dim:
            encoded = encoded[:self.Dim]
        return encoded

    def decode_allocation(self, individual):
        allocation = []
        for u_idx in range(self.n_m_u):
            customers = []
            for c in range(self.n_c):
                idx = u_idx * self.n_c + c
                if idx < len(individual) and individual[idx] > 0.5:
                    customers.append(c)
            allocation.append(customers)
        return allocation

    def check_constraints(self, individual):
        """Check if individual meets constraints"""
        allocation = self.decode_allocation(individual)

        for u_idx, customers in enumerate(allocation):
            if len(customers) == 0:
                continue
            if len(customers) > self.q_max[u_idx]:
                return False

            if self.warehouse_positions is not None and self.customer_positions is not None:
                pos = self.warehouse_positions[0].copy()
                Tf_cum = 0
                for c in customers:
                    dist = np.sqrt(np.sum((pos - self.customer_positions[c]) ** 2))
                    Tf_cum += dist
                    pos = self.customer_positions[c].copy()
                Tf_cum += np.sqrt(np.sum((pos - self.warehouse_positions[0]) ** 2))

                if Tf_cum > self.Tf_max[u_idx]:
                    return False

        all_customers = set()
        for customers in allocation:
            all_customers.update(customers)
        if len(all_customers) != self.n_c:
            return False

        return True

    def repair_constraints(self, individual):
        if self.gra is None:
            return individual

        # Use greedy approach to create valid allocation
        allocation = [[] for _ in range(self.n_m_u)]
        unassigned = list(range(self.n_c))

        for u_idx in range(self.n_m_u):
            if not unassigned:
                break
            current_pos = self.warehouse_positions[0].copy()
            Tf_cum = 0
            q_cum = 0

            while unassigned:
                min_dist = float('inf')
                nearest = None
                nearest_idx = None
                for i, c in enumerate(unassigned):
                    dist = np.sqrt(np.sum((current_pos - self.customer_positions[c]) ** 2))
                    if dist < min_dist:
                        min_dist = dist
                        nearest = c
                        nearest_idx = i

                new_Tf = Tf_cum + min_dist
                new_q = q_cum + 1

                if new_Tf <= self.Tf_max[u_idx] and new_q <= self.q_max[u_idx]:
                    allocation[u_idx].append(nearest)
                    current_pos = self.customer_positions[nearest].copy()
                    Tf_cum = new_Tf
                    q_cum = new_q
                    unassigned.pop(nearest_idx)
                else:
                    break

        # If still unassigned, force assign to UAVs with capacity
        if unassigned:
            for c in unassigned:
                for u_idx in range(self.n_m_u):
                    if len(allocation[u_idx]) < self.q_max[u_idx]:
                        # Check if adding violates time constraint
                        pos = self.warehouse_positions[0].copy()
                        Tf_cum = 0
                        for existing_c in allocation[u_idx]:
                            Tf_cum += np.sqrt(np.sum((pos - self.customer_positions[existing_c]) ** 2))
                            pos = self.customer_positions[existing_c].copy()
                        Tf_cum += np.sqrt(np.sum((pos - self.customer_positions[c]) ** 2))
                        Tf_cum += np.sqrt(np.sum((self.customer_positions[c] - self.warehouse_positions[0]) ** 2))

                        if Tf_cum <= self.Tf_max[u_idx]:
                            allocation[u_idx].append(c)
                            break
                else:
                    # Force assign to first UAV if no other option
                    allocation[0].append(c)

        return self.encode_allocation(allocation)

    def calculate_objective(self, individual):
        """Calculate objective function value F_u"""
        allocation = self.decode_allocation(individual)

        if self.gra is not None:
            return self.gra.calculate_total_cost(allocation)
        else:
            if self.func is not None:
                return self.func(individual)
            return np.sum(individual)

    def fitness(self, x):
        if x.ndim == 1:
            x = x.reshape(1, -1)
        N = x.shape[0]
        fit = np.zeros(N)
        for i in range(N):
            # Calculate objective
            F_u = self.calculate_objective(x[i, :])

            # Check constraints
            if not self.check_constraints(x[i, :]):
                F_u = F_u + self.penalty_weight

            # Fitness = 1 / (F_u + epsilon)
            fit[i] = 1.0 / (F_u + self.epsilon)
        return fit

    def bound_constraint(self, v):
        """Handle boundary violations"""
        if v.ndim == 1:
            v = v.reshape(1, -1)

        N, dim = v.shape
        low_state = np.tile(self.Varmin, (N, 1))
        up_state = np.tile(self.Varmax, (N, 1))

        # Lower bound
        mask_low = v < low_state
        v = np.where(mask_low,
                     np.minimum(up_state, 2 * low_state - v),
                     v)

        # Upper bound
        mask_up = v > up_state
        v = np.where(mask_up,
                     np.maximum(low_state, 2 * up_state - v),
                     v)

        return v

    def EDM(self, x0, y0, iter_count):
        """Exponential discrete memristor (E-DM) map"""
        k = 2.66
        x = np.zeros((iter_count + 1, self.Dim))
        y = np.zeros((iter_count + 1, self.Dim))
        x[0, :] = x0
        y[0, :] = y0
        for j in range(iter_count):
            x[j + 1, :] = k * (np.exp(-np.cos(np.pi * y[j, :])) - 1) * x[j, :]
            y[j + 1, :] = y[j, :] + x[j, :]
        return np.vstack((x[1:, :], y[1:, :]))

    def binomial_crossover(self, p, v, CR):
        """Binomial crossover"""
        N, dim = v.shape
        t = np.random.rand(N, dim) < CR
        random_cols = np.random.randint(0, dim, N)
        linear_indices = np.ravel_multi_index((np.arange(N), random_cols), (N, dim))
        t.ravel()[linear_indices] = 1
        u = t * v + (1 - t) * p
        return u

    def prepare_mlp_input(self, parent1, parent2, position):
        features = np.concatenate([parent1.flatten(), parent2.flatten(), [position]])
        return torch.FloatTensor(features).to(self.device)

    def get_mlp_weights(self, parent1, parent2, position):
        with torch.no_grad():
            features = self.prepare_mlp_input(parent1, parent2, position)
            weights = self.mlp(features.unsqueeze(0))
            return weights.squeeze().cpu().numpy()

    def collect_training_samples(self):
        if len(self.training_data) < self.batch_size:
            return None, None

        batch = random.sample(self.training_data, min(self.batch_size, len(self.training_data)))
        features = torch.stack([b[0] for b in batch])
        labels = torch.FloatTensor([b[1] for b in batch]).to(self.device)
        return features, labels

    def train_mlp(self):
        features, labels = self.collect_training_samples()
        if features is None:
            return

        self.mlp.train()
        self.mlp_optimizer.zero_grad()

        outputs = self.mlp(features).mean(dim=1)

        pos_weight = torch.tensor([2.33]).to(self.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        loss = criterion(outputs, labels)

        loss.backward()
        self.mlp_optimizer.step()

        return loss.item()

    def mlp_guided_selection(self):
        weights = np.zeros(self.Np)
        for i in range(self.Np):
            w = self.get_mlp_weights(self.Population[i], self.Population[i], 0.0)
            weights[i] = w[0]

        weights = np.maximum(weights, 0.01)
        weights = weights / np.sum(weights)

        parent1_idx = np.random.choice(self.Np, p=weights)
        parent2_idx = np.random.choice(self.Np, p=weights)
        max_attempts = 10
        attempts = 0
        while parent2_idx == parent1_idx and attempts < max_attempts:
            parent2_idx = np.random.choice(self.Np, p=weights)
            attempts += 1
        if parent2_idx == parent1_idx:
            parent2_idx = (parent1_idx + 1) % self.Np

        return parent1_idx, parent2_idx

    def mlp_guided_crossover(self, parent1, parent2):
        dim = len(parent1)
        crossover_weights = np.zeros(dim)
        for d in range(dim):
            w = self.get_mlp_weights(parent1, parent2, d / max(dim, 1))
            crossover_weights[d] = w[1]

        CR = np.random.rand()
        CR = CR * (0.5 + 0.5 * np.mean(crossover_weights))
        CR = np.clip(CR, 0.1, 0.9)

        mask = np.random.rand(dim) < CR
        child = parent1.copy()
        child[mask] = parent2[mask]

        return child, CR

    def mlp_guided_mutation(self, individual):
        dim = len(individual)
        mutation_weights = np.zeros(dim)

        for d in range(dim):
            w = self.get_mlp_weights(individual, individual, d / max(dim, 1))
            mutation_weights[d] = w[2]

        mutated = individual.copy()
        for d in range(dim):
            if mutation_weights[d] < 0.3:
                if np.random.rand() < 0.1:
                    mutated[d] = np.random.rand() * (self.Varmax - self.Varmin) + self.Varmin

        return mutated

    def add_training_sample(self, individual, fitness_value):
        all_fitness = self.fit.copy()
        threshold = np.percentile(all_fitness, 70)
        label = 1.0 if fitness_value >= threshold else 0.0

        features = torch.FloatTensor(
            np.concatenate([individual.flatten(), individual.flatten(), [0.5]])
        ).to(self.device)

        self.training_data.append((features, label))

    def handle_stagnation(self, old, new):
        if abs(old - new) < 1e-8:
            self.counter += 1
            return self.counter > 50
        else:
            self.counter = 0
            return False

    def optimize(self):
        """Main optimization loop"""
        while self.FEvals < self.MaxFES:
            oldfBest = self.fBest
            rand_num = np.random.permutation(self.Np)
            ub = np.max(self.Population, axis=0)
            lb = np.min(self.Population, axis=0)

            # Collect training samples
            for i in range(self.Np):
                self.add_training_sample(self.Population[i], self.fit[i])

            # Train MLP periodically
            if self.t % 5 == 0 and len(self.training_data) >= self.batch_size:
                loss = self.train_mlp()
                if loss is not None and self.t % 10 == 0:
                    print(f"  MLP loss: {loss:.4f}")

            for i in range(0, self.Np, 2):
                # Select parents
                if np.random.rand() < 0.5 and len(self.training_data) >= self.batch_size:
                    idx1, idx2 = self.mlp_guided_selection()
                else:
                    index = rand_num[i:i + 2]
                    idx1, idx2 = index[0], index[1]

                xy = self.Population[[idx1, idx2], :]

                # Interval mapping
                denom = (ub - lb) + np.finfo(float).eps
                xy_dot = (xy - lb) / denom * (
                    np.tile(self.up_chacos, (self.Dim, 1)).T - np.tile(self.low_chacos, (self.Dim, 1)).T
                ) + np.tile(self.low_chacos, (self.Dim, 1)).T

                # Generate chaotic individuals
                chaos_total = self.EDM(xy_dot[0, :], xy_dot[1, :], self.N)

                for k in range(2):
                    xy_chaos = chaos_total[k * self.N:(k + 1) * self.N, :]

                    # Map back to actual domain
                    range_chacos = self.up_chacos[k] - self.low_chacos[k]
                    xy_chaos_dot = ((xy_chaos - self.low_chacos[k]) / range_chacos) * (ub - lb) + lb
                    xy_chaos_dot = self.bound_constraint(xy_chaos_dot)

                    # Mutation
                    if np.random.rand() < 0.5:
                        diff = xy_chaos_dot - xy[k, :]
                        xy_hat = xy[k, :] + np.random.rand(self.N, 1) * diff
                    else:
                        diff = xy_chaos_dot - xy[k, :]
                        xy_hat = self.Best + np.random.rand(self.N, 1) * diff

                    # MLP-guided mutation
                    if len(self.training_data) >= self.batch_size:
                        for j in range(self.N):
                            xy_hat[j] = self.mlp_guided_mutation(xy_hat[j])

                    # Crossover
                    if len(self.training_data) >= self.batch_size:
                        xy_trial = np.zeros_like(xy_hat)
                        for j in range(self.N):
                            parent = xy[k, :]
                            xy_trial[j], CR = self.mlp_guided_crossover(parent, xy_hat[j])
                    else:
                        CR = np.random.rand()
                        p_repeated = np.tile(xy[k, :], (self.N, 1))
                        xy_trial = self.binomial_crossover(p_repeated, xy_hat, CR)

                    xy_trial = self.bound_constraint(xy_trial)

                    # Repair constraints for UAV problem
                    if self.gra is not None:
                        for j in range(self.N):
                            if not self.check_constraints(xy_trial[j]):
                                xy_trial[j] = self.repair_constraints(xy_trial[j])

                    fit_xy_trial = self.fitness(xy_trial)
                    fBest_xy_trial = np.min(fit_xy_trial)
                    index_best = np.argmin(fit_xy_trial)
                    xy_trial_star = xy_trial[index_best, :]

                    # Selection
                    current_idx = idx1 if k == 0 else idx2
                    if fBest_xy_trial < self.fit[current_idx]:
                        self.Population[current_idx, :] = xy_trial_star
                        self.fit[current_idx] = fBest_xy_trial

            self.fBest = np.min(self.fit)
            self.index_best = np.argmin(self.fit)
            self.Best = self.Population[self.index_best, :]

            if self.handle_stagnation(oldfBest, self.fBest):
                print(f"Stagnation detected at iteration {self.t}")
                break

            self.t += 1
            if self.t % 10 == 0:
                obj_val = self.calculate_objective(self.Best)
                print(f"iter={self.t}  ObjVal={obj_val:.6f}  Fitness={self.fBest:.6f}")

            self.history.append(self.fBest)
            self.FEvals += self.N * self.Np

        # Final repair of best solution
        if self.gra is not None and not self.check_constraints(self.Best):
            self.Best = self.repair_constraints(self.Best)
            self.fBest = self.fitness(self.Best)[0]

        return self.Best, self.fBest, self.history


# ==================== Test Functions ====================
def sphere(x):
    return np.sum(x ** 2)

def rastrigin(x):
    return 10 * len(x) + np.sum(x**2 - 10 * np.cos(2 * np.pi * x))


# ==================== Example Usage ====================
if __name__ == "__main__":
    print("=" * 60)
    print("GM-CEO")
    print("=" * 60)

    # Test 1: Simple optimization
    print("\\n--- Test 1: Sphere function ---")
    Dim = 10
    gm_ceo = GM_CEO(
        func=sphere,
        Np=20,
        Dim=Dim,
        Varmin=-5.12,
        Varmax=5.12,
        N=5,
        MaxFES=5000,
        n_c=5,
        n_b=1,
        n_m_u=3,
        customer_positions=None,
        warehouse_positions=None,
        device='cpu'
    )
    best, fbest, history = gm_ceo.optimize()
    print(f"Best fitness: {fbest:.10f}")
    print(f"Objective value: {gm_ceo.calculate_objective(best):.10f}")

    # Test 2: UAV routing
    print("\\n--- Test 2: UAV routing problem ---")
    n_c = 10
    n_b = 1
    n_m_u = 5

    np.random.seed(42)
    customer_positions = np.random.rand(n_c, 2) * 100
    warehouse_positions = np.array([[50, 50]])
    Tf_max = np.ones(n_m_u) * 300
    q_max = np.ones(n_m_u) * 5

    Dim = n_m_u * n_c

    gm_ceo_uav = GM_CEO(
        func=None,
        Np=20,
        Dim=Dim,
        Varmin=0,
        Varmax=1,
        N=5,
        MaxFES=3000,
        n_c=n_c,
        n_b=n_b,
        n_m_u=n_m_u,
        Tf_max=Tf_max,
        q_max=q_max,
        customer_positions=customer_positions,
        warehouse_positions=warehouse_positions,
    )

    best_uav, fbest_uav, history_uav = gm_ceo_uav.optimize()
    print(f"\\nBest UAV allocation fitness: {fbest_uav:.10f}")
    print(f"Best objective value: {gm_ceo_uav.calculate_objective(best_uav):.10f}")
    print(f"Constraints satisfied: {gm_ceo_uav.check_constraints(best_uav)}")

    allocation = gm_ceo_uav.decode_allocation(best_uav)
    print(f"\\nUAV Allocation:")
    for i, customers in enumerate(allocation):
        print(f"  UAV {i+1}: customers {customers}")

