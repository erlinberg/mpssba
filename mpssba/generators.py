import quimb.tensor as qtn
import quimb as qu
import numpy as np
from jax import random
import pickle
import os
from qfso.distributions.generate import generate_distribution_with_target_entropy

def _generate_boltzmann_distribution(n_states: int, **kwargs) -> np.ndarray:
    seed = kwargs.get("seed", 42)
    target_entropy = kwargs.get("target_entropy", np.log(n_states) / 2.0)
    key = random.PRNGKey(seed)
    
    return np.asarray(
        generate_distribution_with_target_entropy(n_states, target_entropy, key)
    )

def _generate_uniform_distribution(n_states: int, **kwargs) -> np.ndarray:
    return np.ones(n_states) / n_states

DISTRIBUTION_REGISTRY = {
    "boltzmann": _generate_boltzmann_distribution,
    "uniform": _generate_uniform_distribution,
}

def get_target_distribution(method: str, n_states: int, **kwargs) -> np.ndarray:
    generator = DISTRIBUTION_REGISTRY.get(method)
    if not generator:
        raise ValueError(f"Unknown distribution method '{method}'. Available: {list(DISTRIBUTION_REGISTRY.keys())}")
    return generator(n_states, **kwargs)

def _create_random_factorized_mps(n_qubits: int, bond_dim: int, **kwargs) -> qtn.MatrixProductState:
    mps = qtn.MPS_rand_state(n_qubits, bond_dim=1, cyclic=False, normalize=True)
    mps.expand_bond_dimension_(bond_dim)
    
    for t in mps.tensors:
        t.modify(data=t.data + np.random.randn(*t.data.shape) * 1e-2)

    return mps

def _create_random_full_mps(n_qubits: int, bond_dim: int, **kwargs) -> qtn.MatrixProductState:
    mps = qtn.MPS_rand_state(n_qubits, bond_dim=bond_dim, cyclic=False, normalize=True)

    return mps

def _create_uniform_superposition_mps(n_qubits: int, bond_dim: int, **kwargs) -> qtn.MatrixProductState:
    circ = qtn.CircuitMPS(n_qubits, max_bond=bond_dim, cutoff=1e-20)
    
    for i in range(n_qubits):
        circ.apply_gate("H", i)

    mps = circ.psi.copy()
    mps.expand_bond_dimension_(bond_dim)
    
    return mps

def _create_mps_from_pickle(file_path: str, **kwargs) -> qtn.MatrixProductState:
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Pickle file {file_path} not found.")
    
    with open(file_path, "rb") as f:
        # Load the last snapshot of the MPS from the pickle file
        mps = pickle.load(f)["snapshots"][-1]

    return mps

def _create_random_nary_ttn(n_qubits: int, bond_dim: int, structure: list) -> qtn.TensorNetwork:
    if structure is None:
        raise ValueError("Structure must be provided for n-ary TTN.")
        
    ttn = qtn.TensorNetwork()
    
    active_bonds = [(f"k{i}", 2) for i in range(n_qubits)]
    
    node_idx = 0
    
    for level, arity in enumerate(structure):
        if len(active_bonds) <= 1:
            break
            
        next_bonds = []
        
        for i in range(0, len(active_bonds), arity):
            group = active_bonds[i:i+arity]
            
            is_root = (level == len(structure) - 1) and (i == 0) and (len(group) == len(active_bonds))
            
            group_bonds = [b[0] for b in group]
            group_dims = [b[1] for b in group]
            
            if is_root:
                data_shape = tuple(group_dims)
                data = np.random.randn(*data_shape)
                data /= np.linalg.norm(data)
                
                ttn.add_tensor(qtn.Tensor(
                    data,
                    inds=tuple(group_bonds),
                    tags={"ROOT"}
                ))
            else:
                up_bond = f"v_L{level}_{node_idx}"
                upper_bd = min(bond_dim, int(np.prod(group_dims)))
                
                data_shape = tuple(group_dims) + (upper_bd,)
                data = np.random.randn(*data_shape)
                data /= np.linalg.norm(data)
                
                tags = set()
                if level == 0:
                    tags.add(f"SITE_{node_idx}")
                    tags.add("SITE")
                else:
                    tags.add(f"INNER_{level}_{node_idx}")
                    tags.add("INNER")
                    
                ttn.add_tensor(qtn.Tensor(
                    data,
                    inds=tuple(group_bonds) + (up_bond,),
                    tags=tags
                ))
                
                next_bonds.append((up_bond, upper_bd))
                node_idx += 1
                
        active_bonds = next_bonds
        node_idx = 0

    if len(active_bonds) > 1:
        group_bonds = [b[0] for b in active_bonds]
        group_dims = [b[1] for b in active_bonds]
        
        data_shape = tuple(group_dims)
        data = np.random.randn(*data_shape)
        data /= np.linalg.norm(data)
        
        ttn.add_tensor(qtn.Tensor(
            data,
            inds=tuple(group_bonds),
            tags={"ROOT"}
        ))
        
    return ttn

NETWORK_INIT_REGISTRY = {
    "rnd_full": _create_random_full_mps,
    "rnd_fact": _create_random_factorized_mps,
    "uniform": _create_uniform_superposition_mps,
    "from_pickle": _create_mps_from_pickle,
    "nttn_rnd_full": _create_random_nary_ttn,
}

MPS_INIT_REGISTRY = NETWORK_INIT_REGISTRY  # Backwards compatibility alias

def get_initial_network(method: str, **kwargs) -> qtn.TensorNetwork:
    initializer = NETWORK_INIT_REGISTRY.get(method)
    if not initializer:
        raise ValueError(f"Unknown network initialization '{method}'. Available: {list(NETWORK_INIT_REGISTRY.keys())}")
    return initializer(**kwargs)

get_initial_mps = get_initial_network  # Backwards compatibility alias
