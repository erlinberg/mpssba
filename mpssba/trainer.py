import quimb.tensor as qtn
import numpy as np
from mpssba.physics import precompute_pauli_z_indices, calculate_mps_wht_loss, calculate_ttn_wht_loss, normalize_tn_state
import jax
from typing import Any, Dict, Optional
from mpssba.experiment_setup import ExperimentSetup

jax.config.update("jax_enable_x64", True)

_current_target = None

def fetch_target_array_for_jax() -> np.ndarray:
    """
    This global variable and function exist to bypass JAX's compilation tracing.
    For large qubit counts, compiling the loss function takes 5-6 minutes.
    By using jax.pure_callback to fetch this global variable during execution,
    we can tunnel new target arrays into the JIT-compiled graph without 
    triggering a massive recompile for every batch run since the shape
    and dtype of the target array remain constant across runs.
    """
    return _current_target

LOSS_FN_REGISTRY = {
    "rnd_full": calculate_mps_wht_loss,
    "rnd_fact": calculate_mps_wht_loss,
    "uniform": calculate_mps_wht_loss,
    "nttn_rnd_full": calculate_ttn_wht_loss,
}

def get_loss_fn(init_method: str, tn: qtn.TensorNetwork = None):
    if init_method == "from_pickle":
        if isinstance(tn, qtn.MatrixProductState):
            return calculate_mps_wht_loss
        else:
            return calculate_ttn_wht_loss
    if init_method not in LOSS_FN_REGISTRY:
        raise ValueError(f"Unknown init method '{init_method}' in physics registry.")
    return LOSS_FN_REGISTRY[init_method]


class NetworkTrainer:
    _cached_optimizer: Optional[qtn.TNOptimizer] = None

    def __init__(self, setup: ExperimentSetup, data_mask: np.ndarray, mask_name: str = "UnknownMask"):
        self.setup = setup
        self.data_mask = data_mask
        self.mask_name = mask_name
        self.n_qubits = setup.config.model.n_qubits
        
        self.history = {
            "mps_snapshots": [],
            "epochs": []
        }

    def _callback(self, tnopt: qtn.TNOptimizer) -> None:
        """Captures intermediate state per epoch for later analysis."""
        if tnopt.nevals % self.setup.config.training.record_every == 0:
            tn_current = tnopt.get_tn_opt()
            self.history["mps_snapshots"].append(tn_current.copy())
            self.history["epochs"].append(tnopt.nevals)

    def train(self) -> Dict[str, Any]:
        global _current_target
        _current_target = self.setup.wht_exact[self.data_mask > 0.0]
        
        tn_init = self.setup.build_initial_network()
        loss_fn_base = get_loss_fn(self.setup.config.init.method, tn_init)
        
        if NetworkTrainer._cached_optimizer is None:
            train_precomputed_ops = precompute_pauli_z_indices(self.n_qubits, self.data_mask)
            target_shape = jax.ShapeDtypeStruct(_current_target.shape, _current_target.dtype)
            
            def _loss(tn):
                src_wht_masked = jax.pure_callback(fetch_target_array_for_jax, target_shape)
                return loss_fn_base(tn, src_wht_masked, train_precomputed_ops)
            
            NetworkTrainer._cached_optimizer = qtn.TNOptimizer(
                tn_init,
                loss_fn=_loss,
                norm_fn=normalize_tn_state,
                optimizer="adam",
                autodiff_backend="jax",
                callback=self._callback,
                jit_fn=True
            )
        else:
            NetworkTrainer._cached_optimizer.reset(tn=tn_init)
            NetworkTrainer._cached_optimizer.callback = self._callback
            
        print(f"Starting network optimization for {self.setup.config.training.epochs} epochs...")
        tn_opt = NetworkTrainer._cached_optimizer.optimize(self.setup.config.training.epochs, self.setup.config.training.tolerance)
        
        return {
            "mps_opt": tn_opt,
            "losses": NetworkTrainer._cached_optimizer.losses,
            "mps_history": self.history["mps_snapshots"],
            "epochs_recorded": self.history["epochs"]
        }
