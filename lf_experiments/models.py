"""Deterministic wrappers around the unchanged local ABM simulators.

Legacy simulators use NumPy's process-global RNG. These wrappers restore that
state even on failure; simulations are intentionally run serially, not in
threads. Independent observation noise uses a separate Generator stream.
"""
from pathlib import Path
import hashlib
import importlib
import importlib.util
import sys

import numpy as np


def activate_project(project_root: Path):
    """Expose the local sbi4abm1 package under its legacy sbi4abm name."""
    package_dir = Path(project_root).resolve() / 'sbi4abm1'
    init = package_dir / '__init__.py'
    if not init.is_file():
        raise FileNotFoundError(f'Legacy package missing: {init}')
    loaded = sys.modules.get('sbi4abm')
    if loaded is not None and Path(loaded.__file__).resolve() == init:
        return loaded
    for name in list(sys.modules):
        if name == 'sbi4abm' or name.startswith('sbi4abm.'):
            del sys.modules[name]
    spec = importlib.util.spec_from_file_location('sbi4abm', init,
                                               submodule_search_locations=[str(package_dir)])
    package = importlib.util.module_from_spec(spec)
    sys.modules['sbi4abm'] = package
    spec.loader.exec_module(package)
    return package


class Simulator:
    observation_times = np.array([0, 5, 10, 15, 20, 25])

    def __init__(self, model: str, setting: str, project_root: Path):
        if model not in ('fw', 'hopfield'):
            raise ValueError(f'Unknown model: {model}')
        if setting not in ('source', 'shift', 'control'):
            raise ValueError(f'Unknown setting: {setting}')
        activate_project(project_root)
        self.model, self.setting = model, setting
        self.calls = 0
        self.initial_state = None
        self.initial_state_hash = None
        self.raw_initial_state_hash = None
        self.initial_state_preprocessing = None
        if model == 'fw':
            cls = importlib.import_module('sbi4abm.models.FrankeWesterhoff').Model
            self._model = cls(flavour='wp')
            # Transfer into the published WP task; control keeps source regime.
            self.beta = 1. if setting == 'shift' else .8
            self._model.beta = self.beta
        else:
            cls = importlib.import_module('sbi4abm.models.Hopfield').Model
            self.initial_state_path = Path(project_root) / 'sbi4abm1/data/Hopfield/small_graph_correct.npy'
            raw_initial = np.load(self.initial_state_path, allow_pickle=False)[0].copy()
            if raw_initial.shape != (50, 52):
                raise ValueError('Hopfield initial state must have shape (50,52)')
            self.raw_initial_state_hash = hashlib.sha256(raw_initial.tobytes()).hexdigest()
            self.initial_state = raw_initial.astype(float)
            weights = self.initial_state[:, :50]
            self.initial_state[:, :50] = .5 * (weights + weights.T)
            np.fill_diagonal(self.initial_state[:, :50], 0.)
            # Legacy model exposes observations as float32; use those exact
            # same initial values in its internal recurrence as well.
            self.initial_state = self.initial_state.astype(np.float32)
            self.initial_state_preprocessing = 'symmetrize_weights_and_zero_diagonal'
            self.initial_state_hash = hashlib.sha256(self.initial_state.tobytes()).hexdigest()
            self._model = cls(N=50, K=2, initial_state=self.initial_state)
            self.tau = .05 if setting == 'shift' else .02

    def simulate(self, theta, seed: int):
        theta = np.asarray(theta, dtype=float)
        if theta.shape != (3,) or not np.isfinite(theta).all() or np.any((theta < 0) | (theta > 1)):
            raise ValueError('theta must be a finite three-vector in [0,1]')
        seed = int(seed)
        if seed < 0 or seed > 2 ** 32 - 1:
            raise ValueError('seed must be uint32')
        state = np.random.get_state()
        self.calls += 1
        try:
            np.random.seed(seed)
            if self.model == 'fw':
                # Scaling to physical units happens inside legacy WP simulate.
                raw = np.asarray(self._model.simulate(theta, T=100, seed=seed), dtype=float)[:, None]
                if raw.shape != (98, 1):
                    raise ValueError(f'Unexpected FW observation shape: {raw.shape}')
            else:
                physical = theta * np.array([5., 1., 1.])
                latent = self._model.simulate(physical, T=25, seed=seed).numpy()
                raw = latent[self.observation_times].astype(float, copy=True)
                rows, cols = np.triu_indices(50, k=1)
                noise_rng = np.random.default_rng(np.random.SeedSequence([seed, 19073]))
                noise = noise_rng.normal(size=(5, len(rows))) * self.tau
                noisy_weights = np.clip(raw[1:, rows, cols] + noise, -1., 1.)
                raw[1:, rows, cols] = noisy_weights
                raw[1:, cols, rows] = noisy_weights
                idx = np.arange(50)
                raw[:, idx, idx] = 0.
            if not np.isfinite(raw).all():
                raise FloatingPointError(f'{self.model} simulation produced nonfinite observations')
            return raw
        finally:
            np.random.set_state(state)

    def encode(self, x):
        """Fixed observation transform, including optional leading batch dims."""
        x = np.asarray(x, dtype=float)
        expected = (98, 1) if self.model == 'fw' else (6, 50, 52)
        if x.shape[-len(expected):] != expected or not np.isfinite(x).all():
            raise ValueError(f'Observations must end in shape {expected} and be finite')
        if self.model == 'fw':
            return (100 * x).astype(np.float32)
        encoded = x.copy()
        encoded[..., :50] = (encoded[..., :50] + 1.) / 2.
        idx = np.arange(50)
        encoded[..., idx, idx] = 0.
        return encoded.astype(np.float32)
