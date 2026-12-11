from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.utils.parametrize as parametrize


METHOD_VERSION = "gradspace-v2.0"


@dataclass(frozen=True)
class LayerPlan:
    name: str
    shape: tuple[int, int]
    requested_rank: int
    local_rank: int
    side: str
    full_elements: int
    coordinate_elements: int
    basis_elements: int

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class MatrixBasis:
    side: str
    matrix: torch.Tensor
    rank: int
    retained_energy: float
    eigenvalues: torch.Tensor


class ParameterRegistry:
    def __init__(self) -> None:
        self._names: dict[int, str] = {}

    def bind(self, named_parameters: Iterable[tuple[str, torch.nn.Parameter]]) -> None:
        for name, parameter in named_parameters:
            self._names[id(parameter)] = name

    def name_of(self, parameter: torch.nn.Parameter) -> str:
        return self._names.get(id(parameter), f"parameter_{id(parameter)}")


@dataclass
class SubspaceAudit:
    method_version: str = METHOD_VERSION
    rounds: list[dict[str, object]] = field(default_factory=list)

    def begin_round(self) -> int:
        round_index = len(self.rounds)
        self.rounds.append({"round_index": round_index, "layers": []})
        return round_index

    def record_basis(
        self,
        name: str,
        parameter: torch.Tensor,
        basis: MatrixBasis,
        coordinate_elements: int,
    ) -> None:
        if not self.rounds:
            self.begin_round()
        self.rounds[-1]["layers"].append(
            {
                "name": name,
                "shape": list(parameter.shape),
                "side": basis.side,
                "effective_rank": basis.rank,
                "retained_energy": basis.retained_energy,
                "coordinate_elements": int(coordinate_elements),
                "basis_elements": int(basis.matrix.numel()),
                "optimizer_state_elements": int(2 * coordinate_elements),
            }
        )

    def to_dict(self) -> dict[str, object]:
        return {"method_version": self.method_version, "rounds": self.rounds}


def layer_plan(name: str, shape: Sequence[int], requested_rank: int) -> LayerPlan | None:
    if requested_rank <= 0:
        raise ValueError("requested_rank must be positive")
    if len(shape) != 2:
        return None
    m, n = int(shape[0]), int(shape[1])
    local_rank = min(requested_rank, m, n)
    if local_rank <= 0 or local_rank * (m + n) >= m * n:
        return None
    side = "left" if m >= n else "right"
    coordinate_elements = local_rank * n if side == "left" else m * local_rank
    basis_elements = m * local_rank if side == "left" else n * local_rank
    return LayerPlan(
        name=name,
        shape=(m, n),
        requested_rank=requested_rank,
        local_rank=local_rank,
        side=side,
        full_elements=m * n,
        coordinate_elements=coordinate_elements,
        basis_elements=basis_elements,
    )


def build_one_sided_basis(
    gradients: Sequence[torch.Tensor],
    requested_rank: int,
    relative_tolerance: float = 1e-7,
) -> MatrixBasis:
    if requested_rank <= 0:
        raise ValueError("requested_rank must be positive")
    if not gradients:
        raise ValueError("at least one gradient is required")
    shape = gradients[0].shape
    if len(shape) != 2 or any(tuple(g.shape) != tuple(shape) for g in gradients):
        raise ValueError("all gradients must share one two-dimensional shape")
    if any(not torch.isfinite(g).all() for g in gradients):
        raise ValueError("gradients contain non-finite values")

    m, n = shape
    side = "left" if m >= n else "right"
    moment = torch.zeros(
        (m, m) if side == "left" else (n, n),
        dtype=gradients[0].dtype,
        device=gradients[0].device,
    )
    for gradient in gradients:
        moment.add_(gradient @ gradient.T if side == "left" else gradient.T @ gradient)
    moment.div_(len(gradients))
    moment = (moment + moment.T) * 0.5

    eigenvalues, eigenvectors = torch.linalg.eigh(moment)
    order = torch.argsort(eigenvalues, descending=True)
    eigenvalues = torch.clamp(eigenvalues[order], min=0)
    eigenvectors = eigenvectors[:, order]
    largest = float(eigenvalues[0]) if eigenvalues.numel() else 0.0
    if largest <= 0.0:
        raise ValueError("gradient moment has zero numerical rank")
    effective = int(torch.count_nonzero(eigenvalues > largest * relative_tolerance))
    rank = min(requested_rank, effective, eigenvectors.shape[1])
    if rank <= 0:
        raise ValueError("gradient moment has zero numerical rank")
    retained = float(eigenvalues[:rank].sum() / eigenvalues.sum().clamp_min(1e-30))
    return MatrixBasis(
        side=side,
        matrix=eigenvectors[:, :rank].contiguous(),
        rank=rank,
        retained_energy=retained,
        eigenvalues=eigenvalues,
    )


def compress_matrix(value: torch.Tensor, basis: MatrixBasis) -> torch.Tensor:
    if value.ndim != 2:
        raise ValueError("only two-dimensional matrices can be compressed")
    return basis.matrix.T @ value if basis.side == "left" else value @ basis.matrix


def lift_matrix(value: torch.Tensor, basis: MatrixBasis) -> torch.Tensor:
    if value.ndim != 2:
        raise ValueError("only two-dimensional coordinates can be lifted")
    return basis.matrix @ value if basis.side == "left" else value @ basis.matrix.T


class ReducedCoordinateAdam(torch.optim.Optimizer):
    def __init__(
        self,
        params,
        lr: float = 5e-4,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        rank: int = 8,
        basis_batches: int = 4,
        audit: SubspaceAudit | None = None,
        registry: ParameterRegistry | None = None,
    ) -> None:
        if lr <= 0:
            raise ValueError("lr must be positive")
        if eps <= 0:
            raise ValueError("eps must be positive")
        if rank <= 0 or basis_batches <= 0:
            raise ValueError("rank and basis_batches must be positive")
        if not 0 <= betas[0] < 1 or not 0 <= betas[1] < 1:
            raise ValueError("betas must be in [0, 1)")
        super().__init__(params, {"lr": lr, "betas": betas, "eps": eps})
        self.rank = rank
        self.basis_batches = basis_batches
        self.audit = audit if audit is not None else SubspaceAudit()
        self.registry = registry if registry is not None else ParameterRegistry()
        self.audit.begin_round()

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                gradient = parameter.grad.detach()
                name = self.registry.name_of(parameter)
                if gradient.is_sparse:
                    raise ValueError(f"{name} has a sparse gradient, which is unsupported")
                if gradient.ndim != 2:
                    raise ValueError(f"{name} is not a two-dimensional adapted weight")
                if not torch.isfinite(gradient).all():
                    raise ValueError(f"{name} has a non-finite gradient")

                state = self.state[parameter]
                if "basis" not in state:
                    pending = state.setdefault("pending_gradients", [])
                    pending.append(gradient.clone())
                    if len(pending) < self.basis_batches:
                        continue
                    basis = build_one_sided_basis(pending, self.rank)
                    reduced = sum(compress_matrix(item, basis) for item in pending) / len(pending)
                    state.pop("pending_gradients")
                    state["basis"] = basis
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(reduced)
                    state["exp_avg_sq"] = torch.zeros_like(reduced)
                    self.audit.record_basis(name, parameter, basis, reduced.numel())
                else:
                    basis = state["basis"]
                    reduced = compress_matrix(gradient, basis)

                state["step"] += 1
                state["exp_avg"].mul_(beta1).add_(reduced, alpha=1 - beta1)
                state["exp_avg_sq"].mul_(beta2).addcmul_(
                    reduced, reduced, value=1 - beta2
                )
                bias_correction1 = 1 - beta1 ** state["step"]
                bias_correction2_sqrt = (1 - beta2 ** state["step"]) ** 0.5
                denominator = state["exp_avg_sq"].sqrt().div_(bias_correction2_sqrt)
                denominator.add_(group["eps"])
                reduced_update = state["exp_avg"] / denominator
                parameter.add_(
                    lift_matrix(reduced_update, basis),
                    alpha=-group["lr"] / bias_correction1,
                )
        return loss


class OneSidedPEA(nn.Module):
    def __init__(self, base: torch.Tensor, basis: MatrixBasis) -> None:
        super().__init__()
        if base.ndim != 2:
            raise ValueError("PEA can only parameterize two-dimensional weights")
        self.side = basis.side
        self.rank = basis.rank
        self.retained_energy = basis.retained_energy
        self.register_buffer("base", base.detach().clone())
        self.register_buffer("basis", basis.matrix.detach().clone())
        coordinate_shape = (
            (basis.rank, base.shape[1])
            if basis.side == "left"
            else (base.shape[0], basis.rank)
        )
        self.coordinates = nn.Parameter(
            torch.zeros(coordinate_shape, dtype=base.dtype, device=base.device)
        )

    def forward(self, original: torch.Tensor) -> torch.Tensor:
        del original
        update = (
            self.basis @ self.coordinates
            if self.side == "left"
            else self.coordinates @ self.basis.T
        )
        return self.base + update


def _module_and_parameter(model: nn.Module, full_name: str) -> tuple[nn.Module, str]:
    parts = full_name.split(".")
    module = model
    for part in parts[:-1]:
        module = getattr(module, part)
    return module, parts[-1]


def eligible_layer_plans(model: nn.Module, requested_rank: int) -> dict[str, LayerPlan]:
    plans: dict[str, LayerPlan] = {}
    for name, parameter in model.named_parameters():
        plan = layer_plan(name, parameter.shape, requested_rank)
        if plan is not None:
            plans[name] = plan
    return plans


def install_pea_from_bases(
    model: nn.Module,
    bases: dict[str, MatrixBasis],
    *,
    audit: SubspaceAudit | None = None,
) -> nn.Module:
    if not bases:
        raise ValueError("no PEA bases were provided")
    named_parameters = dict(model.named_parameters())
    missing = sorted(set(bases) - set(named_parameters))
    if missing:
        raise ValueError(f"PEA basis names not found in model: {missing}")

    for parameter in model.parameters():
        parameter.requires_grad = False
    local_audit = audit if audit is not None else SubspaceAudit()
    local_audit.begin_round()

    for name, basis in bases.items():
        parameter = named_parameters[name]
        module, parameter_name = _module_and_parameter(model, name)
        adapter = OneSidedPEA(parameter.detach(), basis).to(parameter.device)
        parametrize.register_parametrization(module, parameter_name, adapter)
        getattr(module.parametrizations, parameter_name).original.requires_grad = False
        local_audit.record_basis(
            name,
            parameter,
            basis,
            adapter.coordinates.numel(),
        )
    return model


def compute_network_bases(
    model: nn.Module,
    batch_theta: torch.Tensor,
    batch_x: torch.Tensor,
    *,
    requested_rank: int,
    basis_batches: int,
) -> dict[str, MatrixBasis]:
    if basis_batches <= 0:
        raise ValueError("basis_batches must be positive")
    if batch_theta.shape[0] < basis_batches or batch_x.shape[0] != batch_theta.shape[0]:
        raise ValueError("basis batches require at least one aligned row per batch")
    plans = eligible_layer_plans(model, requested_rank)
    if not plans:
        raise ValueError("model has no storage-efficient two-dimensional weight layers")

    for name, parameter in model.named_parameters():
        parameter.requires_grad = name in plans
    snapshots: dict[str, list[torch.Tensor]] = {name: [] for name in plans}
    indices = torch.tensor_split(
        torch.arange(batch_theta.shape[0], device=batch_theta.device), basis_batches
    )
    named_parameters = dict(model.named_parameters())
    for index in indices:
        model.zero_grad(set_to_none=True)
        theta_part = batch_theta[index].to(batch_theta.device)
        x_part = batch_x[index].to(batch_x.device)
        loss = -model.log_prob(theta_part, context=x_part).mean()
        loss.backward()
        for name in plans:
            gradient = named_parameters[name].grad
            if gradient is None:
                raise ValueError(f"eligible layer {name} received no gradient")
            snapshots[name].append(gradient.detach().clone())
    model.zero_grad(set_to_none=True)
    return {
        name: build_one_sided_basis(items, plans[name].local_rank)
        for name, items in snapshots.items()
    }


def install_pea_adapters(
    model: nn.Module,
    batch_theta: torch.Tensor,
    batch_x: torch.Tensor,
    *,
    rank: int,
    basis_batches: int,
    audit: SubspaceAudit | None = None,
) -> nn.Module:
    bases = compute_network_bases(
        model,
        batch_theta,
        batch_x,
        requested_rank=rank,
        basis_batches=basis_batches,
    )
    return install_pea_from_bases(model, bases, audit=audit)
