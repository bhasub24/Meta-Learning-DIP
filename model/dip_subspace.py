import os
import numpy as np
import torch
from torch import nn
from typing import Callable, Dict, List, Optional, Any, Iterable, Sequence, Tuple
import tensorly as tl
from math import ceil
import functorch as ftch
from dataclasses import dataclass
    
def list_norm_layer_params(nn_model: nn.Module) -> List[str]:
    norm_classes = (
        nn.GroupNorm,
        nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d,
        nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d,
        nn.LayerNorm,
    )
    names: List[str] = []
    for mod_name, module in nn_model.named_modules():
        if isinstance(module, norm_classes):
            for p_name, _ in module.named_parameters(recurse=False):
                full = f"{mod_name}.{p_name}" if mod_name else p_name
                names.append(full)
    return names

def get_params_from_nn_module(
    nn_model: nn.Module,
    exclude_norm_layers: bool = True,
    include_bias: bool = False
) -> torch.Tensor:
    norm_param_names = list_norm_layer_params(nn_model) if exclude_norm_layers else []
    parts: List[torch.Tensor] = []
    for name, p in nn_model.named_parameters():
        if name in norm_param_names:
            continue
        if name.endswith(".weight") or (include_bias and name.endswith(".bias")):
            parts.append(p.detach().reshape(-1))
    return torch.cat(parts, dim=-1) if parts else torch.empty(0, device=next(nn_model.parameters()).device)

def create_sampling_sequence(
    burn_in: int,
    num_overall_updates: int,
    num_samples: int,
    sampling_strategy: str = "linear",
    power: float = 0.6,
) -> np.ndarray:
    if sampling_strategy not in ("linear", "random", "power"):
        import warnings
        warnings.warn("sampling strategy not recognised. defaulting to linear")
        sampling_strategy = "linear"

    burn_in = max(1, min(burn_in, num_overall_updates - 1))
    K = max(1, min(num_samples, num_overall_updates - burn_in))

    if sampling_strategy == "linear":
        xs = np.linspace(burn_in, num_overall_updates, K, endpoint=True)
    elif sampling_strategy == "random":
        xs = np.random.randint(burn_in, num_overall_updates + 1, size=K)
    else:
        t = np.linspace(0.0, 1.0, K, endpoint=True)
        xs = burn_in + (num_overall_updates - burn_in) * (t ** power)

    idx = np.floor(xs).astype(int)
    idx = np.clip(idx, 1, num_overall_updates)
    idx = np.unique(idx)
    return idx

def sample_if_scheduled(
    step: int,
    schedule: Iterable[int],
    model: nn.Module,
    store: List[torch.Tensor],
    *,
    exclude_norm_layers: bool = True,
    include_bias: bool = False,
    to_cpu: bool = True,
) -> None:
    if step in schedule:
        vec = get_params_from_nn_module(model, exclude_norm_layers, include_bias)
        store.append(vec.cpu() if to_cpu else vec)


def gramschmidt(
        ortho_bases: torch.Tensor, 
        randn_projs: torch.Tensor
    ):
    
    num_rand_projs = randn_projs.shape[1]
    for i in range(num_rand_projs):
        randn_projs[:, i] -= ( 
                (randn_projs[:, i, None] * ortho_bases).sum(dim=0) * ortho_bases 
            ).sum(dim=-1) 
        randn_projs[:, i] /= torch.norm(randn_projs[:, i], 2)
        ortho_bases = torch.cat( 
                (ortho_bases, randn_projs[:, i, None]), 
                dim=-1
            )
    return ortho_bases

class LinearSubspace(nn.Module):
    def __init__(self, 
        parameters_samples_list: Optional[List[torch.Tensor]] = None,
        use_random_init: bool = True,
        subspace_dim: Optional[int] = None,
        num_random_projs: Optional[int] = None,
        use_approx: bool = False,
        load_ortho_basis_path: Optional[str] = None,
        params_space_retain_ftc: Optional[float] = None,
        device: Optional[Any] = None
        ) -> None:

        super().__init__()
        
        self.device = device or torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

        if parameters_samples_list is not None: 
            self.parameters_samples_list = parameters_samples_list
            self.ortho_basis, self.singular_values = self.extract_ortho_basis_subspace(
                subspace_dim=subspace_dim,
                num_random_projs=num_random_projs,
                use_approx=use_approx, 
            )
        else: 
            self.load_ortho_basis(ortho_basis_path=load_ortho_basis_path)
            self.params_space_retain_ftc = params_space_retain_ftc
            self.is_trimmed = False
            if self.params_space_retain_ftc is not None:
                self.is_trimmed = True
                self._trimming_params_in_subspace()
            self.ortho_basis = self.ortho_basis.to(self.device)
            self.singular_values = self.singular_values.to(self.device)

        self.init_parameters(use_random_init=use_random_init)
        self.num_subspace_params = len(self.parameters_vec)
    
    def _trimming_params_in_subspace(self) -> None:
        lev_score = self.ortho_basis.pow(2).sum(dim=1)
        num_params_to_be_retained = ceil(self.params_space_retain_ftc * self.ortho_basis.shape[0])
        _, indices = torch.topk(lev_score, k=num_params_to_be_retained)
        # (num_params, subspace_dim) -> (num_params_to_be_retained, subspace_dim)
        self.ortho_basis = self.ortho_basis[indices, :]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self.indices = indices.tolist()

    def init_parameters(self, use_random_init: bool = True) -> None:
        init_parameters = torch.zeros(
            self.ortho_basis.shape[-1],
            requires_grad=True,
            device=self.device
        )
        if use_random_init: 
            init_parameters = torch.randn_like(init_parameters, requires_grad=True)
            init_parameters = init_parameters / (init_parameters.pow(2).sum() + 1e-12)
        self.parameters_vec = nn.Parameter(init_parameters)
        
    def save_ortho_basis(self, 
        name: str = 'ortho_basis',
        ortho_basis_path: str = './'
        ) -> None:

        path = ortho_basis_path if ortho_basis_path.endswith('.pt') else ortho_basis_path + name + '.pt'
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({'ortho_basis': self.ortho_basis.cpu(), 'singular_values': self.singular_values.cpu()}, path)

    def load_ortho_basis(self, ortho_basis_path: str) -> None:
        path = ortho_basis_path if ortho_basis_path.endswith('.pt') else ortho_basis_path + '.pt'
        d = torch.load(path, map_location='cpu')
        self.ortho_basis = d['ortho_basis']
        self.singular_values = d['singular_values']

    def extract_ortho_basis_subspace(self,
        subspace_dim: Optional[int] = None,
        num_random_projs: Optional[int] = None,
        return_singular_values: Optional[bool] = True,
        device: Optional[Any] = None,
        use_cpu: bool = True, 
        use_approx: bool = False
        ) -> Tuple[torch.Tensor, torch.Tensor]:

        def _add_random_projs(ortho_bases: torch.Tensor, num_random_projs: int) -> torch.Tensor:
            if num_random_projs is None or num_random_projs <= 0:
                return ortho_bases
            randn_projs = torch.randn((ortho_bases.shape[0], num_random_projs), dtype=ortho_bases.dtype)
            return gramschmidt(ortho_bases=ortho_bases, randn_projs=randn_projs)

        subspace_dim = subspace_dim if subspace_dim is not None else len(self.parameters_samples_list)
        params_mat = torch.moveaxis(torch.stack(self.parameters_samples_list), (0, 1), (1, 0))
        params_mat = params_mat if not use_cpu else params_mat.cpu()

        if not use_approx:
            if use_cpu:
                params_mat = params_mat.cpu()
            U_full, S_full, _ = torch.linalg.svd(params_mat, full_matrices=False)
            ortho_bases = U_full[:, :subspace_dim].contiguous()
            singular_values = S_full[:subspace_dim].contiguous()
        else:
            U_low, S_low, _ = torch.svd_lowrank(params_mat, q=subspace_dim)
            ortho_bases = U_low.contiguous()
            singular_values = S_low.contiguous()

        ortho_bases = _add_random_projs(ortho_bases, num_random_projs)

        if device is None:
            device = self.device

        return (
            ortho_bases.to(device=device),
            singular_values.to(device=device)
        )
    

def build_filtered_row_indices(nn_model: nn.Module, *, exclude_norm_layers: bool = True, include_bias: bool = False):
    norm_param_names = set(list_norm_layer_params(nn_model)) if exclude_norm_layers else set()
    indices = []
    offset = 0
    for name, p in nn_model.named_parameters():
        n = p.numel()
        keep = False
        if name in norm_param_names:
            keep = False
        elif name.endswith(".weight"):
            keep = True
        elif include_bias and name.endswith(".bias"):
            keep = True
        if keep:
            indices.append(torch.arange(offset, offset + n, dtype=torch.long))
        offset += n
    if len(indices) == 0:
        return torch.empty(0, dtype=torch.long)
    return torch.cat(indices, dim=0)

class SubspaceDIPFunctional(nn.Module):
    def __init__(self, net: nn.Module, U: torch.Tensor,
                 *, exclude_norm_layers: bool = True, include_bias: bool = False,
                 device=None, dtype=None):
        super().__init__()
        self.net = net
        self.device = device or next(net.parameters()).device
        self.dtype = dtype or next(net.parameters()).dtype

        self.func_model_with_input, _ = ftch.make_functional(self.net)

        self.theta_pre_full = torch.cat([p.detach().reshape(-1) for p in self.net.parameters()]).to(self.device).to(self.dtype)
        self.full_dim = self.theta_pre_full.numel()

        self.exclude_norm_layers = exclude_norm_layers
        self.include_bias = include_bias
        self.filtered_indices = build_filtered_row_indices(self.net,
                                                           exclude_norm_layers=exclude_norm_layers,
                                                           include_bias=include_bias).to(self.device)
        self.filtered_dim = int(self.filtered_indices.numel())

        self.U = U.to(self.device).to(self.dtype)
        rowsU, r = self.U.shape
        if rowsU == self.full_dim:
            self.is_trimmed = False
        elif rowsU == self.filtered_dim:
            self.is_trimmed = True
        else:
            raise ValueError(f"U rows ({rowsU}) do not match full_dim ({self.full_dim}) "
                             f"or filtered_dim ({self.filtered_dim}). "
                             f"Check your flatten filter flags or how U was built.")
        self.parameters_vec = nn.Parameter(torch.zeros(r, device=self.device, dtype=self.dtype), requires_grad=True)

        self._shapes = [p.shape for p in self.net.parameters()]
        self._nums = [p.numel() for p in self.net.parameters()]
        self._cums = np.cumsum([0] + self._nums)

    def _theta_of_c(self, c: torch.Tensor, slicing_sequence=None) -> torch.Tensor:
        theta = self.theta_pre_full.clone()
        if slicing_sequence is None:
            if self.is_trimmed:
                delta = self.U @ c
                theta[self.filtered_indices] += delta
            else:
                theta = theta + (self.U @ c)
        else:
            cols = torch.as_tensor(slicing_sequence, device=self.device, dtype=torch.long)
            if self.is_trimmed:
                delta = self.U[:, cols] @ c[cols]
                theta[self.filtered_indices] += delta
            else:
                theta = theta + (self.U[:, cols] @ c[cols])
        return theta

    def _unflatten_tuple(self, theta_flat: torch.Tensor):
        parts = []
        for i in range(len(self._nums)):
            start, end = int(self._cums[i]), int(self._cums[i+1])
            parts.append(theta_flat[start:end].view(self._shapes[i]))
        return tuple(parts)

    @torch.no_grad()
    def mirror_into_net_for_logging(self, c: torch.Tensor, slicing_sequence=None):
        theta = self._theta_of_c(c, slicing_sequence=slicing_sequence)
        offset = 0
        for p in self.net.parameters():
            n = p.numel()
            p.copy_(theta[offset:offset+n].view_as(p))
            offset += n

    def forward(self, net_input: torch.Tensor,
                *, parameters_vec: torch.Tensor = None,
                slicing_sequence=None, apply_forward_op: bool = False):
        c = self.parameters_vec if parameters_vec is None else parameters_vec
        theta = self._theta_of_c(c, slicing_sequence=slicing_sequence)
        params_tuple = self._unflatten_tuple(theta)
        out = self.func_model_with_input(params_tuple, net_input)
        return out


@dataclass
class GradIndexSlice:
    param: nn.Parameter
    local_idx: torch.Tensor
    start: int
    end: int

@torch.no_grad()
def prepare_filtered_grad_slices(
    model: nn.Module,
    filtered_row_indices: torch.Tensor
) -> List[GradIndexSlice]:
    device = next(model.parameters()).device
    filtered_row_indices = filtered_row_indices.to(device)


    nums = [p.numel() for _, p in model.named_parameters()]
    cums = [0]
    for n in nums:
        cums.append(cums[-1] + n)


    slices: List[GradIndexSlice] = []
    pos = 0
    for (name, p), off, n in zip(model.named_parameters(), cums[:-1], nums):
        if n == 0:
            continue

        mask = (filtered_row_indices >= off) & (filtered_row_indices < off + n)
        if mask.any():

            local_idx = (filtered_row_indices[mask] - off).to(device=device)
            k = int(local_idx.numel())
            slices.append(GradIndexSlice(param=p, local_idx=local_idx, start=pos, end=pos + k))
            pos += k

    return slices

@torch.no_grad()
def flatten_filtered_grads_by_indices(
    slices: List[GradIndexSlice]
) -> torch.Tensor:
    if not slices:
        return torch.empty(0)

    device = slices[0].param.device
    dtype  = slices[0].param.dtype
    g_flat = torch.empty(slices[-1].end, device=device, dtype=dtype)

    for s in slices:
        p = s.param
        if p.grad is None:
            src = torch.zeros(s.local_idx.numel(), device=p.data.device, dtype=p.data.dtype)
        else:
            src = p.grad.view(-1).index_select(0, s.local_idx)
        g_flat[s.start:s.end].copy_(src)

    return g_flat

@torch.no_grad()
def writeback_filtered_grads_by_indices(
    slices: List[GradIndexSlice],
    g_new: torch.Tensor
) -> None:
    for s in slices:
        p = s.param
        if p.grad is None:
            p.grad = torch.zeros_like(p.data)
        p.grad.view(-1).index_copy_(0, s.local_idx, g_new[s.start:s.end])

@dataclass
class GreedyConfig:
    tau_small: float = 0.1
    tau_large: float = 0.5
    tau_min: float = 0.05
    tau_max: float = 0.8
    eps_norm: float = 1e-12
    normalize_for_eval: bool = True
    fairness_rescale_step: bool = True
    epsilon_greedy: float = 0.0
    perp_tol_ratio: float = 1e-3

class SoftSubspaceGreedy:
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        U: torch.Tensor,
        all_params: Sequence[torch.nn.Parameter],
        slices: List[slice],
        flatten_fn: Callable[[List[slice]], torch.Tensor],
        writeback_fn: Callable[[List[slice], torch.Tensor], None],
        cfg: GreedyConfig = GreedyConfig(),
        device: Optional[torch.device] = None,
        ) -> None:

        self.model = model
        self.opt = optimizer
        self.U = U
        self.all_params = list(all_params)
        self.slices = slices
        self.flatten = flatten_fn
        self.writeback = writeback_fn
        self.cfg = cfg
        self.device = device or U.device

        with torch.no_grad():
            UtU = (U.T @ U).detach()
            ortho_err = (UtU - torch.eye(UtU.shape[0], device=UtU.device)).abs().max().item()
            if ortho_err > 1e-3:
                q, _ = torch.linalg.qr(U, mode='reduced')
                self.U = q

    def step(
        self,
        noisy_loss_fn: Callable[[], torch.Tensor],
        proxy_loss_fn: Callable[[], torch.Tensor],
        ) -> Dict[str, float]:
        cfg = self.cfg

        self.model.zero_grad(set_to_none=True)
        loss_noisy = noisy_loss_fn()
        loss_noisy.backward()

        g_flat = self.flatten(self.slices).to(self.device)
        g_norm = g_flat.norm(p=2).clamp_min(cfg.eps_norm)

        grads_backup: List[Optional[torch.Tensor]] = []
        with torch.no_grad():
            for p in self.all_params:
                grads_backup.append(None if p.grad is None else p.grad.detach().clone())

        U = self.U.to(self.device)
        g_par = U @ (U.T @ g_flat)
        g_perp = g_flat - g_par

        gperp_norm = g_perp.norm(p=2)
        perp_small = gperp_norm <= cfg.perp_tol_ratio * g_norm
        self.model.zero_grad(set_to_none=True)
        loss_proxy = proxy_loss_fn()
        loss_proxy.backward()
        p_flat = self.flatten(self.slices).to(self.device)

        with torch.no_grad():
            for p, gb in zip(self.all_params, grads_backup):
                if gb is None:
                    p.grad = None
                else:
                    if p.grad is None:
                        p.grad = gb.clone()
                    else:
                        p.grad.copy_(gb)
        
        tau_a, tau_b = tau_b, tau_a


        da = g_par + tau_a * g_perp
        db = g_par + tau_b * g_perp

        def _unit(v: torch.Tensor) -> torch.Tensor:
            return v / v.norm(p=2).clamp_min(cfg.eps_norm)

        sa = _unit(da) if cfg.normalize_for_eval else da
        sb = _unit(db) if cfg.normalize_for_eval else db

        dR_a = -(p_flat * sa).sum().item()
        dR_b = -(p_flat * sb).sum().item()

        score_perp = -(p_flat * (_unit(g_perp) if cfg.normalize_for_eval else g_perp)).sum().item()

        if perp_small:
            chosen_tau = tau_a
            chosen = da
            reason = 'perp_tiny_default_small_tau'
        else:
            if dR_b > dR_a:
                chosen_tau, chosen = tau_b, db
            else:
                chosen_tau, chosen = tau_a, da
            reason = 'first_order'

        if cfg.epsilon_greedy > 0.0 and torch.rand(()) < cfg.epsilon_greedy:
            if chosen_tau == tau_a:
                chosen_tau, chosen = tau_b, db
            else:
                chosen_tau, chosen = tau_a, da
                reason = 'epsilon_greedy_flip'

        if cfg.fairness_rescale_step:
            chosen = chosen * (g_norm / chosen.norm(p=2).clamp_min(cfg.eps_norm))

        self.writeback(self.slices, chosen.detach())
        self.opt.step()

        cos_par = torch.cosine_similarity(p_flat, g_par, dim=0).item() if g_par.norm() > 0 else 0.0
        cos_perp = torch.cosine_similarity(p_flat, g_perp, dim=0).item() if g_perp.norm() > 0 else 0.0
        frac_par = (g_par.norm(p=2) / g_norm).item()

        return {
        'loss_noisy': float(loss_noisy.detach().cpu()),
        'loss_proxy': float(loss_proxy.detach().cpu()),
        'g_norm': float(g_norm.cpu()),
        'gperp_norm': float(gperp_norm.cpu()),
        'frac_energy_parallel': frac_par,
        'dR_a': dR_a,
        'dR_b': dR_b,
        'score_perp': score_perp,
        'cos(p,g_par)': cos_par,
        'cos(p,g_perp)': cos_perp,
        'chosen_tau': float(chosen_tau),
        'reason': reason,
        }