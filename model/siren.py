import math, torch
import torch.nn as nn
from collections import OrderedDict
import torch
import torch.nn as nn
import torchvision
import sys
from PIL import Image
import PIL
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
import os, re, math, hashlib
from typing import Optional, Dict, List, Tuple


def crop_image(img, d=32):
    new_size = (img.size[0] - img.size[0] % d, 
                img.size[1] - img.size[1] % d)

    bbox = [
            int((img.size[0] - new_size[0])/2), 
            int((img.size[1] - new_size[1])/2),
            int((img.size[0] + new_size[0])/2),
            int((img.size[1] + new_size[1])/2),
    ]

    img_cropped = img.crop(bbox)
    return img_cropped

def pil_to_np(img_PIL):
    ar = np.array(img_PIL)

    if len(ar.shape) == 3:
        ar = ar.transpose(2,0,1)
    else:
        ar = ar[None, ...]

    return ar.astype(np.float32) / 255.

def get_noisy_image(img_np, sigma=25/255., clip=True):
    img_scaled = img_np * 255.0
    poisson_noise = np.random.poisson(img_scaled).astype(np.float32) / 255.0

    gaussian_noise = np.random.normal(0, sigma, img_np.shape).astype(np.float32)
    noisy_np = poisson_noise + gaussian_noise
    if clip:
        noisy_np = np.clip(noisy_np, 0, 1)

    if noisy_np.shape[0] == 1:
        noisy_np_pil = Image.fromarray((noisy_np[0] * 255).astype(np.uint8))
    else:
        noisy_np_pil = Image.fromarray((noisy_np.transpose(1, 2, 0) * 255).astype(np.uint8))

    return noisy_np_pil, noisy_np

def get_image_grid(images_np, nrow=8):
    images_torch = [torch.from_numpy(x) for x in images_np]
    torch_grid = torchvision.utils.make_grid(images_torch, nrow)
    
    return torch_grid.numpy()

def plot_image_grid(images_np, nrow =8, factor=1, interpolation='lanczos', titles=None):
    n_channels = max(x.shape[0] for x in images_np)
    
    images_np = [x if (x.shape[0] == n_channels) else np.concatenate([x, x, x], axis=0) for x in images_np]

    grid = get_image_grid(images_np, nrow)
    
    n_imgs = len(images_np)
    ncols = min(nrow, n_imgs)
    nrows = int(np.ceil(n_imgs / ncols))
    plt.figure(figsize=(factor * ncols, factor * nrows))

    if n_channels == 1:
        plt.imshow(grid[0], cmap="hot", interpolation=interpolation)
    else:
        plt.imshow(grid.transpose(1, 2, 0), interpolation=interpolation)
    plt.axis("off")

    if titles is not None:
        cell_w = grid.shape[2] / ncols
        cell_h = grid.shape[1] / nrows
        for idx, title in enumerate(titles):
            row = idx // ncols
            col = idx % ncols
            x = col * cell_w + cell_w / 2
            y = row * cell_h + 20
            plt.text(x, y, title, ha='center', va='top', fontsize=12, color="white",
                     bbox=dict(facecolor='black', alpha=0.5, pad=2))

    plt.show()
    return grid

def get_params(net): return list(net.parameters())

def optimize(optimizer_name, params, closure, lr, num_iter):
    if optimizer_name.lower() == 'adam':
        opt = torch.optim.Adam(params, lr=lr)
        for _ in range(num_iter):
            loss = closure()
            opt.step()
            opt.zero_grad(set_to_none=True)
    elif optimizer_name.upper() == 'LBFGS':
        opt = torch.optim.LBFGS(params, lr=lr, max_iter=num_iter, history_size=50, line_search_fn='strong_wolfe')
        def lbfgs_closure():
            opt.zero_grad(set_to_none=True)
            return closure()
        opt.step(lbfgs_closure)
    else:
        raise ValueError("OPTIMIZER must be 'adam' or 'LBFGS'")

def psnr_np(x, y, maxval=1.0):
    mse = np.mean((x - y) ** 2, dtype=np.float64)
    return float('inf') if mse <= 1e-20 else (20*np.log10(maxval) - 10*np.log10(mse))


def _strip_trailing_index(qname: str) -> str:
    return re.sub(r"\.\d+$", "", qname)

def _filename_from_last_unet(qname: str) -> str:
    flat = qname.replace(".", "_")
    i = flat.rfind("unet_")
    if i >= 0:
        return flat[i:]
    base = _strip_trailing_index(qname)
    return base.split(".")[-1].replace(".", "_")

def _find_conv2d_modules(model: nn.Module, name_regex: Optional[str] = None
) -> List[Tuple[str, nn.Module]]:
    out = []
    pat = re.compile(name_regex) if name_regex else None
    for qname, m in model.named_modules():
        if isinstance(m, (nn.Conv2d, LowRankDeltaConv2d)):
            base = _strip_trailing_index(qname)
            if (pat is None) or (pat.search(base) is not None):
                out.append((base, m))
    return out

class SVDTextLogger:
    def __init__(
        self,
        model: nn.Module,
        save_dir: str = "svd_txt",
        name_regex: Optional[str] = r"conv",
        log_every: int = 100,
        full_matrices: bool = False,
        float_fmt: str = "{:.6g}",
        write_header: bool = True,
    ):
        self.model = model
        self.save_dir = save_dir
        self.log_every = int(log_every)
        self.full_matrices = full_matrices
        self.float_fmt = float_fmt
        self.write_header = write_header

        os.makedirs(self.save_dir, exist_ok=True)

        self.layers: List[Tuple[str, nn.Conv2d]] = _find_conv2d_modules(model, name_regex=name_regex)
        self.init_w: Dict[str, torch.Tensor] = {}
        self.files: Dict[str, str] = {}

        for base_qname, m in self.layers:
            if isinstance(m, LowRankDeltaConv2d):
                self.init_w[base_qname] = m.base.weight.detach().cpu().clone()
            else:
                self.init_w[base_qname] = m.weight.detach().cpu().clone()

            fname = _filename_from_last_unet(base_qname)
            path = os.path.join(self.save_dir, f"{fname}.txt")
            self.files[base_qname] = path

            if self.write_header and (not os.path.exists(path)):
                with open(path, "w", encoding="utf-8") as f:
                    f.write("# step, s1, s2, ..., sM (full spectrum of dW vs init)\n")

        print(f"[SVDTextLogger] tracking {len(self.layers)} conv layers:")
        for base_qname, _ in self.layers:
            print("  ->", _filename_from_last_unet(base_qname))

        self._step = 0

    @torch.no_grad()
    def log_if_due(self, step: Optional[int] = None):
        if step is not None:
            self._step = step
        else:
            self._step += 1
        if self._step % self.log_every != 0:
            return

        for base_qname, m in self.layers:
            if isinstance(m, LowRankDeltaConv2d):
                deltaW = torch.einsum('oq,qcij->ocij', m.B, m.A) * (m.alpha / float(m.rank))
                W_eff = m.base.weight.detach() + deltaW
                W0    = self.init_w[base_qname]
                dW_cpu = (W_eff.detach().cpu() - W0)
                A = dW_cpu.reshape(dW_cpu.size(0), -1)
            else:
                W_cpu  = m.weight.detach().cpu()
                dW_cpu = W_cpu - self.init_w[base_qname]
                A = dW_cpu.reshape(dW_cpu.size(0), -1)

            S = torch.linalg.svdvals(A)

            with open(self.files[base_qname], "a", encoding="utf-8") as f:
                svals = ", ".join(self.float_fmt.format(float(x)) for x in S)
                f.write(f"{int(self._step)}, {svals}\n")

def get_fbc_fig(all_norms,num_iter,ylim=1,save_path='',img_name=''):
    fig, ax = plt.subplots(figsize=(7,6))
    ax.set_xlim(0,num_iter)
    ax.set_ylim(0, ylim)

    norms=np.array(all_norms)

    label_list = ['Frequency band (1,lowest)','Frequency band (2)','Frequency band (3)','Frequency band (4)','Frequency band (5, highest)']

    plt.xlabel("Optimization Iteration")
    plt.ylabel("FBC ($\\bar{H}$)")
    plt.title('FBC (%s)'%img_name)

    color_list = ['#331900', '#994C00', '#CC6600',  '#FF8000', '#FF9933']
    rate = 1
    for i in range(norms.shape[1]):
        plt.plot(range(0,num_iter,rate), norms[:num_iter:rate,i], linewidth=4, color=color_list[i], label=label_list[i]) 

    plt.legend(loc=4,)
    plt.grid()
    # plt.savefig(save_path)
    plt.show()
    plt.close()


class Sine(nn.Module):
    def __init__(self, w0: float = 30.0):
        super().__init__()
        self.w0 = w0
    def forward(self, x):
        return torch.sin(self.w0 * x)

def sine_init_with_w0(m: nn.Module, w0_hidden: float):
    if isinstance(m, nn.Linear) and m.weight is not None:
        n = m.weight.size(-1)
        bound = math.sqrt(6.0 / n) / float(w0_hidden)
        nn.init.uniform_(m.weight, -bound, bound)

def first_layer_sine_init(m: nn.Module):
    if isinstance(m, nn.Linear) and m.weight is not None:
        n = m.weight.size(-1)
        nn.init.uniform_(m.weight, -1.0 / n, 1.0 / n)

def init_weights_normal(lin: nn.Linear):
    nn.init.kaiming_normal_(lin.weight, a=0.0, nonlinearity='relu', mode='fan_in')
def init_weights_xavier(lin: nn.Linear):
    nn.init.xavier_normal_(lin.weight)
def init_weights_selu(lin: nn.Linear):
    n = lin.in_features
    nn.init.normal_(lin.weight, std=1.0 / math.sqrt(n))
def init_weights_elu(lin: nn.Linear):
    n = lin.in_features
    nn.init.normal_(lin.weight, std=math.sqrt(1.5505188080679277) / math.sqrt(n))

class FCBlock(nn.Module):
    def __init__(self, in_features, out_features, num_hidden_layers, hidden_features,
                 outermost_linear=False, nonlinearity='relu', weight_init=None,
                 w0_first: float = 30.0, w0_hidden: float = 30.0):
        super().__init__()
        self.outermost_linear = outermost_linear
        self.nonlinearity = nonlinearity
        self.w0_first, self.w0_hidden = w0_first, w0_hidden

        nl_table = {
            'relu':     (lambda: nn.ReLU(inplace=True),  init_weights_normal, None),
            'sigmoid':  (lambda: nn.Sigmoid(),           init_weights_xavier, None),
            'tanh':     (lambda: nn.Tanh(),              init_weights_xavier, None),
            'selu':     (lambda: nn.SELU(inplace=True),  init_weights_selu,   None),
            'softplus': (lambda: nn.Softplus(),          init_weights_normal, None),
            'elu':      (lambda: nn.ELU(inplace=True),   init_weights_elu,    None),
            'sine':     (lambda: Sine(self.w0_hidden),   lambda lin: sine_init_with_w0(lin, self.w0_hidden),
                         first_layer_sine_init),
        }
        if nonlinearity not in nl_table:
            raise ValueError(f"Unknown nonlinearity '{nonlinearity}'")
        act_factory, default_init, first_layer_init = nl_table[nonlinearity]
        if weight_init is None:
            weight_init = default_init

        self.layers = nn.ModuleList()
        self.acts   = nn.ModuleList()
        self.layers.append(nn.Linear(in_features, hidden_features))
        self.acts.append(Sine(self.w0_first) if nonlinearity == 'sine' else act_factory())
        for _ in range(num_hidden_layers):
            self.layers.append(nn.Linear(hidden_features, hidden_features))
            self.acts.append(act_factory())
        self.final = nn.Linear(hidden_features, out_features)
        self.final_act = None if outermost_linear else act_factory()

        if nonlinearity == 'sine':
            self.layers[0].apply(first_layer_init)
            for lin in self.layers[1:]:
                lin.apply(lambda m: sine_init_with_w0(m, self.w0_hidden))
            self.final.apply(lambda m: sine_init_with_w0(m, self.w0_hidden))
        else:
            for lin in list(self.layers) + [self.final]:
                weight_init(lin)

    def forward(self, coords):
        x = coords
        for lin, act in zip(self.layers, self.acts):
            x = act(lin(x))
        x = self.final(x)
        if self.final_act is not None:
            x = self.final_act(x)
        return x

    def forward_with_activations(self, coords, retain_grad: bool = False):
        acts = OrderedDict()
        x = coords.clone().detach().requires_grad_(True)
        acts['input'] = x
        for i, (lin, act) in enumerate(zip(self.layers, self.acts)):
            h = lin(x); acts[f'Linear_{i}'] = h
            x = act(h); acts[f'{act.__class__.__name__}_{i}'] = x
            if retain_grad: x.retain_grad()
        h = self.final(x); acts['Linear_final'] = h
        if self.final_act is not None:
            x = self.final_act(h); acts[f'{self.final_act.__class__.__name__}_final'] = x
        else:
            x = h
        acts['output'] = x
        return acts


class FourierFeatures(nn.Module):
    def __init__(self, in_features, sidelength=None, fn_samples=None, use_nyquist=True, num_frequencies=None):
        super().__init__()
        self.in_features = in_features
        if num_frequencies is not None:
            self.num_frequencies = int(num_frequencies)
        else:
            if self.in_features == 3:
                self.num_frequencies = 10
            elif self.in_features == 2:
                assert sidelength is not None
                if isinstance(sidelength, int):
                    sidelength = (sidelength, sidelength)
                self.num_frequencies = 4
                if use_nyquist:
                    self.num_frequencies = self.get_num_frequencies_nyquist(min(sidelength[0], sidelength[1]))
            elif self.in_features == 1:
                assert fn_samples is not None
                self.num_frequencies = 4
                if use_nyquist:
                    self.num_frequencies = self.get_num_frequencies_nyquist(fn_samples)
            else:
                raise ValueError("in_features must be 1, 2, or 3")
        self.out_dim = in_features + 2 * in_features * self.num_frequencies

    def get_num_frequencies_nyquist(self, samples):
        nyquist_rate = 1 / (2 * (2 * 1 / samples))
        return int(math.floor(math.log(nyquist_rate, 2)))

    def forward(self, coords):
        coords = coords.view(coords.shape[0], -1, self.in_features)
        coords_pos_enc = coords
        for i in range(self.num_frequencies):
            for j in range(self.in_features):
                c = coords[..., j]
                sin = torch.unsqueeze(torch.sin((2 ** i) * np.pi * c), -1)
                cos = torch.unsqueeze(torch.cos((2 ** i) * np.pi * c), -1)
                coords_pos_enc = torch.cat((coords_pos_enc, sin, cos), dim=-1)
        return coords_pos_enc.reshape(coords.shape[0], -1, self.out_dim)


class RBFLayer(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.centres = nn.Parameter(torch.Tensor(out_features, in_features))
        self.sigmas  = nn.Parameter(torch.Tensor(out_features))
        self.reset_parameters()
        self.freq = nn.Parameter(np.pi * torch.ones((1, self.out_features)))
    def reset_parameters(self):
        nn.init.uniform_(self.centres, -1, 1)
        nn.init.constant_(self.sigmas, 10)
    def forward(self, input):
        input = input[0, ...]
        size = (input.size(0), self.out_features, self.in_features)
        x = input.unsqueeze(1).expand(size)
        c = self.centres.unsqueeze(0).expand(size)
        distances = (x - c).pow(2).sum(-1) * self.sigmas.unsqueeze(0)
        return self.gaussian(distances).unsqueeze(0)
    def gaussian(self, alpha):
        return torch.exp(-1 * alpha.pow(2))

class INR(nn.Module):
    def __init__(self, mode='sine_mlp', img_sidelength=(256,256),
                 hidden=256, depth=4, w0_first=30.0, w0_hidden=1.0,
                 rbf_centers=1024, fourier_freqs=None):
        super().__init__()
        self.mode = mode
        in_dim = 2

        if mode == 'sine_mlp':
            self.enc = None
            self.net = FCBlock(
                in_features=in_dim, out_features=1,
                num_hidden_layers=depth, hidden_features=hidden,
                nonlinearity='sine', w0_first=w0_first, w0_hidden=w0_hidden,
                outermost_linear=True
            )
        elif mode == 'relu_mlp':
            self.enc = None
            self.net = FCBlock(
                in_features=in_dim, out_features=1,
                num_hidden_layers=depth, hidden_features=hidden,
                nonlinearity='relu', outermost_linear=True
            )
        elif mode == 'nerf':
            self.enc = FourierFeatures(
                in_features=in_dim,
                sidelength=img_sidelength,
                use_nyquist=True,
                num_frequencies=fourier_freqs
            )
            self.net = FCBlock(
                in_features=self.enc.out_dim, out_features=1,
                num_hidden_layers=depth, hidden_features=hidden,
                nonlinearity='relu', outermost_linear=True
            )
        elif mode == 'rbf':
            self.enc = RBFLayer(in_features=in_dim, out_features=rbf_centers)
            self.net = FCBlock(
                in_features=rbf_centers, out_features=1,
                num_hidden_layers=depth, hidden_features=hidden,
                nonlinearity='relu', outermost_linear=True
            )
        else:
            raise ValueError("Unknown mode")

    def forward(self, coords):
        if self.enc is None:
            x = coords
        elif isinstance(self.enc, FourierFeatures):
            x = coords.view(1, -1, 2)
            x = self.enc(x).view(-1, self.enc.out_dim)
        elif isinstance(self.enc, RBFLayer):
            x = coords.view(1, -1, 2)
            x = self.enc(x).squeeze(0)
        else:
            raise RuntimeError("Unknown encoder type")
        return self.net(x)