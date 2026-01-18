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

def get_circular_statastic(img_it, img_gt, size=0.2):

    assert(size>0 and size<1)

    ftimage_it = np.fft.fft2(img_it)
    ftimage_it = abs(np.fft.fftshift(ftimage_it))

    ftimage_gt = np.fft.fft2(img_gt)
    ftimage_gt = abs(np.fft.fftshift(ftimage_gt))

    m_data = ftimage_it/(ftimage_gt+1e-8)
    m_data = np.clip(m_data, 0, 1)

    h,w = m_data.shape

    center = (int(w/2), int(h/2))
    Y, X = np.ogrid[:h, :w]
    dist_from_center = np.sqrt((X - center[0])**2 + (Y-center[1])**2)

    avg_mask_list = []
    pre_mask = np.zeros((h,w))
    for sz in np.linspace(size, 1, int(1/size)):

        radius = center[0]*sz#pow(center[0]**2+center[1]**2,0.5)
        mask = dist_from_center <= radius
        mask = mask.astype(np.int32)

        mask_sz = (mask-pre_mask).astype(np.int32)
        pre_mask = mask

        avg_mask_list.append(np.sum(mask_sz*m_data)/np.sum(mask_sz))

    return avg_mask_list


def get_params(opt_over, net, net_input, downsampler=None):
    opt_over_list = opt_over.split(',')
    params = []
    
    for opt in opt_over_list:
    
        if opt == 'net':
            params += [x for x in net.parameters() ]
        elif  opt=='down':
            assert downsampler is not None
            params = [x for x in downsampler.parameters()]
        elif opt == 'input':
            net_input.requires_grad = True
            params += [net_input]
        else:
            assert False, 'what is it?'
            
    return params

def optimize(optimizer_type, parameters, closure, LR, num_iter):
    if optimizer_type == 'LBFGS':
        optimizer = torch.optim.Adam(parameters, lr=0.001)
        for j in range(100):
            optimizer.zero_grad()
            closure()
            optimizer.step()

        print('Starting optimization with LBFGS')        
        def closure2():
            optimizer.zero_grad()
            return closure()
        optimizer = torch.optim.LBFGS(parameters, max_iter=num_iter, lr=LR, tolerance_grad=-1, tolerance_change=-1)
        optimizer.step(closure2)

    elif optimizer_type == 'adam':
        print('Starting optimization with ADAM')
        optimizer = torch.optim.Adam(parameters, lr=LR)
        
        for j in range(num_iter):
            optimizer.zero_grad()
            closure()
            optimizer.step()
    else:
        assert False

def fill_noise(x, noise_type):
    if noise_type == 'u':
        x.uniform_()
    elif noise_type == 'n':
        x.normal_() 
    else:
        assert False

def get_noise(input_depth, method, spatial_size, noise_type='u', var=1./10):
    if isinstance(spatial_size, int):
        spatial_size = (spatial_size, spatial_size)
    if method == 'noise':
        shape = [1, input_depth, spatial_size[0], spatial_size[1]]
        net_input = torch.zeros(shape)
        
        fill_noise(net_input, noise_type)
        net_input *= var            
    elif method == 'meshgrid': 
        assert input_depth == 2
        X, Y = np.meshgrid(np.arange(0, spatial_size[1])/float(spatial_size[1]-1), np.arange(0, spatial_size[0])/float(spatial_size[0]-1))
        meshgrid = np.concatenate([X[None,:], Y[None,:]])
        net_input=  np_to_torch(meshgrid)
    else:
        assert False
        
    return net_input

def np_to_torch(img_np):
    return torch.from_numpy(img_np)[None, :]

def get_noisy_image(img_np, sigma=25/255., clip=True):

    img_scaled = img_np * 255.0
    poisson_noise = np.random.poisson(img_scaled).astype(np.float32) / 255.0
    gaussian_noise = np.random.normal(0, sigma, img_np.shape).astype(np.float32)

    noisy_np = poisson_noise + gaussian_noise

    if clip:
        noisy_np = np.clip(noisy_np, 0, 1)

    # Convert to PIL
    if noisy_np.shape[0] == 1:
        noisy_np_pil = Image.fromarray((noisy_np[0] * 255).astype(np.uint8))
    else:
        noisy_np_pil = Image.fromarray((noisy_np.transpose(1, 2, 0) * 255).astype(np.uint8))

    return noisy_np_pil, noisy_np

def torch_to_np(img_var):
    return img_var.detach().cpu().numpy()[0]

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
            y = row * cell_h + 20  # a little offset
            plt.text(x, y, title, ha='center', va='top', fontsize=12, color="white",
                     bbox=dict(facecolor='black', alpha=0.5, pad=2))

    plt.show()
    return grid


class Downsampler(nn.Module):
    '''
        http://www.realitypixels.com/turk/computergraphics/ResamplingFilters.pdf
    '''
    def __init__(self, n_planes, factor, kernel_type, phase=0, kernel_width=None, support=None, sigma=None, preserve_size=False):
        super(Downsampler, self).__init__()
        
        assert phase in [0, 0.5], 'phase should be 0 or 0.5'

        if kernel_type == 'lanczos2':
            support = 2
            kernel_width = 4 * factor + 1
            kernel_type_ = 'lanczos'

        elif kernel_type == 'lanczos3':
            support = 3
            kernel_width = 6 * factor + 1
            kernel_type_ = 'lanczos'

        elif kernel_type == 'gauss12':
            kernel_width = 7
            sigma = 1/2
            kernel_type_ = 'gauss'

        elif kernel_type == 'gauss1sq2':
            kernel_width = 9
            sigma = 1./np.sqrt(2)
            kernel_type_ = 'gauss'

        elif kernel_type in ['lanczos', 'gauss', 'box']:
            kernel_type_ = kernel_type

        else:
            assert False, 'wrong name kernel'
            
        self.kernel = get_kernel(factor, kernel_type_, phase, kernel_width, support=support, sigma=sigma)
        
        downsampler = nn.Conv2d(n_planes, n_planes, kernel_size=self.kernel.shape, stride=factor, padding=0)
        downsampler.weight.data[:] = 0
        downsampler.bias.data[:] = 0

        kernel_torch = torch.from_numpy(self.kernel)
        for i in range(n_planes):
            downsampler.weight.data[i, i] = kernel_torch       

        self.downsampler_ = downsampler

        if preserve_size:

            if  self.kernel.shape[0] % 2 == 1: 
                pad = int((self.kernel.shape[0] - 1) / 2.)
            else:
                pad = int((self.kernel.shape[0] - factor) / 2.)
                
            self.padding = nn.ReplicationPad2d(pad)
        
        self.preserve_size = preserve_size
        
    def forward(self, input):
        if self.preserve_size:
            x = self.padding(input)
        else:
            x= input
        self.x = x
        return self.downsampler_(x)
        
def get_kernel(factor, kernel_type, phase, kernel_width, support=None, sigma=None):
    assert kernel_type in ['lanczos', 'gauss', 'box']
    
    # factor  = float(factor)
    if phase == 0.5 and kernel_type != 'box': 
        kernel = np.zeros([kernel_width - 1, kernel_width - 1])
    else:
        kernel = np.zeros([kernel_width, kernel_width])
    
        
    if kernel_type == 'box':
        assert phase == 0.5, 'Box filter is always half-phased'
        kernel[:] = 1./(kernel_width * kernel_width)
        
    elif kernel_type == 'gauss': 
        assert sigma, 'sigma is not specified'
        assert phase != 0.5, 'phase 1/2 for gauss not implemented'
        
        center = (kernel_width + 1.)/2.
        print(center, kernel_width)
        sigma_sq =  sigma * sigma
        
        for i in range(1, kernel.shape[0] + 1):
            for j in range(1, kernel.shape[1] + 1):
                di = (i - center)/2.
                dj = (j - center)/2.
                kernel[i - 1][j - 1] = np.exp(-(di * di + dj * dj)/(2 * sigma_sq))
                kernel[i - 1][j - 1] = kernel[i - 1][j - 1]/(2. * np.pi * sigma_sq)
    elif kernel_type == 'lanczos': 
        assert support, 'support is not specified'
        center = (kernel_width + 1) / 2.

        for i in range(1, kernel.shape[0] + 1):
            for j in range(1, kernel.shape[1] + 1):
                
                if phase == 0.5:
                    di = abs(i + 0.5 - center) / factor  
                    dj = abs(j + 0.5 - center) / factor 
                else:
                    di = abs(i - center) / factor
                    dj = abs(j - center) / factor
                
                
                pi_sq = np.pi * np.pi

                val = 1
                if di != 0:
                    val = val * support * np.sin(np.pi * di) * np.sin(np.pi * di / support)
                    val = val / (np.pi * np.pi * di * di)
                
                if dj != 0:
                    val = val * support * np.sin(np.pi * dj) * np.sin(np.pi * dj / support)
                    val = val / (np.pi * np.pi * dj * dj)
                
                kernel[i - 1][j - 1] = val
            
        
    else:
        assert False, 'wrong method name'
    
    kernel /= kernel.sum()
    
    return kernel

def add_module(self, module):
    self.add_module(str(len(self) + 1), module)
    
torch.nn.Module.add = add_module

class Concat(nn.Module):
    def __init__(self, dim, *args):
        super(Concat, self).__init__()
        self.dim = dim

        for idx, module in enumerate(args):
            self.add_module(str(idx), module)

    def forward(self, input):
        inputs = []
        for module in self._modules.values():
            inputs.append(module(input))

        inputs_shapes2 = [x.shape[2] for x in inputs]
        inputs_shapes3 = [x.shape[3] for x in inputs]        

        if np.all(np.array(inputs_shapes2) == min(inputs_shapes2)) and np.all(np.array(inputs_shapes3) == min(inputs_shapes3)):
            inputs_ = inputs
        else:
            target_shape2 = min(inputs_shapes2)
            target_shape3 = min(inputs_shapes3)

            inputs_ = []
            for inp in inputs: 
                diff2 = (inp.size(2) - target_shape2) // 2 
                diff3 = (inp.size(3) - target_shape3) // 2 
                inputs_.append(inp[:, :, diff2: diff2 + target_shape2, diff3:diff3 + target_shape3])

        return torch.cat(inputs_, dim=self.dim)

    def __len__(self):
        return len(self._modules)


class GenNoise(nn.Module):
    def __init__(self, dim2):
        super(GenNoise, self).__init__()
        self.dim2 = dim2

    def forward(self, input):
        a = list(input.size())
        a[1] = self.dim2
        # print (input.data.type())

        b = torch.zeros(a).type_as(input.data)
        b.normal_()

        x = torch.autograd.Variable(b)

        return x


class Swish(nn.Module):
    """
        https://arxiv.org/abs/1710.05941
        The hype was so huge that I could not help but try it
    """
    def __init__(self):
        super(Swish, self).__init__()
        self.s = nn.Sigmoid()

    def forward(self, x):
        return x * self.s(x)


def act(act_fun = 'LeakyReLU'):
    '''
        Either string defining an activation function or module (e.g. nn.ReLU)
    '''
    if isinstance(act_fun, str):
        if act_fun == 'LeakyReLU':
            return nn.LeakyReLU(0.2, inplace=True)
        elif act_fun == 'Swish':
            return Swish()
        elif act_fun == 'ELU':
            return nn.ELU()
        elif act_fun == 'none':
            return nn.Sequential()
        else:
            assert False
    else:
        return act_fun()


def bn(num_features):
    return nn.BatchNorm2d(num_features)


def conv(in_f, out_f, kernel_size, stride=1, bias=True, pad='zero', downsample_mode='stride', groups=1):
    downsampler = None
    if stride != 1 and downsample_mode != 'stride':

        if downsample_mode == 'avg':
            downsampler = nn.AvgPool2d(stride, stride)
        elif downsample_mode == 'max':
            downsampler = nn.MaxPool2d(stride, stride)
        elif downsample_mode  in ['lanczos2', 'lanczos3']:
            downsampler = Downsampler(n_planes=out_f, factor=stride, kernel_type=downsample_mode, phase=0.5, preserve_size=True)
        else:
            assert False

        stride = 1

    padder = None
    to_pad = int((kernel_size - 1) / 2)
    if pad == 'reflection':
        padder = nn.ReflectionPad2d(to_pad)
        to_pad = 0
  
    convolver = nn.Conv2d(in_f, out_f, kernel_size, stride, padding=to_pad, bias=bias, groups=groups)


    layers = filter(lambda x: x is not None, [padder, convolver, downsampler])
    return nn.Sequential(*layers)


def skip(
        num_input_channels=2, num_output_channels=3, 
        num_channels_down=[16, 32, 64, 128, 128], num_channels_up=[16, 32, 64, 128, 128], num_channels_skip=[4, 4, 4, 4, 4], 
        filter_size_down=3, filter_size_up=3, filter_skip_size=1,
        need_sigmoid=True, need_bias=True, 
        pad='zero', upsample_mode='nearest', downsample_mode='stride', act_fun='LeakyReLU', 
        need1x1_up=True):
    
    assert len(num_channels_down) == len(num_channels_up) == len(num_channels_skip)

    n_scales = len(num_channels_down) 

    if not (isinstance(upsample_mode, list) or isinstance(upsample_mode, tuple)) :
        upsample_mode   = [upsample_mode]*n_scales

    if not (isinstance(downsample_mode, list)or isinstance(downsample_mode, tuple)):
        downsample_mode   = [downsample_mode]*n_scales
    
    if not (isinstance(filter_size_down, list) or isinstance(filter_size_down, tuple)) :
        filter_size_down   = [filter_size_down]*n_scales

    if not (isinstance(filter_size_up, list) or isinstance(filter_size_up, tuple)) :
        filter_size_up   = [filter_size_up]*n_scales

    last_scale = n_scales - 1

    model = nn.Sequential()
    model_tmp = model

    input_depth = num_input_channels
    for i in range(len(num_channels_down)):

        deeper = nn.Sequential()
        skip = nn.Sequential()

        if num_channels_skip[i] != 0:
            model_tmp.add_module(f"concat_{len(model_tmp)}", Concat(1, skip, deeper))
        else:
            model_tmp.add_module(f"deeper_{len(model_tmp)}", deeper)
        
        model_tmp.add_module(f"main_bn_{len(model_tmp)}", bn(num_channels_skip[i] + (num_channels_up[i + 1] if i < last_scale else num_channels_down[i])))

        if num_channels_skip[i] != 0:
            skip.add_module(f"skip_conv_{len(model_tmp)}", conv(input_depth, num_channels_skip[i], filter_skip_size, bias=need_bias, pad=pad))
            skip.add_module(f"skip_bn_{len(model_tmp)}", bn(num_channels_skip[i]))
            skip.add_module(f"skip_act_{len(model_tmp)}", act(act_fun))
            
        # skip.add(Concat(2, GenNoise(nums_noise[i]), skip_part))

        deeper.add_module(f"layer1_deeper_conv_{len(model_tmp)}", conv(input_depth, num_channels_down[i], filter_size_down[i], 2, bias=need_bias, pad=pad, downsample_mode=downsample_mode[i]))
        deeper.add_module(f"layer1_deeper_bn_{len(model_tmp)}", bn(num_channels_down[i]))
        deeper.add_module(f"layer1_deeper_act_{len(model_tmp)}", act(act_fun))

        deeper.add_module(f"layer2_deeper_conv_{len(model_tmp)}", conv(num_channels_down[i], num_channels_down[i], filter_size_down[i], bias=need_bias, pad=pad))
        deeper.add_module(f"layer2_deeper_bn_{len(model_tmp)}", bn(num_channels_down[i]))
        deeper.add_module(f"layer2_deeper_act_{len(model_tmp)}", act(act_fun))

        deeper_main = nn.Sequential()

        if i == len(num_channels_down) - 1:
            # The deepest
            k = num_channels_down[i]
        else:
            deeper.add_module(f"deeper_main_{i}", deeper_main)
            k = num_channels_up[i + 1]

        deeper.add_module(f"deeper_upsample_{len(model_tmp)}", nn.Upsample(scale_factor=2, mode=upsample_mode[i]))

        model_tmp.add_module(f"main_upsample_conv_{len(model_tmp)}", conv(num_channels_skip[i] + k, num_channels_up[i], filter_size_up[i], 1, bias=need_bias, pad=pad))
        model_tmp.add_module(f"main_upsample_bn_{len(model_tmp)}", bn(num_channels_up[i]))
        model_tmp.add_module(f"main_upsample_act_{len(model_tmp)}", act(act_fun))


        if need1x1_up:
            model_tmp.add_module(f"main_need1x1up_conv_{len(model_tmp)}", conv(num_channels_up[i], num_channels_up[i], 1, bias=need_bias, pad=pad))
            model_tmp.add_module(f"main_need1x1up_bn_{len(model_tmp)}", bn(num_channels_up[i]))
            model_tmp.add_module(f"main_need1x1up_act_{len(model_tmp)}", act(act_fun))

        input_depth = num_channels_down[i]
        model_tmp = deeper_main

    model.add_module(f"final_model_conv_{len(model)}", conv(num_channels_up[0], num_output_channels, 1, bias=need_bias, pad=pad))
    if need_sigmoid:
        model.add_module(f"final_model_sigmoid_{len(model)}", nn.Sigmoid())

    return model

def skip_updated_names(
    num_input_channels=2, num_output_channels=3, 
    num_channels_down=[16, 32, 64, 128, 128], num_channels_up=[16, 32, 64, 128, 128], num_channels_skip=[4, 4, 4, 4, 4], 
    filter_size_down=3, filter_size_up=3, filter_skip_size=1,
    need_sigmoid=True, need_bias=True, 
    pad='zero', upsample_mode='nearest', downsample_mode='stride', act_fun='LeakyReLU', 
    need1x1_up=True):

    assert len(num_channels_down) == len(num_channels_up) == len(num_channels_skip)
    n_scales = len(num_channels_down)

    if not (isinstance(upsample_mode, (list, tuple))):
        upsample_mode = [upsample_mode] * n_scales
    if not (isinstance(downsample_mode, (list, tuple))):
        downsample_mode = [downsample_mode] * n_scales
    if not (isinstance(filter_size_down, (list, tuple))):
        filter_size_down = [filter_size_down] * n_scales
    if not (isinstance(filter_size_up, (list, tuple))):
        filter_size_up = [filter_size_up] * n_scales

    last_scale = n_scales - 1

    model = nn.Sequential()
    model_tmp = model

    input_depth = num_input_channels
    for i in range(n_scales):

        deeper = nn.Sequential()
        skip_branch = nn.Sequential()

        if num_channels_skip[i] != 0:
            model_tmp.add_module(f"unet_scale{i}_concat", Concat(1, skip_branch, deeper))
        else:
            model_tmp.add_module(f"unet_scale{i}_deeper_only", deeper)
        
        in_bn_ch = num_channels_skip[i] + (num_channels_up[i + 1] if i < last_scale else num_channels_down[i])
        model_tmp.add_module(f"unet_scale{i}_fuse_bn", bn(in_bn_ch))

        if num_channels_skip[i] != 0:
            skip_branch.add_module(
                f"unet_scale{i}_skip_conv",
                conv(input_depth, num_channels_skip[i], filter_skip_size, bias=need_bias, pad=pad),
            )
            skip_branch.add_module(f"unet_scale{i}_skip_bn",  bn(num_channels_skip[i]))
            skip_branch.add_module(f"unet_scale{i}_skip_act", act(act_fun))
            
        deeper.add_module(
            f"unet_scale{i}_deeper_conv1",
            conv(input_depth, num_channels_down[i], filter_size_down[i], 2, bias=need_bias, pad=pad,
                 downsample_mode=downsample_mode[i]),
        )
        deeper.add_module(f"unet_scale{i}_deeper_bn1",  bn(num_channels_down[i]))
        deeper.add_module(f"unet_scale{i}_deeper_act1", act(act_fun))

        deeper.add_module(
            f"unet_scale{i}_deeper_conv2",
            conv(num_channels_down[i], num_channels_down[i], filter_size_down[i], bias=need_bias, pad=pad),
        )
        deeper.add_module(f"unet_scale{i}_deeper_bn2",  bn(num_channels_down[i]))
        deeper.add_module(f"unet_scale{i}_deeper_act2", act(act_fun))

        deeper_main = nn.Sequential()

        if i == last_scale:
            k = num_channels_down[i]
        else:
            deeper.add_module(f"unet_scale{i}_deeper_main", deeper_main)
            k = num_channels_up[i + 1]

        deeper.add_module(f"unet_scale{i}_upsample", nn.Upsample(scale_factor=2, mode=upsample_mode[i]))

        model_tmp.add_module(
            f"unet_scale{i}_fuse_upsample_conv",
            conv(num_channels_skip[i] + k, num_channels_up[i], filter_size_up[i], 1, bias=need_bias, pad=pad),
        )
        model_tmp.add_module(f"unet_scale{i}_fuse_bn2",  bn(num_channels_up[i]))
        model_tmp.add_module(f"unet_scale{i}_fuse_act2", act(act_fun))

        if need1x1_up:
            model_tmp.add_module(
                f"unet_scale{i}_fuse_refine1x1_conv",
                conv(num_channels_up[i], num_channels_up[i], 1, bias=need_bias, pad=pad),
            )
            model_tmp.add_module(f"unet_scale{i}_fuse_refine1x1_bn",  bn(num_channels_up[i]))
            model_tmp.add_module(f"unet_scale{i}_fuse_refine1x1_act", act(act_fun))

        input_depth = num_channels_down[i]
        model_tmp = deeper_main

    # head
    model.add_module("unet_head_conv",    conv(num_channels_up[0], num_output_channels, 1, bias=need_bias, pad=pad))
    if need_sigmoid:
        model.add_module("unet_head_sigmoid", nn.Sigmoid())

    return model

def gn(num_features: int, num_groups: int) -> nn.GroupNorm:
    return nn.GroupNorm(num_groups=num_groups, num_channels=num_features, eps=1e-5, affine=True)

def skip_with_gn(
    num_input_channels=2, num_output_channels=3, 
    num_channels_down=[16, 32, 64, 128, 128], num_channels_up=[16, 32, 64, 128, 128], num_channels_skip=[4, 4, 4, 4, 4], 
    filter_size_down=3, filter_size_up=3, filter_skip_size=1,
    need_sigmoid=True, need_bias=True, 
    pad='zero', upsample_mode='nearest', downsample_mode='stride', act_fun='LeakyReLU', 
    need1x1_up=True):
    assert len(num_channels_down) == len(num_channels_up) == len(num_channels_skip)
    n_scales = len(num_channels_down)

    if not isinstance(upsample_mode, (list, tuple)):
        upsample_mode = [upsample_mode] * n_scales
    if not isinstance(downsample_mode, (list, tuple)):
        downsample_mode = [downsample_mode] * n_scales
    if not isinstance(filter_size_down, (list, tuple)):
        filter_size_down = [filter_size_down] * n_scales
    if not isinstance(filter_size_up, (list, tuple)):
        filter_size_up = [filter_size_up] * n_scales

    last_scale = n_scales - 1

    model = nn.Sequential()
    model_tmp = model

    input_depth = num_input_channels
    for i in range(n_scales):

        deeper = nn.Sequential()
        skip_branch = nn.Sequential()

        if num_channels_skip[i] != 0:
            model_tmp.add_module(f"unet_scale{i}_concat", Concat(1, skip_branch, deeper))
        else:
            model_tmp.add_module(f"unet_scale{i}_deeper_only", deeper)
        
        in_gn_ch = num_channels_skip[i] + (num_channels_up[i + 1] if i < last_scale else num_channels_down[i])
        model_tmp.add_module(f"unet_scale{i}_fuse_gn", gn(in_gn_ch, 1))

        if num_channels_skip[i] != 0:
            skip_branch.add_module(
                f"unet_scale{i}_skip_conv",
                conv(input_depth, num_channels_skip[i], filter_skip_size, bias=need_bias, pad=pad),
            )
            skip_branch.add_module(f"unet_scale{i}_skip_gn",  gn(num_channels_skip[i], 1))
            skip_branch.add_module(f"unet_scale{i}_skip_act", act(act_fun))
            
        deeper.add_module(
            f"unet_scale{i}_deeper_conv1",
            conv(input_depth, num_channels_down[i], filter_size_down[i], 2, bias=need_bias, pad=pad,
                 downsample_mode=downsample_mode[i]),
        )

        deeper.add_module(f"unet_scale{i}_deeper_gn1",  gn(num_channels_down[i], 4))
        deeper.add_module(f"unet_scale{i}_deeper_act1", act(act_fun))

        deeper.add_module(
            f"unet_scale{i}_deeper_conv2",
            conv(num_channels_down[i], num_channels_down[i], filter_size_down[i], bias=need_bias, pad=pad),
        )
        deeper.add_module(f"unet_scale{i}_deeper_gn2",  gn(num_channels_down[i], 4))
        deeper.add_module(f"unet_scale{i}_deeper_act2", act(act_fun))

        deeper_main = nn.Sequential()

        if i == last_scale:
            # deepest
            k = num_channels_down[i]
        else:
            deeper.add_module(f"unet_scale{i}_deeper_main", deeper_main)
            k = num_channels_up[i + 1]

        deeper.add_module(f"unet_scale{i}_upsample", nn.Upsample(scale_factor=2, mode=upsample_mode[i]))

        model_tmp.add_module(
            f"unet_scale{i}_fuse_upsample_conv",
            conv(num_channels_skip[i] + k, num_channels_up[i], filter_size_up[i], 1, bias=need_bias, pad=pad),
        )
        model_tmp.add_module(f"unet_scale{i}_fuse_gn2",  gn(num_channels_up[i], 2))
        model_tmp.add_module(f"unet_scale{i}_fuse_act2", act(act_fun))

        if need1x1_up:
            model_tmp.add_module(
                f"unet_scale{i}_fuse_refine1x1_conv",
                conv(num_channels_up[i], num_channels_up[i], 1, bias=need_bias, pad=pad),
            )
            model_tmp.add_module(f"unet_scale{i}_fuse_refine1x1_gn",  gn(num_channels_up[i], 2))
            model_tmp.add_module(f"unet_scale{i}_fuse_refine1x1_act", act(act_fun))

        input_depth = num_channels_down[i]
        model_tmp = deeper_main

    model.add_module("unet_head_conv", conv(num_channels_up[0], num_output_channels, 1, bias=need_bias, pad=pad))
    if need_sigmoid:
        model.add_module("unet_head_sigmoid", nn.Sigmoid())

    return model

class LowRankDeltaConv2d(nn.Module):
    def __init__(self, base_conv: nn.Conv2d, rank: int, alpha: float = None, init_std: float = 1e-3):
        super().__init__()
        assert isinstance(base_conv, nn.Conv2d)
        self.rank = int(rank)
        self.alpha = float(alpha if alpha is not None else rank)
        self.scaling = self.alpha / float(self.rank)
        self.base = base_conv
        for p in self.base.parameters():
            p.requires_grad = False

        Cin, Cout = self.base.in_channels, self.base.out_channels
        kH, kW = self.base.kernel_size

        self.B = nn.Parameter(torch.zeros(Cout, self.rank))
        self.A = nn.Parameter(torch.zeros(self.rank, Cin, kH, kW))
        nn.init.normal_(self.A, mean=0.0, std=init_std)
        nn.init.zeros_(self.B)

    def forward(self, x):
        deltaW = torch.einsum('oq,qcij->ocij', self.B, self.A)
        W = self.base.weight + self.scaling * deltaW
        return F.conv2d(
            x, W, bias=self.base.bias,
            stride=self.base.stride, padding=self.base.padding,
            dilation=self.base.dilation, groups=self.base.groups
        )

    @torch.no_grad()
    def deltaW_flat(self):
        deltaW = torch.einsum('oq,qcij->ocij', self.B, self.A)
        return deltaW.reshape(deltaW.size(0), -1)

def conv_lowrank(in_f, out_f, kernel_size, stride=1, bias=True, pad='zero',
                 downsample_mode='stride', groups=1, rank=2, alpha=None):
    downsampler = None
    if stride != 1 and downsample_mode != 'stride':
        if downsample_mode == 'avg':
            downsampler = nn.AvgPool2d(stride, stride)
        elif downsample_mode == 'max':
            downsampler = nn.MaxPool2d(stride, stride)
        elif downsample_mode in ['lanczos2', 'lanczos3']:
            downsampler = Downsampler(n_planes=out_f, factor=stride, kernel_type=downsample_mode,
                                      phase=0.5, preserve_size=True)
        else:
            raise ValueError("Unknown downsample_mode")
        stride = 1

    to_pad = int((kernel_size - 1) / 2)
    padder = None
    if pad == 'reflection':
        padder = nn.ReflectionPad2d(to_pad)
        to_pad = 0

    base_conv = nn.Conv2d(in_f, out_f, kernel_size, stride, padding=to_pad, bias=bias, groups=groups)
    lrdw = LowRankDeltaConv2d(base_conv, rank=rank, alpha=alpha)

    layers = [x for x in (padder, lrdw, downsampler) if x is not None]
    return nn.Sequential(*layers)

def skip_lowrank(
    num_input_channels=2, num_output_channels=3, 
    num_channels_down=[16, 32, 64, 128, 128], num_channels_up=[16, 32, 64, 128, 128], num_channels_skip=[4, 4, 4, 4, 4], 
    filter_size_down=3, filter_size_up=3, filter_skip_size=1,
    need_sigmoid=True, need_bias=True, 
    pad='zero', upsample_mode='nearest', downsample_mode='stride', act_fun='LeakyReLU', 
    need1x1_up=True, rank_map=None, default_rank=2, alpha_map=None):

    assert len(num_channels_down) == len(num_channels_up) == len(num_channels_skip)
    n_scales = len(num_channels_down)

    if not (isinstance(upsample_mode, (list, tuple))):
        upsample_mode = [upsample_mode] * n_scales
    if not (isinstance(downsample_mode, (list, tuple))):
        downsample_mode = [downsample_mode] * n_scales
    if not (isinstance(filter_size_down, (list, tuple))):
        filter_size_down = [filter_size_down] * n_scales
    if not (isinstance(filter_size_up, (list, tuple))):
        filter_size_up = [filter_size_up] * n_scales

    last_scale = n_scales - 1

    model = nn.Sequential()
    model_tmp = model

    input_depth = num_input_channels
    for i in range(n_scales):

        deeper = nn.Sequential()
        skip_branch = nn.Sequential()

        if num_channels_skip[i] != 0:
            model_tmp.add_module(f"unet_scale{i}_concat", Concat(1, skip_branch, deeper))
        else:
            model_tmp.add_module(f"unet_scale{i}_deeper_only", deeper)
        
        in_bn_ch = num_channels_skip[i] + (num_channels_up[i + 1] if i < last_scale else num_channels_down[i])
        model_tmp.add_module(f"unet_scale{i}_fuse_bn", bn(in_bn_ch))

        if num_channels_skip[i] != 0:
            skip_branch.add_module(
                f"unet_scale{i}_skip_conv",
                conv(input_depth, num_channels_skip[i], filter_skip_size, bias=need_bias, pad=pad),
            )
            skip_branch.add_module(f"unet_scale{i}_skip_bn",  bn(num_channels_skip[i]))
            skip_branch.add_module(f"unet_scale{i}_skip_act", act(act_fun))
            
        deeper.add_module(
            f"unet_scale{i}_deeper_conv1",
            conv(input_depth, num_channels_down[i], filter_size_down[i], 2, bias=need_bias, pad=pad,
                 downsample_mode=downsample_mode[i]),
        )
        deeper.add_module(f"unet_scale{i}_deeper_bn1",  bn(num_channels_down[i]))
        deeper.add_module(f"unet_scale{i}_deeper_act1", act(act_fun))

        deeper.add_module(
            f"unet_scale{i}_deeper_conv2",
            conv(num_channels_down[i], num_channels_down[i], filter_size_down[i], bias=need_bias, pad=pad),
        )
        deeper.add_module(f"unet_scale{i}_deeper_bn2",  bn(num_channels_down[i]))
        deeper.add_module(f"unet_scale{i}_deeper_act2", act(act_fun))

        deeper_main = nn.Sequential()

        if i == last_scale:
            # deepest
            k = num_channels_down[i]
        else:
            deeper.add_module(f"unet_scale{i}_deeper_main", deeper_main)
            k = num_channels_up[i + 1]

        deeper.add_module(f"unet_scale{i}_upsample", nn.Upsample(scale_factor=2, mode=upsample_mode[i]))

        up_name = f"unet_scale{i}_fuse_upsample_conv"
        rank = (rank_map or {}).get(up_name, default_rank)
        alpha = None if alpha_map is None else alpha_map.get(up_name, None)
        model_tmp.add_module(
            up_name,
            conv_lowrank(num_channels_skip[i] + k, num_channels_up[i], filter_size_up[i],
                         1, bias=need_bias, pad=pad, rank=rank, alpha=alpha),
        )
        model_tmp.add_module(f"unet_scale{i}_fuse_bn2",  bn(num_channels_up[i]))
        model_tmp.add_module(f"unet_scale{i}_fuse_act2", act(act_fun))

        if need1x1_up:
            model_tmp.add_module(
                f"unet_scale{i}_fuse_refine1x1_conv",
                conv(num_channels_up[i], num_channels_up[i], 1, bias=need_bias, pad=pad),
            )
            model_tmp.add_module(f"unet_scale{i}_fuse_refine1x1_bn",  bn(num_channels_up[i]))
            model_tmp.add_module(f"unet_scale{i}_fuse_refine1x1_act", act(act_fun))

        input_depth = num_channels_down[i]
        model_tmp = deeper_main

    model.add_module("unet_head_conv",    conv(num_channels_up[0], num_output_channels, 1, bias=need_bias, pad=pad))
    if need_sigmoid:
        model.add_module("unet_head_sigmoid", nn.Sigmoid())

    return model

class TemporalFeatureExtractor(nn.Module):
    def __init__(self, in_ch, feat_ch=32, num_layers=2, pad='reflection', use_bn=True, act_fun='ReLU'):
        super().__init__()
        
        layers = []

        layers.append(conv(in_ch, feat_ch, 3, pad=pad))
        if use_bn:
            layers.append(nn.BatchNorm2d(feat_ch))
        layers.append(act(act_fun))

        for _ in range(num_layers - 1):
            layers.append(conv(feat_ch, feat_ch, 3, pad=pad))
            if use_bn:
                layers.append(nn.BatchNorm2d(feat_ch))
            layers.append(act(act_fun))

        self.feat = nn.Sequential(*layers)

    def forward(self, x):
        return self.feat(x)

class TemporalDIP(nn.Module):
    def __init__(self, num_input_frames, m=1, feat_ch=32, num_layers=2,
                 pad='reflection', use_bn=True, act_fun='LeakyReLU'):
        super().__init__()

        self.temporal_feat = TemporalFeatureExtractor(
            in_ch=num_input_frames,
            feat_ch=feat_ch,
            num_layers=num_layers,
            pad=pad,
            use_bn=use_bn,
            act_fun=act_fun
        )

        self.unet = skip(
            num_input_channels=feat_ch + m,
            num_output_channels=1,
            num_channels_down=[8, 16, 32, 64, 128],
            num_channels_up=[8, 16, 32, 64, 128],
            num_channels_skip=[4, 4, 4, 4, 4],
            upsample_mode='bilinear',
            need_sigmoid=True,
            need_bias=True,
            act_fun=act_fun
        )

    def forward(self, stacked_frames, central_noise):
        temporal_feats = self.temporal_feat(stacked_frames)
        fused_input = torch.cat([central_noise, temporal_feats], dim=1)
        return self.unet(fused_input)


class TemporalFeatureExtractorMSD(nn.Module):
    def __init__(self, in_ch, feat_ch=16, ksizes=(3,5,7), pad='reflection',
                 act_fun='LeakyReLU', use_bn=True):
        super().__init__()
        self.branches = nn.ModuleList()

        for k in ksizes:
            branch = []
            # Depthwise spatial convolution (groups=in_ch)
            branch += [conv(in_ch, in_ch, k, pad=pad, groups=in_ch)]
            if use_bn: branch += [nn.BatchNorm2d(in_ch)]
            branch += [act(act_fun)]

            # Pointwise 1×1 convolution (mixing channels)
            branch += [conv(in_ch, feat_ch, 1, pad=pad)]
            if use_bn: branch += [nn.BatchNorm2d(feat_ch)]
            branch += [act(act_fun)]

            self.branches.append(nn.Sequential(*branch))

    def forward(self, x):
        outs = [b(x) for b in self.branches]
        return torch.cat(outs, dim=1)
    

class TemporalDIP_multiscale(nn.Module):
    def __init__(self, num_input_frames, m=1, feat_ch=16, pad='reflection',
                 act_fun='LeakyReLU', use_bn=True, ksizes=(3,5,7), use_dilations=False):
        super().__init__()
        self.ksizes = ksizes
        self.num_branches = len(ksizes)

        # Multiscale temporal feature extractor
        self.temporal_feat = TemporalFeatureExtractorMSD(
            in_ch=num_input_frames,
            feat_ch=feat_ch,
            ksizes=ksizes,
            pad=pad,
            act_fun=act_fun,
            use_bn=use_bn,
            use_dilations=use_dilations
        )

        self.unet = skip(
            num_input_channels=feat_ch * self.num_branches + m,
            num_output_channels=1,
            num_channels_down=[8,16,32,64,128],
            num_channels_up=[8,16,32,64,128],
            num_channels_skip=[4,4,4,4,4],
            upsample_mode='bilinear',
            need_sigmoid=True,
            need_bias=True,
            act_fun=act_fun
        )

    def forward(self, stacked_frames, central_noise):
        temporal_feats = self.temporal_feat(stacked_frames)
        fused = torch.cat([central_noise, temporal_feats], dim=1)
        return self.unet(fused)

class TemporalFeatureExtractorMSD1ConvAfter(nn.Module):
    def __init__(self, in_ch, feat_ch=32, ksizes=(3,5,7),
                 pad='reflection', act_fun='LeakyReLU', use_bn=True):
        super().__init__()
        self.branches = nn.ModuleList()
        
        for k in ksizes:
            branch = [conv(in_ch, in_ch, k, pad=pad, groups=in_ch)]
            if use_bn: branch += [nn.BatchNorm2d(in_ch)]
            branch += [act(act_fun)]
            self.branches.append(nn.Sequential(*branch))
        
        self.fusion = nn.Sequential(
            conv(in_ch * len(ksizes), feat_ch, 1, pad=pad),
            nn.BatchNorm2d(feat_ch) if use_bn else nn.Identity(),
            act(act_fun)
        )

    def forward(self, x):
        outs = [b(x) for b in self.branches]
        concat = torch.cat(outs, dim=1)
        return self.fusion(concat)

class TemporalDIP_multiscale1ConvAfter(nn.Module):
    def __init__(self, num_input_frames, m=1, feat_ch=16, pad='reflection',
                 act_fun='LeakyReLU', use_bn=True, ksizes=(3,5,7), use_dilations=False):
        super().__init__()
        self.ksizes = ksizes
        self.num_branches = len(ksizes)

        # Multiscale temporal feature extractor
        self.temporal_feat = TemporalFeatureExtractorMSD1ConvAfter(
            in_ch=num_input_frames,
            feat_ch=feat_ch,
            ksizes=ksizes,
            pad=pad,
            act_fun=act_fun,
            use_bn=use_bn,
            use_dilations=use_dilations
        )

        self.unet = skip(
            num_input_channels=feat_ch * self.num_branches + m,
            num_output_channels=1,
            num_channels_down=[8,16,32,64,128],
            num_channels_up=[8,16,32,64,128],
            num_channels_skip=[4,4,4,4,4],
            upsample_mode='bilinear',
            need_sigmoid=True,
            need_bias=True,
            act_fun=act_fun
        )

    def forward(self, stacked_frames, central_noise):
        temporal_feats = self.temporal_feat(stacked_frames)
        fused = torch.cat([central_noise, temporal_feats], dim=1)
        return self.unet(fused)

class TemporalSkipNet(nn.Module):
    def __init__(self, num_input_frames, feat_ch=32, act_fun='LeakyReLU', use_bn=True):
        super().__init__()
        self.temporal_skip = skip(
            num_input_channels=num_input_frames,
            num_output_channels=feat_ch,
            num_channels_down=[8,16,32],
            num_channels_up=[8,16,32],
            num_channels_skip=[4,4,4],
            upsample_mode='bilinear',
            need_sigmoid=False,
            need_bias=True,
            act_fun=act_fun
        )

    def forward(self, x):
        return self.temporal_skip(x)

class TemporalDIP_Skip(nn.Module):
    def __init__(self, num_input_frames, m=1, feat_ch=32, act_fun='LeakyReLU', use_bn=True):
        super().__init__()
        self.temporal_skipnet = TemporalSkipNet(
            num_input_frames=num_input_frames,
            feat_ch=feat_ch,
            act_fun=act_fun,
            use_bn=use_bn
        )
        self.unet = skip(
            num_input_channels=feat_ch + m,
            num_output_channels=1,
            num_channels_down=[8,16,32,64,128],
            num_channels_up=[8,16,32,64,128],
            num_channels_skip=[4,4,4,4,4],
            upsample_mode='bilinear',
            need_sigmoid=True,
            need_bias=True,
            act_fun=act_fun
        )

    def forward(self, stacked_frames, central_noise):
        temporal_feats = self.temporal_skipnet(stacked_frames)
        fused = torch.cat([central_noise, temporal_feats], dim=1)
        return self.unet(fused)


def unet_noskip(
    num_input_channels=2,
    num_output_channels=3,
    num_channels_down=[16, 32, 64, 128, 128],
    num_channels_up=[16, 32, 64, 128, 128],
    filter_size_down=3,
    filter_size_up=3,
    need_sigmoid=True,
    need_bias=True,
    pad='zero',
    upsample_mode='bilinear',
    downsample_mode='stride',
    act_fun='LeakyReLU'
):
    n_scales = len(num_channels_down)

    if not isinstance(filter_size_down, (list, tuple)):
        filter_size_down = [filter_size_down] * n_scales
    if not isinstance(filter_size_up, (list, tuple)):
        filter_size_up = [filter_size_up] * n_scales

    encoder = nn.ModuleList()
    decoder = nn.ModuleList()

    in_ch = num_input_channels
    for i in range(n_scales):
        block = nn.Sequential(
            conv(in_ch, num_channels_down[i], filter_size_down[i], stride=2,
                 bias=need_bias, pad=pad, downsample_mode=downsample_mode),
            bn(num_channels_down[i]),
            act(act_fun),

            conv(num_channels_down[i], num_channels_down[i], filter_size_down[i],
                 bias=need_bias, pad=pad),
            bn(num_channels_down[i]),
            act(act_fun),
        )
        encoder.append(block)
        in_ch = num_channels_down[i]

    for i in range(n_scales):
        block = nn.Sequential(
            nn.Upsample(scale_factor=2, mode=upsample_mode),

            conv(in_ch, num_channels_up[i], filter_size_up[i],
                 bias=need_bias, pad=pad),
            bn(num_channels_up[i]),
            act(act_fun),

            conv(num_channels_up[i], num_channels_up[i], filter_size_up[i],
                 bias=need_bias, pad=pad),
            bn(num_channels_up[i]),
            act(act_fun),
        )
        decoder.append(block)
        in_ch = num_channels_up[i]

    final_conv = conv(in_ch, num_output_channels, 1, bias=need_bias, pad=pad)
    final_act = nn.Sigmoid() if need_sigmoid else nn.Identity()



class TemporalSkipFusionNoAlign(nn.Module):
    def __init__(self, C, T, use_coarse=True, reduce_ratio=2, central_index=None):
        super().__init__()
        self.C, self.T = C, T
        self.central = (T // 2) if central_index is None else central_index
        self.use_coarse = use_coarse
        self.dw = nn.Conv2d(C, C, 3, padding=1, groups=C, bias=True)
        self.pw = nn.Conv2d(C, C, 1, bias=True)
        self.act = nn.GELU()

        if use_coarse:
            self.coarse_mix = nn.Conv2d(2*C, C, 3, padding=1, bias=True)
            Ctr = max(1, C // reduce_ratio)
            self.shrink = nn.Conv2d(C, Ctr, 1, bias=True)
            self.Ctr = Ctr
        else:
            self.coarse_mix = None
            self.shrink = None
            self.Ctr = None

        # temporal 3x3 over channel-stacked T frames
        self.time_mix = nn.Conv2d(T*C, C, 3, padding=1, bias=True)
        # gated residual
        self.beta = nn.Parameter(torch.zeros(1, C, 1, 1))
        self.norm = nn.GroupNorm(1, C)

    def forward(self, feats_stacked, prev_level=None):
        B, TC, H, W = feats_stacked.shape
        C, T = self.C, self.T
        frames = torch.chunk(feats_stacked, chunks=T, dim=1)
        ref = frames[self.central]

        processed = []
        transferred = [] if (self.use_coarse and self.shrink is not None) else None

        for i in range(T):
            f = frames[i]
            f = self.act(self.dw(f))
            f = self.act(self.pw(f))

            if self.use_coarse and prev_level is not None and prev_level[i] is not None:
                coarse = prev_level[i]
                if coarse.shape[-2:] != (H, W):
                    coarse = F.interpolate(coarse, size=(H, W), mode="bilinear", align_corners=False)
                f = self.act(self.coarse_mix(torch.cat([f, coarse], dim=1)))

            processed.append(f)

            if transferred is not None:
                up = F.interpolate(self.shrink(f), scale_factor=2.0, mode="bilinear", align_corners=False)
                transferred.append(up)

        fused = torch.cat(processed, dim=1)
        fused = self.norm(self.act(self.time_mix(fused)))

        out = ref + self.beta * fused
        return out, transferred


class DIPUNetTemporal(nn.Module):
    def __init__(
        self,
        num_input_channels=2,
        num_output_channels=3,
        num_channels_down=(16, 32, 64, 128, 128),
        num_channels_up=(16, 32, 64, 128, 128),
        num_channels_skip=(4, 4, 4, 4, 4),
        filter_size_down=3,
        filter_size_up=3,
        filter_skip_size=1,
        need_sigmoid=True,
        need_bias=True,
        pad="zero",
        upsample_mode="nearest",
        downsample_mode="stride",
        act_fun="LeakyReLU",
        need1x1_up=True,
        n_frames=5,
        use_coarse=True,
    ):
        super().__init__()
        self.num_channels_down = list(num_channels_down)
        self.num_channels_up = list(num_channels_up)
        self.num_channels_skip = list(num_channels_skip)
        self.n_scales = len(self.num_channels_down)
        assert self.n_scales == len(self.num_channels_up) == len(self.num_channels_skip)

        if not isinstance(filter_size_down, (list, tuple)):
            filter_size_down = [filter_size_down] * self.n_scales
        if not isinstance(filter_size_up, (list, tuple)):
            filter_size_up = [filter_size_up] * self.n_scales
        if not isinstance(upsample_mode, (list, tuple)):
            upsample_mode = [upsample_mode] * self.n_scales
        if not isinstance(downsample_mode, (list, tuple)):
            downsample_mode = [downsample_mode] * self.n_scales

        self.need_sigmoid = need_sigmoid
        self.need1x1_up = need1x1_up
        self.act = act(act_fun)
        self.n_frames = n_frames
        self.use_coarse = use_coarse
        self.central = n_frames // 2

        self.skip_convs = nn.ModuleList()
        self.down1 = nn.ModuleList()
        self.down2 = nn.ModuleList()
        self.bn_down1 = nn.ModuleList()
        self.bn_down2 = nn.ModuleList()

        self.temporal_skips = nn.ModuleList()

        self.up = nn.ModuleList()
        self.fuse_after_concat = nn.ModuleList()
        self.bn_fuse = nn.ModuleList()
        self.post1x1 = nn.ModuleList()
        self.bn_post1x1 = nn.ModuleList()

        self.stem = nn.Sequential(
            nn.Conv2d(num_input_channels, num_channels_down[0], 3, padding=1, bias=need_bias),
            nn.BatchNorm2d(num_channels_down[0]),
            act(act_fun),
        )

        in_ch = num_channels_down[0]

        for i in range(self.n_scales):
            if self.num_channels_skip[i] != 0:
                self.skip_convs.append(
                    conv(in_ch, self.num_channels_skip[i], filter_skip_size,
                            stride=1, pad=pad, bias=need_bias)
                )
            else:
                self.skip_convs.append(nn.Identity())

            self.down1.append(
                conv(in_ch, self.num_channels_down[i], filter_size_down[i],
                        stride=2, pad=pad, bias=need_bias, downsample_mode=downsample_mode[i])
            )
            self.bn_down1.append(nn.BatchNorm2d(self.num_channels_down[i]))

            self.down2.append(
                conv(self.num_channels_down[i], self.num_channels_down[i], filter_size_down[i],
                        stride=1, pad=pad, bias=need_bias)
            )
            self.bn_down2.append(nn.BatchNorm2d(self.num_channels_down[i]))

            self.temporal_skips.append(
                TemporalSkipFusionNoAlign(
                    C=(self.num_channels_skip[i] if self.num_channels_skip[i] != 0 else self.num_channels_down[i]),
                    T=self.n_frames,
                    use_coarse=self.use_coarse
                )
            )

            in_ch = self.num_channels_down[i]

        deepest_ch = self.num_channels_down[-1]
        self.bottleneck = nn.Sequential(
            nn.Conv2d(deepest_ch, deepest_ch, 3, padding=1, bias=need_bias),
            nn.BatchNorm2d(deepest_ch),
            self.act,
            nn.Conv2d(deepest_ch, deepest_ch, 3, padding=1, bias=need_bias),
            nn.BatchNorm2d(deepest_ch),
            self.act,
        )

        for i in range(self.n_scales):
            self.up.append(nn.Upsample(scale_factor=2, mode=upsample_mode[i], align_corners=False))
            skip_ch = self.num_channels_skip[i]
            if i == self.n_scales - 1:
                k = self.num_channels_down[i]
            else:
                k = self.num_channels_up[i + 1]
            
            skip_ch_eff = (self.num_channels_skip[i]
                   if self.num_channels_skip[i] != 0
                   else self.num_channels_down[i])
            
            self.fuse_after_concat.append(
                nn.Conv2d(skip_ch_eff + k, self.num_channels_up[i], filter_size_up[i], padding=filter_size_up[i] // 2, bias=need_bias)
            )
            self.bn_fuse.append(nn.BatchNorm2d(self.num_channels_up[i]))
            if self.need1x1_up:
                self.post1x1.append(nn.Conv2d(self.num_channels_up[i], self.num_channels_up[i], 1, bias=need_bias))
                self.bn_post1x1.append(nn.BatchNorm2d(self.num_channels_up[i]))
            else:
                self.post1x1.append(nn.Identity())
                self.bn_post1x1.append(nn.Identity())

        # head
        self.head = nn.Conv2d(self.num_channels_up[0], num_output_channels, 1, bias=need_bias)
        self.tail_act = nn.Sigmoid() if self.need_sigmoid else nn.Identity()

    def forward(self, x):
        if x.dim() == 4:
            x = x.unsqueeze(1)

        B, T, C, H, W = x.shape

        xb = x.view(B*T, C, H, W)
        xb = self.stem(xb)

        feats_btchw = []
        cur = xb
        for i in range(self.n_scales):
            cur = self.down1[i](cur);  cur = self.act(self.bn_down1[i](cur))
            cur = self.down2[i](cur);  cur = self.act(self.bn_down2[i](cur))
            feats_btchw.append(cur)                    # [B*T, C_i, H_i, W_i]

        feats = [f.view(B, T, f.shape[1], f.shape[2], f.shape[3]) for f in feats_btchw]

        skip_inputs = []

        if self.num_channels_skip[0] != 0:
            s0 = self.skip_convs[0](xb)
            skip_inputs.append(s0.view(B, T, s0.shape[1], s0.shape[2], s0.shape[3]))
        else:
            skip_inputs.append(xb.view(B, T, xb.shape[1], xb.shape[2], xb.shape[3]))

        for i in range(1, self.n_scales):
            src_btchw = feats_btchw[i-1]
            if self.num_channels_skip[i] != 0:
                si = self.skip_convs[i](src_btchw)
                skip_inputs.append(si.view(B, T, si.shape[1], si.shape[2], si.shape[3]))
            else:
                fi = feats[i-1]
                skip_inputs.append(fi)

        deepest_central = feats[-1][:, self.central]
        y = self.bottleneck(deepest_central)

        transferred = None
        for i in reversed(range(self.n_scales)):
            y = self.up[i](y)
            src = skip_inputs[i]
            s_stacked = src.view(B, T * src.shape[2], src.shape[3], src.shape[4])
            fused_skip, transferred = self.temporal_skips[i](s_stacked, transferred)

            if fused_skip.shape[-2:] != y.shape[-2:]:
                y = F.interpolate(y, size=fused_skip.shape[-2:], mode="bilinear", align_corners=False)
            y = torch.cat([fused_skip, y], dim=1)
            y = self.act(self.bn_fuse[i](self.fuse_after_concat[i](y)))
            y = self.act(self.bn_post1x1[i](self.post1x1[i](y)))

        out = self.head(y)
        out = self.tail_act(out)
        return out
    

def _flatten_conv_weight(w: torch.Tensor) -> torch.Tensor:
    return w.reshape(w.size(0), -1)

class SVDMonitor:
    def __init__(
        self,
        model: nn.Module,
        save_dir: Optional[str] = None,
        name_regex: Optional[str] = r"conv",
        log_every: int = 100,
        device_for_svd: Optional[torch.device] = torch.device("cpu"),
        full_matrices: bool = False,
        mode: str = "param",
        opfreq_input_shape: Optional[Tuple[int, int]] = None,
        save_UV: bool = True,
        max_print_svals: int = 10,
    ):
        self.model = model
        self.save_dir = save_dir
        self.log_every = int(log_every)
        self.device_for_svd = device_for_svd
        self.full_matrices = full_matrices
        self.mode = mode
        self.opfreq_input_shape = opfreq_input_shape
        self.save_UV = save_UV
        self.max_print_svals = max_print_svals

        if self.save_dir:
            os.makedirs(self.save_dir, exist_ok=True)

        self.layers: List[Tuple[str, nn.Conv2d]] = _find_conv2d_modules(model, name_regex=name_regex)

        self.init_w: Dict[str, torch.Tensor] = {}
        self.prev_w: Dict[str, torch.Tensor] = {}
        for name, m in self.layers:
            self.init_w[name] = m.weight.detach().clone()
            self.prev_w[name] = m.weight.detach().clone()

        self._step = 0

        if self.mode == "opfreq" and self.opfreq_input_shape is None:
            raise ValueError("For mode='opfreq', please set opfreq_input_shape=(H,W).")

    @torch.no_grad()
    def _svd_param_space(self, dW: torch.Tensor):
        A = _flatten_conv_weight(dW)  # C_out x (C_in*kH*kW)
        if self.device_for_svd is not None:
            A = A.to(self.device_for_svd)
        U, S, Vh = torch.linalg.svd(A, full_matrices=self.full_matrices)
        return U, S, Vh, float(A.norm('fro').cpu()), tuple(A.shape)

    @torch.no_grad()
    def _svd_operator_fft(self, kernel: torch.Tensor):
        C_out, C_in, kH, kW = kernel.shape
        H, W = self.opfreq_input_shape
        
        K = torch.fft.fft2(kernel, s=(H, W), dim=(-2, -1))
        Ku = K.permute(2, 3, 0, 1).reshape(-1, C_out, C_in)
        S = torch.linalg.svdvals(Ku)
        return S

    def _format_svals(self, S: torch.Tensor) -> str:
        s = S.detach().cpu()
        return ", ".join(f"{float(x):.4g}" for x in s)

    @torch.no_grad()
    def log_if_due(self, cumulative: bool = True):
        self._step += 1
        if self._step % self.log_every != 0:
            return

        print(f"\n[SVDMonitor] step={self._step} mode={self.mode} cumulative={cumulative}")
        new_prev_cpu = {}

        for name, m in self.layers:
            W_cpu = m.weight.detach().cpu()
            new_prev_cpu[name] = W_cpu.clone()

            base_cpu = self.init_w[name] if cumulative else self.prev_w[name]

            dW_cpu = W_cpu - base_cpu

            if self.mode == "param":
                A = dW_cpu.reshape(dW_cpu.size(0), -1)
                U, S, Vh = torch.linalg.svd(A, full_matrices=self.full_matrices)
                frob = float(A.norm('fro')); shape = tuple(A.shape)

                s_str = ", ".join(f"{float(x):.4g}" for x in S)
                print(f"  {name:>40s} | ΔW Fro={frob:.4g} | A.shape={shape} | S: [{s_str}]")

                if self.save_dir:
                    path = os.path.join(self.save_dir, f"svd_step{self._step:06d}_{name.replace('.', '_')}.pt")
                    payload = {"layer": name, "step": self._step, "mode": self.mode,
                            "cumulative": cumulative, "S": S,
                            "frob": frob, "A_shape": shape}
                    if self.save_UV:
                        payload["U"] = U; payload["Vh"] = Vh
                    torch.save(payload, path)

            elif self.mode == "opfreq":
                Sfreq = self._svd_operator_fft(W_cpu)
                svals = Sfreq.reshape(-1)
                print(f"  {name:>40s} | FFT-op S mean={float(svals.mean()):.4g}, max={float(svals.max()):.4g} | (#freqs={svals.numel()})")
                if self.save_dir:
                    path = os.path.join(self.save_dir, f"svdop_step{self._step:06d}_{name.replace('.', '_')}.pt")
                    torch.save({"layer": name, "step": self._step, "mode": self.mode, "S_freq": Sfreq}, path)
            else:
                raise ValueError(f"Unknown mode: {self.mode}")

        self.prev_w = new_prev_cpu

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
            base = _strip_trailing_index(qname)  # unique, stable key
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