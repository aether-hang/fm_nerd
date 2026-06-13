import numpy as np
import torch
import copy
import time
import os
from tqdm import tqdm
from torch import nn
from torchvision.utils import save_image

from .siren_film import SharedConditionalSiren
from .dct_utils import extract_dct_code, dct_2d
from .diffusion import LatentDiffusionModel


def save_and_print(log_path, msg):
    if not os.path.isfile(log_path):
        f = open(log_path, "w")
        f.write(str(time.strftime("[%Y-%m-%d %H:%M:%S]", time.localtime())))
        f.write("\n")
        f.close()
    f = open(log_path, "a")
    f.write(str(msg))
    f.write("\n")
    f.close()
    print(msg)


class FMNeRD:
    def __init__(self, args):
        self.args = args
        self.log_path = self.args.log_path
        self.channel = self.args.channel
        self.num_classes = self.args.num_classes
        self.im_size = self.args.im_size
        self.device = self.args.device
        self.ipc = self.args.ipc

        self.dim_in = self.args.dim_in
        self.num_layers = self.args.num_layers
        self.layer_size = self.args.layer_size
        self.dim_out = self.args.dim_out
        self.w0_initial = self.args.w0_initial
        self.w0 = self.args.w0
        self.lr_nf = self.args.lr_nf
        self.epochs_init = self.args.epochs_init
        self.lr_nf_init = self.args.lr_nf_init

        self.code_dim = self.args.code_dim if self.args.code_dim is not None else 64
        self.num_frequencies = self.args.num_frequencies if self.args.num_frequencies is not None else 10
        self.modulate_every = self.args.modulate_every if self.args.modulate_every is not None else 1
        self.budget_beta = self.args.budget_beta if self.args.budget_beta is not None else 0.7
        self.diffusion_timesteps = self.args.diffusion_timesteps if self.args.diffusion_timesteps is not None else 1000
        self.diffusion_hidden_dims = getattr(self.args, 'diffusion_hidden_dims', [256, 256, 256])
        self.stage1_epochs = self.args.stage1_epochs if self.args.stage1_epochs is not None else 5000
        self.stage1_lr = self.args.stage1_lr if self.args.stage1_lr is not None else 1e-4
        self.lr_code = self.args.lr_code if self.args.lr_code is not None else 1e-3

        self.is_3d = len(self.im_size) == 3
        self.dist = torch.cuda.device_count() > 1

        nf_temp = SharedConditionalSiren(
            dim_in=self.dim_in, dim_hidden=self.layer_size, dim_out=self.dim_out,
            num_layers=self.num_layers, w0_initial=self.w0_initial, w0=self.w0,
            code_dim=self.code_dim, num_frequencies=self.num_frequencies,
            modulate_every=self.modulate_every
        )

        if self.is_3d:
            total_budget = self.num_classes * self.ipc * self.channel * self.im_size[0] * self.im_size[1] * self.im_size[2]
        else:
            total_budget = self.num_classes * self.ipc * self.channel * self.im_size[0] * self.im_size[1]

        renderer_budget = int(self.budget_beta * total_budget)
        prior_budget = total_budget - renderer_budget

        if self.args.dipc > 0:
            self.num_per_class = self.args.dipc
            self.code_budget_per_instance = prior_budget // (self.num_classes * self.num_per_class)
        else:
            self.num_per_class = int(prior_budget / (self.num_classes * self.code_dim))
            self.code_budget_per_instance = self.code_dim

        if self.num_per_class < 1:
            self.num_per_class = 1
            self.code_budget_per_instance = max(prior_budget // self.num_classes, self.code_dim)

        self.code_dim = max(min(self.code_dim, self.code_budget_per_instance), 4)

        del nf_temp

    def init(self, data_real, labels_real, indices_class):
        save_and_print(self.log_path, "=" * 50 + "\n FMNeRD Initialization")

        self._init_coordinates()

        self.shared_siren = SharedConditionalSiren(
            dim_in=self.dim_in, dim_hidden=self.layer_size, dim_out=self.dim_out,
            num_layers=self.num_layers, w0_initial=self.w0_initial, w0=self.w0,
            code_dim=self.code_dim, num_frequencies=self.num_frequencies,
            modulate_every=self.modulate_every
        ).to(self.device)

        save_and_print(self.log_path, f"Shared SIREN parameters: {sum(p.numel() for p in self.shared_siren.parameters())}")

        self.low_freq_codes = nn.ParameterList()

        save_and_print(self.log_path, f"Extracting DCT codes (code_dim={self.code_dim}) per class...")

        for c in range(self.num_classes):
            indices = np.random.permutation(indices_class[c])[:self.num_per_class]
            class_data = data_real[indices]

            codes = self._extract_codes_from_batch(class_data)

            codes_tensor = torch.stack(codes, dim=0)
            codes_mean = codes_tensor.mean(dim=0, keepdim=True)
            codes_std = codes_tensor.std(dim=0, keepdim=True).clamp(min=1e-5)

            codes_init = codes_mean + 0.1 * codes_std * torch.randn_like(codes_tensor)
            param = nn.Parameter(codes_init.to(self.device), requires_grad=True)
            self.low_freq_codes.append(param)

            save_and_print(self.log_path, f"  Class {c}: {self.num_per_class} codes, dim={self.code_dim}")

        self.label_syn = torch.tensor(
            [np.ones(self.num_per_class) * i for i in range(self.num_classes)],
            requires_grad=False, device=self.device
        ).view(-1).long()

        self._init_diffusion_model(data_real, indices_class)

        siren_params = list(self.shared_siren.parameters())
        code_params = [p for p in self.low_freq_codes.parameters()]
        self.optimizer = torch.optim.Adam([
            {'params': siren_params, 'lr': self.lr_nf},
            {'params': code_params, 'lr': self.lr_code}
        ])

        self.show_budget()

    def _extract_codes_from_batch(self, batch_data):
        if self.is_3d:
            reduced = batch_data.mean(dim=1, keepdim=True)
            reduced = reduced.mean(dim=2, keepdim=True)
        elif self.channel == 3:
            reduced = batch_data.mean(dim=1, keepdim=True)
        else:
            reduced = batch_data

        codes = []
        for i in range(len(reduced)):
            img_2d = reduced[i]
            if img_2d.dim() == 3:
                img_2d = img_2d.squeeze(0)
            code = extract_dct_code(img_2d.unsqueeze(0), self.code_dim)
            codes.append(code.squeeze(0))
        return codes

    def _init_coordinates(self):
        if self.is_3d:
            D1, D2, D3 = self.im_size
            z = torch.linspace(-1, 1, D1, device=self.device)
            y = torch.linspace(-1, 1, D2, device=self.device)
            x = torch.linspace(-1, 1, D3, device=self.device)
            grid_z, grid_y, grid_x = torch.meshgrid(z, y, x, indexing='ij')
            self.coord = torch.stack([grid_x, grid_y, grid_z], dim=-1)
            self.coord_flat = self.coord.reshape(-1, 3)
        else:
            H, W = self.im_size
            y = torch.linspace(-1, 1, H, device=self.device)
            x = torch.linspace(-1, 1, W, device=self.device)
            grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
            self.coord = torch.stack([grid_x, grid_y], dim=-1)
            self.coord_flat = self.coord.reshape(-1, 2)

    def _init_diffusion_model(self, data_real, indices_class):
        save_and_print(self.log_path, "=" * 50 + "\n Stage 1: Pre-training Latent Diffusion Model")

        all_codes = []
        for c in range(self.num_classes):
            indices = indices_class[c]
            class_data = data_real[indices]
            codes = self._extract_codes_from_batch(class_data)
            all_codes.extend(codes)

        all_codes = torch.stack(all_codes, dim=0)
        code_mean = all_codes.mean(dim=0)
        code_std = all_codes.std(dim=0).clamp(min=1e-5)
        all_codes = (all_codes - code_mean) / code_std

        self.register_buffer('code_mean', code_mean)
        self.register_buffer('code_std', code_std)

        self.diffusion_model = LatentDiffusionModel(
            code_dim=self.code_dim,
            hidden_dims=self.diffusion_hidden_dims,
            num_timesteps=self.diffusion_timesteps
        ).to(self.device)

        optimizer = torch.optim.Adam(self.diffusion_model.parameters(), lr=self.stage1_lr)
        batch_size = min(256, len(all_codes))

        save_and_print(self.log_path, f"Training Diffusion Model on {len(all_codes)} codes for {self.stage1_epochs} epochs...")

        for epoch in tqdm(range(self.stage1_epochs)):
            idx = torch.randperm(len(all_codes))[:batch_size]
            batch = all_codes[idx].to(self.device)
            loss = self.diffusion_model.denoising_loss(batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if (epoch + 1) % 1000 == 0:
                save_and_print(self.log_path, f"  Stage1 Epoch {epoch + 1}/{self.stage1_epochs}, Loss: {loss.item():.6f}")

        save_and_print(self.log_path, "Stage 1 completed.")

    def register_buffer(self, name, tensor):
        setattr(self, name, tensor)

    def generate_codes(self, batch_size, use_diffusion=True):
        if use_diffusion and hasattr(self, 'diffusion_model'):
            raw_codes = self.diffusion_model.sample(batch_size, self.device, num_inference_steps=50)
            codes = raw_codes * self.code_std + self.code_mean
        else:
            codes = []
            for c in range(self.num_classes):
                class_codes = self.low_freq_codes[c]
                n_per_class = batch_size // self.num_classes
                indices = torch.randint(0, len(class_codes), (n_per_class,), device=self.device)
                codes.append(class_codes[indices])
            codes = torch.cat(codes, dim=0)
            if len(codes) < batch_size:
                extra = torch.randn(batch_size - len(codes), self.code_dim, device=self.device) * 0.1
                codes = torch.cat([codes, extra], dim=0)
        return codes

    def get(self, indices=None, need_copy=False):
        if not hasattr(indices, '__iter__'):
            indices = range(len(self.label_syn))

        indices = list(indices)
        batch_size = len(indices)

        codes = []
        for idx in indices:
            c = idx // self.num_per_class
            i = idx % self.num_per_class
            codes.append(self.low_freq_codes[c][i].unsqueeze(0))
        codes = torch.cat(codes, dim=0)

        coords_batch = self.coord_flat.unsqueeze(0).expand(batch_size, -1, -1)

        rendered = self.shared_siren(coords_batch, codes)

        if self.is_3d:
            D1, D2, D3 = self.im_size
            data_syn = rendered.reshape(batch_size, D1, D2, D3, self.dim_out).permute(0, 4, 1, 2, 3)
            if self.dim_out == 1 and self.channel == 1:
                pass
            elif self.channel == 1 and self.dim_out == 3:
                data_syn = data_syn.mean(dim=1, keepdim=True)
            elif self.channel == 3 and self.dim_out == 1:
                data_syn = data_syn.expand(-1, 3, -1, -1, -1)
        else:
            H, W = self.im_size
            data_syn = rendered.reshape(batch_size, H, W, self.dim_out).permute(0, 3, 1, 2)
            if self.channel == 1 and self.dim_out == 3:
                data_syn = data_syn.mean(dim=1, keepdim=True)
            elif self.channel == 3 and self.dim_out == 1:
                data_syn = data_syn.expand(-1, 3, -1, -1)

        if need_copy:
            data_syn = copy.deepcopy(data_syn.detach())

        labels_syn = self.label_syn[indices]
        if need_copy:
            labels_syn = copy.deepcopy(labels_syn.detach())

        return data_syn, labels_syn

    def optim_zero_grad(self):
        self.optimizer.zero_grad()

    def optim_step(self):
        self.optimizer.step()

    def show_budget(self):
        save_and_print(self.log_path, '=' * 50)
        if self.is_3d:
            total_budget = self.num_classes * self.ipc * self.channel * self.im_size[0] * self.im_size[1] * self.im_size[2]
        else:
            total_budget = self.num_classes * self.ipc * self.channel * self.im_size[0] * self.im_size[1]
        save_and_print(self.log_path, f"Allowed Budget Size: {total_budget}")

        siren_params = sum(p.numel() for p in self.shared_siren.parameters())
        code_params = sum(p.numel() for p in self.low_freq_codes.parameters())
        used = siren_params + code_params
        save_and_print(self.log_path, f"Utilized Budget Size: {used}")
        save_and_print(self.log_path, f"  Shared SIREN: {siren_params}")
        save_and_print(self.log_path, f"  Low-freq Codes: {code_params}")
        save_and_print(self.log_path, f"  Code dim: {self.code_dim}")
        save_and_print(self.log_path, f"  Instances per class: {self.num_per_class}")

        data, _ = self.get(need_copy=True)
        save_and_print(self.log_path, f"Decode condensed data: {data.shape}")
        del data

        start = time.time()
        self.get(indices=[0])
        single_time = time.time() - start
        save_and_print(self.log_path, f"Single instance retrieval time: {single_time:.5f}")
        save_and_print(self.log_path, '=' * 50)

    def save(self, name, auxiliary=None):
        save_data = {
            "siren_state": {k: copy.deepcopy(v.to("cpu")) for k, v in self.shared_siren.state_dict().items()},
            "codes": [copy.deepcopy(p.data.to("cpu")) for p in self.low_freq_codes],
            "label": copy.deepcopy(self.label_syn.detach().to("cpu")),
        }
        if hasattr(self, 'diffusion_model'):
            save_data["diffusion_state"] = {k: copy.deepcopy(v.to("cpu")) for k, v in self.diffusion_model.state_dict().items()}
            save_data["code_mean"] = copy.deepcopy(self.code_mean.to("cpu"))
            save_data["code_std"] = copy.deepcopy(self.code_std.to("cpu"))
        if type(auxiliary) == dict:
            save_data.update(auxiliary)
        torch.save(save_data, f"{self.args.save_path}/{name}")
        save_and_print(self.log_path, f"Saved at {self.args.save_path}/{name}")
