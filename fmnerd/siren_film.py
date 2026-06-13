import torch
import torch.nn as nn
from math import sqrt


class PositionalEncoding(nn.Module):
    def __init__(self, num_frequencies=10, include_input=True):
        super().__init__()
        self.num_frequencies = num_frequencies
        self.include_input = include_input

    def forward(self, x):
        out = [x] if self.include_input else []
        for i in range(self.num_frequencies):
            freq = 2 ** i * torch.pi
            out.append(torch.sin(freq * x))
            out.append(torch.cos(freq * x))
        return torch.cat(out, dim=-1)


class Sine(nn.Module):
    def __init__(self, w0=1.):
        super().__init__()
        self.w0 = w0

    def forward(self, x):
        return torch.sin(self.w0 * x)


class FiLMLayer(nn.Module):
    def __init__(self, dim_in, dim_out, w0=30., c=6., is_first=False,
                 use_bias=True, activation=None):
        super().__init__()
        self.dim_in = dim_in
        self.is_first = is_first

        self.linear = nn.Linear(dim_in, dim_out, bias=use_bias)

        w_std = (1 / dim_in) if self.is_first else (sqrt(c / dim_in) / w0)
        nn.init.uniform_(self.linear.weight, -w_std, w_std)
        if use_bias:
            nn.init.uniform_(self.linear.bias, -w_std, w_std)

        self.activation = Sine(w0) if activation is None else activation

    def forward(self, x, gamma=None, beta=None):
        out = self.linear(x)
        if gamma is not None and beta is not None:
            out = gamma * out + beta
        out = self.activation(out)
        return out


class ModulationNetwork(nn.Module):
    def __init__(self, code_dim, hidden_dims, init_scale=0.01):
        super().__init__()
        layers = []
        in_dim = code_dim
        for hd in hidden_dims:
            layers.append(nn.Linear(in_dim, hd))
            layers.append(nn.ReLU())
            in_dim = hd
        layers.append(nn.Linear(in_dim, sum(hidden_dims) * 2))
        self.net = nn.Sequential(*layers)
        self.hidden_dims = hidden_dims

        nn.init.normal_(self.net[-1].weight, std=init_scale)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, code):
        params = self.net(code)
        gamma_list = []
        beta_list = []
        start = 0
        for hd in self.hidden_dims:
            end = start + hd
            gamma = params[:, start:end]
            beta = params[:, end + sum(self.hidden_dims) - hd:end + sum(self.hidden_dims)]
            gamma_list.append(gamma)
            beta_list.append(beta)
            start = end
        return gamma_list, beta_list


class SharedConditionalSiren(nn.Module):
    def __init__(self, dim_in, dim_hidden, dim_out, num_layers,
                 w0=30., w0_initial=30., code_dim=64,
                 num_frequencies=10, use_bias=True, final_activation=None,
                 modulate_every=2):
        super().__init__()
        self.dim_in = dim_in
        self.dim_hidden = dim_hidden
        self.num_layers = num_layers
        self.modulate_every = modulate_every
        self.code_dim = code_dim

        self.pos_enc = PositionalEncoding(num_frequencies=num_frequencies)
        self.pe_dim = dim_in * (2 * num_frequencies + 1)

        self.layers = nn.ModuleList()
        self.modulate_indices = []

        for ind in range(num_layers):
            is_first = ind == 0
            layer_w0 = w0_initial if is_first else w0
            layer_dim_in = self.pe_dim if is_first else dim_hidden

            layer = FiLMLayer(
                dim_in=layer_dim_in,
                dim_out=dim_hidden,
                w0=layer_w0,
                use_bias=use_bias,
                is_first=is_first
            )
            self.layers.append(layer)

            if (ind + 1) % modulate_every == 0 or ind == num_layers - 1:
                self.modulate_indices.append(ind)

        final_activation = nn.Identity() if final_activation is None else final_activation
        self.last_layer = FiLMLayer(
            dim_in=dim_hidden, dim_out=dim_out, w0=w0,
            use_bias=use_bias, activation=final_activation
        )

        self.num_modulated = len(self.modulate_indices)
        hidden_dims = [dim_hidden] * self.num_modulated
        self.mod_net = ModulationNetwork(code_dim=code_dim, hidden_dims=hidden_dims)

    def forward(self, coords, codes):
        B, N, D = coords.shape
        coords_flat = coords.reshape(-1, D)
        pe = self.pos_enc(coords_flat)

        gamma_list, beta_list = self.mod_net(codes)

        h = pe
        mod_idx = 0
        for i, layer in enumerate(self.layers):
            if i in self.modulate_indices:
                gamma = gamma_list[mod_idx].unsqueeze(1).expand(-1, N, -1).reshape(-1, self.dim_hidden)
                beta = beta_list[mod_idx].unsqueeze(1).expand(-1, N, -1).reshape(-1, self.dim_hidden)
                mod_idx += 1
            else:
                gamma = None
                beta = None
            h = layer(h, gamma, beta)

        out = self.last_layer(h)
        return out
