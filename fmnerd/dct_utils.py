import torch
import numpy as np


def _get_frequency_order(H, W):
    rows, cols = torch.meshgrid(
        torch.arange(H), torch.arange(W), indexing='ij'
    )
    freqs = rows.float() + cols.float()
    _, indices = freqs.reshape(-1).sort()
    return indices


def dct_2d(image):
    N = image.shape[-1]
    n = torch.arange(N, device=image.device, dtype=torch.float32)
    k = n.unsqueeze(0)
    cos = torch.cos((torch.pi / N) * (n.unsqueeze(1) + 0.5) * k)
    cos[0, :] *= 1.0 / torch.sqrt(torch.tensor(2.0, device=image.device))
    cos *= torch.sqrt(torch.tensor(2.0 / N, device=image.device))
    coeff_h = torch.einsum('...ij,jk->...ik', image, cos)
    coeff = torch.einsum('...ij,jk->...ik', coeff_h.transpose(-1, -2), cos).transpose(-1, -2)
    return coeff


def idct_2d(coeff):
    N = coeff.shape[-1]
    n = torch.arange(N, device=coeff.device, dtype=torch.float32)
    k = n.unsqueeze(0)
    cos = torch.cos((torch.pi / N) * k * (n.unsqueeze(1) + 0.5))
    cos[0, :] *= 1.0 / torch.sqrt(torch.tensor(2.0, device=coeff.device))
    cos *= torch.sqrt(torch.tensor(2.0 / N, device=coeff.device))
    out_h = torch.einsum('...ij,jk->...ik', coeff, cos.transpose(-1, -2))
    out = torch.einsum('...ij,jk->...ik', out_h.transpose(-1, -2), cos.transpose(-1, -2)).transpose(-1, -2)
    return out


def extract_dct_code(image, code_dim):
    coeff = dct_2d(image)
    B, H, W = coeff.shape
    coeff_flat = coeff.reshape(B, -1)
    freq_order = _get_frequency_order(H, W).to(image.device)
    code = coeff_flat[:, freq_order[:code_dim]]
    return code


def decode_from_dct(code, H, W):
    B = code.shape[0]
    code_dim = code.shape[1]
    coeff_flat = torch.zeros(B, H * W, device=code.device, dtype=code.dtype)
    freq_order = _get_frequency_order(H, W).to(code.device)
    coeff_flat[:, freq_order[:code_dim]] = code
    coeff = coeff_flat.reshape(B, H, W)
    image = idct_2d(coeff)
    return image


def compute_evr_mask(images, variance_threshold=0.95):
    coeffs = []
    for i in range(len(images)):
        coeff = dct_2d(images[i].unsqueeze(0))
        coeffs.append(coeff.reshape(-1))
    coeffs = torch.stack(coeffs, dim=0)
    variances = torch.var(coeffs, dim=0)
    sorted_indices = torch.argsort(variances, descending=True)
    sorted_vars = variances[sorted_indices]
    cumsum = torch.cumsum(sorted_vars, dim=0)
    total_var = cumsum[-1]
    n_components = torch.searchsorted(cumsum, total_var * variance_threshold) + 1
    evr_mask = sorted_indices[:n_components]
    return evr_mask, n_components.item()


def dct_3d(video):
    C, T, H, W = video.shape
    coeff_t = dct_2d(video.permute(0, 2, 3, 1).reshape(-1, T)).reshape(C, H, W, T).permute(0, 3, 1, 2)
    coeff_xy = dct_2d(coeff_t.reshape(-1, H, W)).reshape(C, T, H, W)
    return coeff_xy


def idct_3d(coeff):
    C, T, H, W = coeff.shape
    out_xy = idct_2d(coeff.reshape(-1, H, W)).reshape(C, T, H, W)
    out_t = idct_2d(out_xy.permute(0, 2, 3, 1).reshape(-1, T)).reshape(C, H, W, T).permute(0, 3, 1, 2)
    return out_t
