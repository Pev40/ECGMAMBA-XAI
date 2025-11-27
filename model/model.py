import torch
import torch.nn as nn
import torch.nn.functional as F
# Importación necesaria para el alto rendimiento
# Asegúrese de que mamba-ssm esté instalado
try:
    from mamba_ssm import Mamba
except ImportError:
    print("WARNING: mamba-ssm library not found. The MambaBlock will fail.")
    # Implementación dummy para evitar crash si no está instalada
    class Mamba(nn.Module):
        def __init__(self, *args, **kwargs): super().__init__(); print("Using Dummy Mamba"); self.d_model = kwargs.get('d_model'); self.linear = nn.Linear(self.d_model, self.d_model)
        def forward(self, x): return self.linear(x)


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        input_dtype = x.dtype
        variance = x.to(torch.float32).pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return (self.weight * x).to(input_dtype)

"""class MambaBlock(nn.Module):
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = expand * d_model
        self.dt_rank = (d_model + 15) // 16

        self.in_proj = nn.Linear(d_model, self.d_inner * 2, bias=False)

        self.conv1d = nn.Conv1d(in_channels=self.d_inner, out_channels=self.d_inner, 
                                kernel_size=d_conv, groups=self.d_inner, bias=True, padding=d_conv-1)

        self.x_proj = nn.Linear(self.d_inner, self.dt_rank + self.d_state * 2, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True)

        self.A_log = nn.Parameter(torch.log(torch.arange(1, self.d_state + 1, dtype=torch.float32)).repeat(self.d_inner, 1))
        self.A_log._no_weight_decay = True

        self.D = nn.Parameter(torch.ones(self.d_inner))
        self.D._no_weight_decay = True

        self.out_proj = nn.Linear(self.d_inner, d_model, bias=False)

    def forward(self, x):
        B, L, D = x.shape

        xz = self.in_proj(x)
        x, z = xz.split(self.d_inner, dim=2)

        x_conv = x.transpose(1, 2)
        x_conv = F.silu(self.conv1d(x_conv)[:, :, :L])
        x_conv = x_conv.transpose(1, 2)

        dtbc = self.x_proj(x_conv)
        dt, B_param, C = torch.split(dtbc, [self.dt_rank, self.d_state, self.d_state], dim=-1)

        dt = self.dt_proj(dt)
        dt = F.softplus(dt)

        A = -torch.exp(self.A_log)

        y = torch.zeros(B, L, self.d_inner, device=x.device)
        h = torch.zeros(B, self.d_inner, self.d_state, device=x.device, dtype=torch.float32)

        x_conv = x_conv.float()
        dt = dt.float()
        B_param = B_param.float()
        C = C.float()
        A = A.float()

        for t in range(L):
            h = h * torch.exp(dt[:, t].unsqueeze(-1) * A) + x_conv[:, t].unsqueeze(-1) * B_param[:, t].unsqueeze(1)
            y[:, t] = (h * C[:, t].unsqueeze(1)).sum(-1)

        y = y + self.D * x_conv
        y = y * F.silu(z)

        out = self.out_proj(y.to(xz.dtype))
        return out
"""
class MambaBlock(nn.Module):
    """
    Bloque Mamba optimizado usando la librería mamba-ssm.
    Esta capa maneja internamente el Conv1D, la proyección a A, B, C, Delta, 
    el Selective Scan Paralelo, el gating, y la proyección final (out_proj).
    """
    def __init__(self, d_model: int, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.d_model = d_model
        
        # Uso del módulo Mamba optimizado
        self.mamba = Mamba(
            d_model=d_model,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            # bias=False es el valor por defecto en Mamba original.
            # RMSNorm se aplica externamente en ECGMambaEncoder
        )

    def forward(self, x):
        # La capa Mamba toma el tensor (B, L, D) y produce (B, L, D)
        return self.mamba(x)


class ECGMambaEncoder(nn.Module):
    def __init__(self, d_model: int, n_layers: int, d_state: int, d_conv: int, expand: int):
        super().__init__()
        # Estructura correcta: RMSNorm -> MambaBlock -> Residual
        self.layers = nn.ModuleList([
            nn.Sequential(RMSNorm(d_model), MambaBlock(d_model, d_state, d_conv, expand)) 
            for _ in range(n_layers)
        ])

    def forward(self, x):
        for layer in self.layers:
            norm, block = layer
            # Estándar Mamba/Transformer: x = residual + block(norm(x))
            residual = x
            x = norm(x)
            delta = block(x)
            x = residual + delta
        return x
        

class LeadFusion(nn.Module):
    def __init__(self, d_model: int, num_leads: int = 12):
        super().__init__()
        self.ffn = nn.Sequential(
            nn.Linear(d_model, 2 * d_model),
            nn.ReLU(),
            nn.Linear(2 * d_model, d_model)
        )
        r = num_leads  # Down-scaling to 1
        self.se_fc1 = nn.Linear(num_leads, num_leads // r)
        self.se_fc2 = nn.Linear(num_leads // r, num_leads)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        # x: (B, 12, d_model)
        
        # FFN for temporal enrichment
        x_ffn = self.ffn(x)
        
        # SE for spatial attention
        # Temporal squeeze: mean over d_model -> (B, 12)
        w = x_ffn.mean(dim=2)
        
        # Excitation: downscale and upscale
        w = self.se_fc1(w)  # (B, 1)
        w = F.relu(w)
        w = self.se_fc2(w)  # (B, 12)
        w = self.sigmoid(w)
        
        # Scale: (B, 12, 1) * (B, 12, d_model)
        x_out = x_ffn * w.unsqueeze(-1)
        return x_out

class S2M2ECG(nn.Module):
    def __init__(self, num_classes: int, seq_len: int = 2500, num_leads: int = 12, patch_size: int = 25, 
                 d_model: int = 192, n_layers: int = 12, d_state: int = 16, d_conv: int = 4, expand: int = 2):
        super().__init__()
        self.num_leads = num_leads
        self.patch_size = patch_size
        self.num_patches = seq_len // patch_size
        self.d_model = d_model

        self.patch_embed = nn.Linear(patch_size, d_model)
        self.cls_token = nn.Parameter(torch.randn(1, 1, d_model))  # Shared for start and end
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches + 2, d_model))  # +2 for start and end CLS

        self.encoders_fwd = nn.ModuleList([ECGMambaEncoder(d_model, n_layers, d_state, d_conv, expand) for _ in range(num_leads)])
        self.encoders_bwd = nn.ModuleList([ECGMambaEncoder(d_model, n_layers, d_state, d_conv, expand) for _ in range(num_leads)])

        self.lead_fusion = LeadFusion(d_model * 2, num_leads)  # *2 due to concat of bi-dir CLS

        self.head_linear1 = nn.Linear(d_model * 2, 64)  # *2 for concat
        self.head_bn = nn.BatchNorm1d(64)
        self.head_relu = nn.ReLU()
        self.head_linear2 = nn.Linear(num_leads * 64, num_classes)

    def forward(self, x):
        # x: (B, num_leads, seq_len)
        B = x.shape[0]

        lead_features = []
        for i in range(self.num_leads):
            lead_x = x[:, i, :]  # (B, seq_len)

            # Patchify
            patches = lead_x.unfold(1, self.patch_size, self.patch_size)  # (B, num_patches, patch_size)
            embed = self.patch_embed(patches)  # (B, num_patches, d_model)

            cls_start = self.cls_token.expand(B, -1, -1)
            cls_end = self.cls_token.expand(B, -1, -1)
            embed = torch.cat([cls_start, embed, cls_end], dim=1)  # (B, num_patches + 2, d_model)
            embed += self.pos_embed

            # Forward pass
            out_forward = self.encoders_fwd[i](embed)
            fwd_cls = out_forward[:, 0, :]  # Aggregated forward

            # Backward pass
            embed_rev = embed.flip(1)  # cls_end now at start
            out_reverse = self.encoders_bwd[i](embed_rev)
            bwd_cls = out_reverse[:, 0, :]  # Aggregated backward on original

            # Concat bi-dir CLS
            cls_feat = torch.cat([fwd_cls, bwd_cls], dim=-1)  # (B, 2 * d_model)

            lead_features.append(cls_feat)

        features = torch.stack(lead_features, dim=1)  # (B, 12, 2 * d_model)

        fused = self.lead_fusion(features)  # (B, 12, 2 * d_model)

        # Classifying head
        out = self.head_linear1(fused)  # (B, 12, 64)
        # BN on features (64)
        out = out.transpose(1, 2)  # (B, 64, 12)
        out = self.head_bn(out)  # BN1d(64) normalizes over B and 12 (treated as length)
        out = out.transpose(1, 2)  # (B, 12, 64)
        out = self.head_relu(out)
        out = out.reshape(B, -1)  # (B, 12 * 64)
        out = self.head_linear2(out)  # (B, num_classes)

        return out