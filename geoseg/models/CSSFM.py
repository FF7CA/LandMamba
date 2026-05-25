import torch
import torch.nn as nn
import torch.nn.functional as F

class CrossScaleShallowFusionModule(nn.Module):

    def __init__(self, channels: int, reduction: int = 4):
        super().__init__()

        self.upsample = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True)
        )
        
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        mid_channels = max(8, channels // reduction)
        self.fc_low = nn.Sequential(
            nn.Conv2d(channels, mid_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, channels, kernel_size=1, bias=False)
        )
        self.fc_high = nn.Sequential(
            nn.Conv2d(channels, mid_channels, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, channels, kernel_size=1, bias=False)
        )

        self.scale = channels ** -0.5

        self.spatial_gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, 1, kernel_size=3, padding=1, bias=False),
            nn.Sigmoid()
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def _channel_cross_attention(self, low_desc: torch.Tensor, high_desc: torch.Tensor):

        B, C, _, _ = low_desc.shape
        low_vec = low_desc.view(B, C, 1)
        high_vec = high_desc.view(B, C, 1)
        
        weight = torch.matmul(low_vec, high_vec.transpose(1, 2)) * self.scale
        weight = F.softmax(weight, dim=-1)  
        
        low_refined = torch.matmul(weight, low_vec).view(B, C, 1, 1)
        high_refined = torch.matmul(weight.transpose(1, 2), high_vec).view(B, C, 1, 1)
        
        return torch.sigmoid(low_refined), torch.sigmoid(high_refined)

    def forward(self, feat_low: torch.Tensor, feat_high: torch.Tensor) -> torch.Tensor:

        feat_high_up = self.upsample(feat_high)

        low_desc = self.fc_low(self.global_pool(feat_low))
        high_desc = self.fc_high(self.global_pool(feat_high_up))

        low_weight, high_weight = self._channel_cross_attention(low_desc, high_desc)

        feat_low_mod = feat_low * low_weight
        feat_high_mod = feat_high_up * high_weight
        concat_feat = torch.cat([feat_low_mod, feat_high_mod], dim=1)
        spatial_mask = self.spatial_gate(concat_feat) # [B, 1, H, W]
        fused_feat = feat_low_mod + spatial_mask * feat_high_mod

        out = self.fuse(fused_feat)
        
        return out