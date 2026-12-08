import timm
import torch
from torch import nn
from torch.nn import functional as F


def up(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class ConvBNReLU(nn.Sequential):
    def __init__(self, cin, cout, k=3, d=1):
        super().__init__(
            nn.Conv2d(cin, cout, k, padding=(k - 1) // 2 * d, dilation=d, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )


class CaEBlock(nn.Module):
    def __init__(self, dim, rates=(1, 3, 5), depthwise=True):
        super().__init__()
        groups = dim if depthwise else 1
        self.branches = nn.ModuleList(
            nn.Conv2d(dim, dim, 3, padding=r, dilation=r, groups=groups)
            for r in rates
        )
        self.fuse = nn.Conv2d(dim * len(rates), dim, 1)
        self.act = nn.GELU()
        nn.init.zeros_(self.fuse.weight)
        nn.init.zeros_(self.fuse.bias)

    def forward(self, x):
        channels_first = x.permute(0, 3, 1, 2).contiguous()
        features = torch.cat([branch(channels_first) for branch in self.branches], 1)
        return x + self.act(self.fuse(features)).permute(0, 2, 3, 1)


class SwinCaEEncoder(nn.Module):
    def __init__(self, name, img_size, window_size, pretrained, use_cae):
        super().__init__()
        swin = timm.create_model(
            name, pretrained=pretrained, img_size=img_size,
            window_size=window_size, num_classes=0,
        )
        self.patch_embed = swin.patch_embed
        self.stages = swin.layers
        channels = swin.num_features
        self.dims = [channels // 8, channels // 4, channels // 2, channels]
        self.use_cae = use_cae
        if use_cae:
            self.cae = nn.ModuleList(
                nn.ModuleList(CaEBlock(dim) for _ in stage.blocks)
                for dim, stage in zip(self.dims, self.stages)
            )

    def forward(self, x):
        x = self.patch_embed(x)
        features = []
        for i, stage in enumerate(self.stages):
            x = stage.downsample(x)
            for j, block in enumerate(stage.blocks):
                if self.use_cae:
                    x = self.cae[i][j](x)
                x = block(x)
            features.append(x.permute(0, 3, 1, 2).contiguous())
        return features


class PPM(nn.Module):
    def __init__(self, cin, cout, bins=(1, 2, 3, 6)):
        super().__init__()
        reduced = cin // len(bins)
        self.stages = nn.ModuleList(
            nn.Sequential(
                nn.AdaptiveAvgPool2d(size),
                nn.Conv2d(cin, reduced, 1, bias=False),
                nn.BatchNorm2d(reduced),
                nn.ReLU(inplace=True),
            )
            for size in bins
        )
        self.bottleneck = ConvBNReLU(cin + reduced * len(bins), cout)

    def forward(self, x):
        features = [x] + [up(stage(x), x.shape[-2:]) for stage in self.stages]
        return self.bottleneck(torch.cat(features, dim=1))


class EdgeBranch(nn.Module):
    def __init__(self, c1, c4, d):
        super().__init__()
        self.low = ConvBNReLU(c1, d)
        self.high = nn.Sequential(ConvBNReLU(c4, d), nn.Conv2d(d, d, 1))
        self.fuse = ConvBNReLU(d, d)
        self.head = nn.Conv2d(d, 1, 1)

    def forward(self, f1, f4):
        low = self.low(f1)
        high = up(self.high(f4), low.shape[-2:])
        feature = self.fuse(low + high)
        return feature, self.head(feature)


class IntermediateBranch(nn.Module):
    def __init__(self, c2, c3, c4, d):
        super().__init__()
        self.c2 = ConvBNReLU(c2, d)
        self.c3 = ConvBNReLU(c3, d)
        self.c4 = ConvBNReLU(c4, d)
        self.l2 = nn.Conv2d(d, d, 1)
        self.l3 = nn.Conv2d(d, d, 1)
        self.l4 = nn.Conv2d(d, d, 1)
        self.merge = nn.Conv2d(3 * d, d, 1)
        self.struct = ConvBNReLU(2 * d, d)
        self.head = nn.Conv2d(d, 1, 1)

    def forward(self, f2, f3, f4, edge_feat):
        a4 = self.c4(f4)
        a3 = self.c3(f3) + up(a4, f3.shape[-2:])
        a2 = self.c2(f2) + up(a3, f2.shape[-2:])
        size = a2.shape[-2:]
        layers = [self.l2(a2), up(self.l3(a3), size), up(self.l4(a4), size)]
        feature = up(self.merge(torch.cat(layers, dim=1)), edge_feat.shape[-2:])
        feature = self.struct(torch.cat([feature, edge_feat], dim=1))
        return feature, self.head(feature)


class MainBranch(nn.Module):
    def __init__(self, c4, d):
        super().__init__()
        self.ppm = PPM(c4, d)
        self.lat = nn.Conv2d(d, d, 1)
        self.struct = ConvBNReLU(2 * d, d)
        self.head = nn.Conv2d(d, 1, 1)

    def forward(self, f4, edge_feat):
        feature = up(self.lat(self.ppm(f4)), edge_feat.shape[-2:])
        feature = self.struct(torch.cat([feature, edge_feat], dim=1))
        return feature, self.head(feature)


class STNet(nn.Module):
    def __init__(self, backbone="swin_tiny_patch4_window7_224", img_size=416,
                 window_size=13, pretrained=False, use_cae=True, dec_dim=64):
        super().__init__()
        self.encoder = SwinCaEEncoder(backbone, img_size, window_size, pretrained, use_cae)
        c1, c2, c3, c4 = self.encoder.dims
        self.edge = EdgeBranch(c1, c4, dec_dim)
        self.inter = IntermediateBranch(c2, c3, c4, dec_dim)
        self.main = MainBranch(c4, dec_dim)
        self.final = nn.Conv2d(2, 1, 1)
        for branch in (self.edge, self.inter, self.main):
            for layer in branch.modules():
                if isinstance(layer, nn.Conv2d):
                    nn.init.normal_(layer.weight, 0, 0.01)
                    if layer.bias is not None:
                        nn.init.zeros_(layer.bias)
        nn.init.constant_(self.final.weight, 0.5)
        nn.init.zeros_(self.final.bias)

    def forward(self, x):
        size = x.shape[-2:]
        f1, f2, f3, f4 = self.encoder(x)
        edge_feature, edge = self.edge(f1, f4)
        _, inter = self.inter(f2, f3, f4, edge_feature)
        _, main = self.main(f4, edge_feature)
        final = self.final(torch.cat([inter, main], dim=1))
        return {
            "final": up(final, size), "inter": up(inter, size),
            "main": up(main, size), "edge": up(edge, size),
        }
