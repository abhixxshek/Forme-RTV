"""Fixed-size DensePose ResNet/FPN export. Keep detection and UV outputs in FP32."""
import torch


class Pyramid(torch.nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone

    def forward(self, data):
        features = self.backbone(data)
        return torch.cat([features[f"p{i}"].flatten() for i in range(2, 7)])


def unpack(flat, h, w):
    features = {}
    start = 0
    for level in range(2, 7):
        stride = 2**level
        rows, cols = (h+stride-1)//stride, (w+stride-1)//stride
        end = start + 256*rows*cols
        features[f"p{level}"] = flat[start:end].view(1, 256, rows, cols)
        start = end
    return features
