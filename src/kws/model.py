"""Small keyword spotting CNN and self-contained TorchScript exports."""

import json
from zipfile import ZipFile

import torch
from torch import nn
from torch.ao.quantization import DeQuantStub, QuantStub

from .config import atomic_path


class KeywordCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.quant = QuantStub()
        self.blocks = nn.Sequential(self.block(1, 16), self.block(16, 32), self.block(32, 64))
        self.average = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(64, num_classes)
        self.dequant = DeQuantStub()

    @staticmethod
    def block(in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

    def forward(self, x):
        x = self.quant(x)
        x = self.blocks(x)
        x = self.average(x).flatten(1)
        return self.dequant(self.head(x))


def parameter_count(model):
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def export_torchscript(model, example, path, metadata):
    with torch.inference_mode():
        compiled = torch.jit.freeze(torch.jit.trace(model.eval(), example))
        with atomic_path(path) as temporary:
            torch.jit.save(compiled, str(temporary),
                           _extra_files={'metadata.json': json.dumps(metadata, ensure_ascii=False).encode()})


def select_backend(requested):
    supported = torch.backends.quantized.supported_engines
    if requested == 'auto':
        requested = next((name for name in ('x86', 'fbgemm', 'onednn', 'qnnpack') if name in supported), None)
    if requested not in supported or requested == 'none':
        raise ValueError(f'No supported CPU quantization backend for {requested!r}. Found {supported}')
    torch.backends.quantized.engine = requested
    return requested


def load_torchscript(path):
    # Quantized weights may be unpacked while loading the module.
    with ZipFile(path) as archive:
        metadata_names = [name for name in archive.namelist() if name.endswith('/extra/metadata.json')]
        if len(metadata_names) != 1:
            raise ValueError(f'Expected an exported model with project metadata: {path}')
        metadata = json.loads(archive.read(metadata_names[0]))
    if metadata['format'] == 'torchscript-int8':
        select_backend(metadata['backend'])
    model = torch.jit.load(str(path), map_location='cpu').eval()
    return model, metadata
