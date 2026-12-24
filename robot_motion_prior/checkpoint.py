"""Load both legacy V1 priors and the new Motion VAE V2 architecture."""
import copy
import hashlib
from pathlib import Path
import torch
from .models import MotionPrior
from .normalization import Normalizer


def data_identity(path):
    root = Path(path)
    names = ['dataset_manifest.json', 'normalization.json', 'state_schema.json']
    return hashlib.sha256(b''.join((root / name).read_bytes() for name in names)).hexdigest()


def model_config(checkpoint):
    version = checkpoint.get('version', 1)
    if version not in (1, 2):
        raise ValueError(f'Unsupported checkpoint version: {version}')
    config = copy.deepcopy(checkpoint['config']['model'])
    expected = 1 if version == 1 else 2
    if config.get('decoder_version', expected) != expected:
        raise ValueError('Checkpoint and decoder versions disagree')
    config['decoder_version'] = expected
    # V1 did not record an architecture version; its gate default was 32.
    config.setdefault('gate_width', 32 if version == 1 else 256)
    return config


def load(path, device='cpu'):
    # Locally trusted application artifacts include Python/NumPy RNG state.
    data = torch.load(path, map_location=device, weights_only=False)
    torch.set_num_threads(int(data['config'].get('cpu_threads', 8)))
    model = MotionPrior(**model_config(data)).to(device)
    model.load_state_dict(data['model'])
    model.eval()
    return model, Normalizer(**data['normalization']), data
