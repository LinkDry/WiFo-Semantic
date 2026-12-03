"""Frozen WiFo v1 Base inference using an external local upstream checkout."""

import hashlib
import importlib
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np


BASE_SHA256 = "5681e6dfbe3ebd358b01510f476b18a25a6616dcb5b88a31595b288aeba22fce"
PATCH = 4
UNUSED_HEAD = frozenset(f"decoder_pred_dual.{layer}.{parameter}"
                        for layer in (0, 2) for parameter in ("weight", "bias"))


def unpack_decoder(raw, shape):
    """Invert v1 patchify: its flattened decoder target is interleaved I/Q."""
    time, carriers, antennas = shape
    patches = tuple(length // PATCH for length in shape)
    if any(length < PATCH or length % PATCH for length in shape):
        raise ValueError("all WiFo axes must be positive multiples of four")
    batch = raw.shape[0]
    flat = raw.reshape(batch, *patches, PATCH, PATCH, PATCH, 2)
    iq = flat.transpose(0, 1, 4, 2, 5, 3, 6, 7).reshape(batch, time, carriers, antennas, 2)
    return iq[..., 0] + 1j * iq[..., 1]


def _sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _upstream_model(src):
    names = ("model", "Embed", "mask_strategy")
    if any(name in sys.modules for name in names):
        raise RuntimeError("upstream module names already loaded; run WiFo from a fresh Python process")
    sys.path.insert(0, str(src))
    previous = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        module = importlib.import_module("model")
        return module.WiFo_model(SimpleNamespace(size="base", patch_size=PATCH, t_patch_size=PATCH,
                                                 pos_emb="SinCos_3D", no_qkv_bias=0), in_chans=2)
    finally:
        sys.dont_write_bytecode = previous
        sys.path.pop(0)
        for name in names:
            sys.modules.pop(name, None)


class FrozenWiFo:
    """Accept complex [batch*rx, history, carrier, tx], return causal MISO forecasts."""

    def __init__(self, root, weights, *, device="cpu", batch_size=32):
        src = Path(root).resolve() / "src"
        weights = Path(weights).resolve()
        self.source_hashes = {name: _sha256(src / name)
                              for name in ("model.py", "Embed.py", "mask_strategy.py")}
        self.checkpoint_hash = _sha256(weights)
        if self.checkpoint_hash != BASE_SHA256:
            raise ValueError("weights must match the official WiFo v1 Base checkpoint SHA-256")
        if batch_size < 1:
            raise ValueError("WiFo batch size must be positive")

        import torch

        self.torch = torch
        self.device = torch.device(device)
        self.batch_size = batch_size
        self.model = _upstream_model(src)
        state = torch.load(weights, map_location="cpu", weights_only=True)
        self.ignored_checkpoint_keys = sorted((state.keys() - self.model.state_dict().keys()) & UNUSED_HEAD)
        for name in self.ignored_checkpoint_keys:
            state.pop(name)
        self.model.load_state_dict(state, strict=True)
        self.model = self.model.to(self.device).eval().requires_grad_(False)

    def _decode(self, tensor):
        with self.torch.inference_mode():
            latent, _, restore, grid = self.model.forward_encoder(tensor, 0.5, "temporal", scale=(1, 1, 1))
            decoded = self.model.forward_decoder(latent, restore, "temporal", grid, scale=(1, 1, 1))
            raw = self.model.decoder_pred(decoded).cpu().numpy()
        return unpack_decoder(raw, tensor.shape[2:])

    def __call__(self, history, horizon, *, normalize="iq-rms"):
        count, time, carriers, antennas = history.shape
        if not 1 <= horizon <= time or any(axis % PATCH for axis in (time, carriers, antennas)):
            raise ValueError("WiFo needs aligned 4x4x4 patches and horizon at most history length")
        chunks = []
        for start in range(0, count, self.batch_size):
            block = history[start:start + self.batch_size]
            if normalize == "native":
                scale = 1.0
            elif normalize in {"iq-rms", "complex-rms"}:
                power = np.mean(abs(block)**2, axis=(1, 2, 3), keepdims=True)
                scale = np.maximum(np.sqrt(power / (2 if normalize == "iq-rms" else 1)), 1e-12)
            else:
                raise ValueError(f"unknown WiFo normalization {normalize}")
            known = block / scale
            tensor = np.zeros((len(block), 2, 2 * time, carriers, antennas), dtype=np.float32)
            tensor[:, 0, :time] = known.real
            tensor[:, 1, :time] = known.imag
            decoded = self._decode(self.torch.from_numpy(tensor).to(self.device))
            chunks.append(decoded[:, time:time + horizon] * scale)
        return np.concatenate(chunks)
