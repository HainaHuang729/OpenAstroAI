"""Clean scientific deep-sky patch provider (FITS / NPZ / NPY) for Sim-to-Real ground truth."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from obscu._common import resolve_dtype, to_backend


class ScientificPatchBank:
    """Loads clean high-SNR scientific image patches and samples augmented linear crops."""

    def __init__(self, patches: Sequence[Any]) -> None:
        cleaned: list[np.ndarray] = []
        for arr in patches:
            np_arr = np.asarray(arr, dtype=np.float32)
            if np_arr.ndim == 3:
                # Convert (C, H, W) or (H, W, C) to luminance 2D patch
                if np_arr.shape[0] in (1, 3, 4) and np_arr.shape[1] > 8 and np_arr.shape[2] > 8:
                    np_arr = np.mean(np_arr[:3], axis=0)
                elif np_arr.shape[-1] in (1, 3, 4):
                    np_arr = np.mean(np_arr[..., :3], axis=-1)
            if np_arr.ndim != 2 or min(np_arr.shape) < 16:
                continue
            np_arr = np.nan_to_num(np_arr, nan=0.0, posinf=0.0, neginf=0.0)
            np_arr = np_arr - float(np.percentile(np_arr, 5.0))
            np_arr = np.maximum(np_arr, 0.0)
            scale = float(np.percentile(np_arr, 99.5))
            if scale > 1e-8:
                np_arr = np_arr / scale
            cleaned.append(np.ascontiguousarray(np_arr, dtype=np.float32))

        if not cleaned:
            raise ValueError("ScientificPatchBank requires at least one valid >=16x16 2D patch")
        self.patches = cleaned

    @classmethod
    def from_directory(cls, directory: str | Path) -> "ScientificPatchBank":
        """Load 2D/3D clean patches from ``.npy``, ``.npz``, or ``.fits`` files in a folder."""
        root = Path(directory)
        if not root.is_dir():
            raise FileNotFoundError(f"clean_patch_dir does not exist: {root}")

        arrays: list[np.ndarray] = []
        for path in sorted(root.iterdir()):
            suf = path.suffix.lower()
            if suf == ".npy":
                arrays.append(np.load(path))
            elif suf == ".npz":
                with np.load(path) as data:
                    for key in ("clean", "image", "data"):
                        if key in data:
                            arr = data[key]
                            break
                    else:
                        arr = data[data.files[0]]
                    if arr.ndim == 3 and arr.shape[0] > 4:
                        arrays.extend([arr[i] for i in range(arr.shape[0])])
                    else:
                        arrays.append(arr)
            elif suf in (".fits", ".fit"):
                try:
                    from astropy.io import fits
                except ImportError as exc:  # pragma: no cover
                    raise ImportError("astropy is required to load .fits clean patches") from exc
                with fits.open(path) as hdul:
                    for hdu in hdul:
                        if hdu.data is not None and hdu.data.ndim >= 2:
                            arrays.append(np.asarray(hdu.data, dtype=np.float32))
                            break
        return cls(arrays)

    def sample_batch(
        self,
        batch_size: int,
        image_size: int,
        *,
        seed: int | None = None,
        xp: Any = np,
        dtype: str = "float32",
    ) -> Any:
        """Sample ``(batch_size, image_size, image_size)`` augmented linear patches on ``xp``."""
        rng = np.random.default_rng(seed)
        dt = resolve_dtype(dtype, xp)
        out = np.empty((batch_size, image_size, image_size), dtype=np.float32)

        for i in range(batch_size):
            src = self.patches[int(rng.integers(0, len(self.patches)))]
            sh, sw = src.shape
            if sh < image_size or sw < image_size:
                reps_y = (image_size + sh - 1) // sh
                reps_x = (image_size + sw - 1) // sw
                src = np.tile(src, (reps_y, reps_x))
                sh, sw = src.shape
            y0 = int(rng.integers(0, sh - image_size + 1))
            x0 = int(rng.integers(0, sw - image_size + 1))
            crop = src[y0 : y0 + image_size, x0 : x0 + image_size]

            # Random D4 dihedral symmetry augmentation
            k_rot = int(rng.integers(0, 4))
            if k_rot:
                crop = np.rot90(crop, k=k_rot)
            if bool(rng.integers(0, 2)):
                crop = np.fliplr(crop)
            out[i] = crop

        return to_backend(out, xp, dtype=dt)
