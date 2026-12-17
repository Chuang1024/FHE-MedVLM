"""Independent PyTorch projection references and optional Perseus layout check."""
import argparse
import json
from pathlib import Path

import numpy as np

from .coefficients import coefficients
from .projection import MEAN, STD, make_rgb, patches, reference
from .weights import SPECS, WeightRows, verify_store


def check_perseus():
    from perseus.impl.layout import coeff_rows
    # This compares only the plaintext layout, before GPU encryption.
    rng = np.random.default_rng(246)
    for n in (4096, 16384):
        values = rng.standard_normal((2, n))
        expected = coeff_rows(values, out=np.empty((2, 2*n), dtype=np.float64))
        np.testing.assert_allclose(coefficients(values), expected, atol=1e-13, rtol=1e-12)
    print(json.dumps(dict(perseus_coefficient_layout='pass')))


def check_torch(root):
    import torch
    import torch.nn.functional as F
    for stage, spec in SPECS.items():
        verify_store(root, stage)
        raw = torch.from_file(str(root / (stage + '.bf16')), size=spec.nbytes//2,
                              dtype=torch.bfloat16).double()
        if stage == 'patch':
            # 56 px exercises four separate 2x2 merge groups. Conv3d runs
            # before applying the group permutation, unlike the demo.
            side = 56
            rgb = make_rgb(side, None)
            x = patches(rgb, side)
            frame = (torch.from_numpy(rgb).float() / 255 - torch.tensor(MEAN)) / torch.tensor(STD)
            video = frame.permute(2, 0, 1)[:, None].repeat(1, 2, 1, 1)
            y = F.conv3d(video[None].double(), raw.view(spec.shape), stride=(2, 14, 14))
            grid = y[0, :, 0].permute(1, 2, 0)
            target = torch.stack([grid[h+i, w+j] for h in (0, 2) for w in (0, 2)
                                  for i in (0, 1) for j in (0, 1)])
        else:
            x = np.random.default_rng(321).standard_normal((1, spec.width))
            target = F.linear(torch.from_numpy(x), raw[spec.out:].view(spec.shape), raw[:spec.out])
        actual = reference(x, WeightRows(root, 'bf16', stage), spec.out)
        diff = float(np.max(np.abs(actual - target.numpy())))
        if not diff < 1e-10:
            raise ArithmeticError(f'{stage} PyTorch reference mismatch, max_abs={diff}')
        print(json.dumps(dict(stage=stage, torch_max_abs=diff, evaluated=list(actual.shape))))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--store', type=Path, help='compare the two raw tensors against torch')
    p.add_argument('--perseus', action='store_true', help='compare upstream CKKS packing')
    args = p.parse_args()
    if args.store is None and not args.perseus:
        p.error('choose --store and/or --perseus')
    if args.perseus:
        check_perseus()
    if args.store is not None:
        check_torch(args.store)
