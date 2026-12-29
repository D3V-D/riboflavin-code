"""Recreate original OpenCrystalData VAE images in a temporary cache, without training."""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
from PIL import Image

CACHE = Path('/tmp/ocd_vae_f_verified.npy')

def main():
    import torch
    from diffusers import AutoencoderKL
    d = pd.read_csv('external_phase2/anchors/reconstructed.csv')
    ref = pd.read_csv('external_phase2/real.csv').set_index('path').loc[d.path]
    assert len(d) == 800 and d.path.is_unique
    model = AutoencoderKL.from_pretrained('/root/sd15', subfolder='vae',
        local_files_only=True).eval().requires_grad_(False).cuda()
    data = np.lib.format.open_memmap(CACHE.with_suffix('.partial'), 'w+',
        dtype=np.uint8, shape=(len(d), 512, 512, 3))
    with torch.inference_mode():
        for i in range(0, len(d), 4):
            batch = []
            for path, row in ref.iloc[i:i+4].iterrows():
                with Image.open(path) as im:
                    assert hashlib.sha256(im.convert('L').tobytes()).hexdigest() == row.pixelhash
                    batch.append(np.asarray(im.convert('RGB')))
            x = torch.from_numpy(np.stack(batch)).cuda().permute(0,3,1,2).float()/127.5-1
            y = model.decode(model.encode(x).latent_dist.mode()).sample
            assert torch.isfinite(y).all()
            data[i:i+4] = ((y+1)*127.5).round().clamp(0,255).byte().permute(0,2,3,1).cpu().numpy()
            if i%100 == 0: print(i)
    delta = np.abs([np.asarray(Image.fromarray(x).convert('L')).mean() for x in data] - d.brightness)
    print('maximum archived brightness difference',delta.max())
    np.testing.assert_allclose(delta,0,atol=1e-8)
    data.flush()
    CACHE.with_suffix('.partial').replace(CACHE)

if __name__ == '__main__':
    main()
