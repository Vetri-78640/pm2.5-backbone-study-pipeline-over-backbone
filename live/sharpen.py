"""Apply the learned sharpener (src/downscale.py) to live PM2.5 maps.

sharpen_maps(maps, month, folder) takes raw PM2.5 maps (N, 140, 124) in ug/m3 and returns sharpened maps of the same shape.
The result is rescaled so that, seen through the same coarse operator, it equals the input map; it adds structure learned from
the 2016 WRF-Chem simulation (city hotspots, river valleys) and is not a measurement.
folder holds sharpener.pt and sharpener_clim.npz (Hugging Face model imvetri/resgru-unet-pm25-live, folder sharpener/).
"""
import os, sys
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', 'src'))
import downscale as D

SIGMA = 1.2  # blur of the coarse operator (in cells) at which the sharpener is applied; see results/downscale


def load(folder, device='cpu'):
    ck = torch.load(os.path.join(folder, 'sharpener.pt'), map_location=device, weights_only=False)
    z = np.load(os.path.join(folder, 'sharpener_clim.npz'))
    net = D.Sharpener().to(device).eval()
    net.load_state_dict(ck['model'])
    deg = D.Degrade(z['lat'], z['lon']).to(device)
    lat, lon = z['lat'], z['lon']
    ln = lambda a: torch.from_numpy(((a - a.min()) / (a.max() - a.min()) * 2 - 1)[None, None].astype(np.float32)).to(device)
    clim = {m: torch.from_numpy(z[m])[None, None].to(device) for m in D.MONTHS}
    return dict(net=net, deg=deg, lat_n=ln(lat), lon_n=ln(lon), clim=clim, mu=float(z['mu']), sd=float(z['sd']), device=device)


def sharpen_maps(maps, month, folder, sigma=SIGMA, device='cpu', batch=13):
    m = load(folder, device)
    clim = m['clim'][D.SEASON[month]]
    out = []
    x = torch.from_numpy(np.asarray(maps, np.float32))[:, None].to(device)
    for i in range(0, len(x), batch):
        c = x[i:i + batch]
        out.append(D.sharpen(c, clim.expand(len(c), -1, -1, -1), m['net'], m['deg'], sigma, m['lat_n'], m['lon_n'], m['mu'], m['sd'], True))
    r = torch.cat(out)[:, 0].cpu().numpy().astype(np.float32)
    assert r.shape == np.shape(maps) and np.isfinite(r).all() and r.min() >= 0
    return r
