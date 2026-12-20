"""The three station input channels of the station network (src/stationtrain.py), built from the readings the live
job already fetched for the station correction (ctx of station_correction.correction: 48 hours ending at t1, after the
quality check). Same formulas as training: per input hour, E = kernel spread of log(1 + obs) - log(1 + CAMS) and
W = sum g / (sum g + kappa); E48 = spread of each station's mean error over the 48 hours (at least 12 readings).
Input hours after t1 (readings not yet published) carry no station data, as in training."""
import numpy as np

L_KM, KAPPA, MIN48 = 50.0, 0.1, 12


def gauss(lat2d, lon2d, slat, slon):
    la, lo = lat2d.ravel()[None], lon2d.ravel()[None]
    km = 111.0 * np.sqrt((la - slat[:, None]) ** 2 + ((lo - slon[:, None]) * np.cos(np.radians(la))) ** 2)
    return np.exp(-(km / L_KM) ** 2).astype(np.float32)


def spread_rows(e, m, G):
    num = np.where(m, e, 0).astype(np.float32) @ G
    den = m.astype(np.float32) @ G
    return num / (den + KAPPA), den / (den + KAPPA)


def channels(ctx, hours, lat2d, lon2d, blocked=()):
    """ctx: station data of the correction; hours: the 10 input hours (datetimes). Returns (3, 10, H, W) float32."""
    use = ~np.isin(ctx['locations'], np.array(list(blocked), dtype=ctx['locations'].dtype))
    err = (np.log1p(ctx['obs']) - np.log1p(ctx['cams'])).T.astype(np.float32)[:, use]
    G = gauss(lat2d, lon2d, ctx['lat'][use], ctx['lon'][use])
    pos = {t: j for j, t in enumerate(ctx['hours'])}
    e = np.full((len(hours), err.shape[1]), np.nan, np.float32)
    for j, t in enumerate(hours):
        if t in pos:
            e[j] = err[pos[t]]
    Fe, Fw = spread_rows(e, np.isfinite(e), G)
    n = np.isfinite(err).sum(0)
    m48 = n >= MIN48
    e48 = np.where(m48, np.nansum(err, 0) / np.maximum(n, 1), 0)
    F48, _ = spread_rows(e48[None], m48[None], G)
    H, W = lat2d.shape
    out = np.empty((3, len(hours), H, W), np.float32)
    out[0] = Fe.reshape(len(hours), H, W)
    out[1] = Fw.reshape(len(hours), H, W)
    out[2] = F48.reshape(1, H, W)
    return out
