import sys, os, numpy as np, onnx, onnxruntime as ort
from onnx import numpy_helper, helper, TensorProto
R = sys.argv[1] + '/repo/onnx'
for s in ['real']:
    m = onnx.load(f'{R}/resgru_{s}.onnx')
    g = m.graph; casts = []
    for init in list(g.initializer):
        a = numpy_helper.to_array(init)
        if a.dtype == np.float32 and a.size >= 256:
            new = numpy_helper.from_array(a.astype(np.float16), init.name + '_f16')
            g.initializer.remove(init); g.initializer.append(new)
            casts.append(helper.make_node('Cast', [init.name + '_f16'], [init.name], to=TensorProto.FLOAT))
    for c in reversed(casts): g.node.insert(0, c)
    onnx.save(m, f'{R}/resgru_{s}_f16w.onnx')
    print(s, round(os.path.getsize(f'{R}/resgru_{s}_f16w.onnx') / 1e6, 1), 'MB')
sys.path.insert(0, sys.argv[1] + '/repo'); import model as M
fc = M.Forecaster(sys.argv[1] + '/repo')
feat = ort.InferenceSession(f'{R}/features.onnx')
for name, raw in (('example', dict(np.load(sys.argv[1] + '/repo/example_input.npz'))),):
    ref, _ = fc(raw)
    x, ll, _ = feat.run(None, {'raw': np.stack([raw[f] for f in M.FEATS]), 'start_hour': np.array(-1, np.int64)})
    p = np.zeros_like(ref)
    lf = ort.InferenceSession(f'{R}/resgru_real_f16w.onnx').run(None, {'x': x, 'last_log': ll})[0][0]
    p += np.maximum(np.expm1(np.minimum(lf, 13)), 0)
    d = np.abs(p - ref)
    print(f'half-size weights vs model.py: max abs {d.max():.3f} ug/m3, relative to max {d.max() / ref.max():.2e}, '
          f'median relative per cell {np.median(d / np.maximum(ref, 1)):.2e}, 99.9th pct relative {np.percentile(d / np.maximum(ref, 1), 99.9):.2e}')
