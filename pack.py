"""Convert SmolLM2-135M-Instruct BF16 safetensors to EmberRun row Q8."""
import json
from pathlib import Path
import numpy as np

root = Path('weights')
src = root / 'model.safetensors'
with src.open('rb') as f:
    size = int.from_bytes(f.read(8), 'little')
    meta = json.loads(f.read(size))

def emit(name, shape):
    info = meta['model.' + name + '.weight']
    if info['dtype'] != 'BF16' or tuple(info['shape']) != shape:
        raise ValueError(name)
    data = np.memmap(src, '<u2', 'r', offset=8+size+info['data_offsets'][0], shape=shape)
    for start in range(0, len(data), 512):
        x = (data[start:start+512].astype('<u4') << 16).view('<f4')
        if x.ndim == 1:
            x.tofile(out)
        else:
            scales = np.maximum(np.abs(x).max(axis=1, keepdims=True)/127, 1e-30)
            q = np.rint(x/scales).astype('i1')
            np.concatenate([scales.view('u1'), q.view('u1')], axis=1).tofile(out)

with (root/'model.tmp').open('wb') as out:
    out.write(b'EMBER001')
    emit('embed_tokens', (49152,576))
    for i in range(30):
        p = f'layers.{i}.'
        emit(p+'input_layernorm', (576,))
        for k,d in zip('qkvo', [576,192,192,576]):
            emit(p+'self_attn.'+k+'_proj', (d,576))
        emit(p+'post_attention_layernorm', (576,))
        for k in ('gate','up','down'):
            emit(p+'mlp.'+k+'_proj', (576,1536) if k=='down' else (1536,576))
    emit('norm',(576,))
(root/'model.tmp').replace(root/'model.q8')
