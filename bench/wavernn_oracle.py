"""Optional external WaveRNN oracle. Sputnik tests consume only static JSON."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import torch
import torchaudio
from torchaudio.models import wavernn as W

torch.set_num_threads(1)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=Path(__file__).parent.parent/'tests/fixtures/wavernn-current.json')
args = parser.parse_args()

def packet(x):
    return dict(data=x.detach().cpu().tolist(), shape=list(x.shape), dtype=str(x.dtype).split('.')[-1])

def sampled(x):
    return packet(x.detach().flatten()[[0, x.numel()//2, x.numel()-1]])

cases = []
configs = []
for dtype in ('float32', 'float64'):
    for training in (False, True):
        configs += [('ResBlock', [], dict(n_freq=4), [[2,4,7]], dtype, training, 'forward', None),
                    ('MelResNet', [], dict(n_res_block=2,n_freq=3,n_hidden=4,n_output=8,kernel_size=3), [[2,3,7]], dtype, training, 'forward', None),
                    ('UpsampleNetwork', [[2,2]], dict(n_res_block=1,n_freq=3,n_hidden=4,n_output=8,kernel_size=3), [[2,3,5]], dtype, training, 'forward', None),
                    ('WaveRNN', [[2,2],8,4], dict(n_res_block=1,n_freq=3,n_hidden=4,n_output=8,kernel_size=3,n_rnn=4,n_fc=5), [[2,1,12],[2,1,3,5]], dtype, training, 'forward', None)]
    configs += [('Stretch2d', [3,2], {}, [[2,3,4]], dtype, False, 'forward', None),
                ('UpsampleNetwork', [[2]], dict(n_res_block=0,n_freq=3,n_hidden=4,n_output=8,kernel_size=1), [[2,3,4]], dtype, False, 'forward', None)]
    for lengths in (None, [3,2]):
        configs += [('WaveRNN', [[2],6,2], dict(n_res_block=1,n_freq=3,n_hidden=4,n_output=8,kernel_size=3,n_rnn=4,n_fc=5), [[2,3,3]], dtype, False, 'infer', lengths)]
configs += [('WaveRNN', [[2],8,2], dict(n_res_block=1,n_freq=3,n_hidden=4,n_output=8,kernel_size=3,n_rnn=4,n_fc=5), [[2,3,3]], 'float32', True, 'infer', [3,2]),
            ('Stretch2d', [0,2], {}, [[2,3,4]], 'float32', False, 'forward', None)]
for index,(name,positional,options,shapes,dtype,training,method,lengths) in enumerate(configs):
    torch.manual_seed(19)
    model = getattr(W,name)(*positional,**options)
    initial = {key:sampled(value) for key,value in model.named_parameters()}
    initial_rng = packet(torch.randn(8))
    parameters = []
    with torch.no_grad():
        for i,(key,value) in enumerate(model.named_parameters()):
            seed = 100+i
            value.copy_(torch.randn(value.shape,generator=torch.Generator().manual_seed(seed))*.03)
            parameters.append(dict(name=key,shape=list(value.shape),seed=seed))
    model.to(dtype=getattr(torch,dtype)).train(training)
    inputs = [(torch.arange(torch.tensor(shape).prod().item(),dtype=getattr(torch,dtype))*.17+i*.3).sin().reshape(shape).requires_grad_() for i,shape in enumerate(shapes)]
    torch.manual_seed(88)
    length_input = torch.tensor(lengths) if lengths is not None else None
    result = model(*inputs) if method=='forward' else model.infer(inputs[0],length_input)
    outputs = list(result) if isinstance(result,tuple) else [result]
    probes = []
    if method=='forward':
        loss = None
        for i,y in enumerate(outputs):
            probe = (torch.arange(y.numel(),dtype=y.dtype)*.31+i*.23).cos().reshape(y.shape)
            term = (y*probe).sum()
            loss = term if loss is None else loss+term
            probes.append(packet(probe))
        loss.backward()
    row = dict(id=f'{index}_{name}_{dtype}_{training}_{method}',name=name,args=positional,options=options,dtype=dtype,training=training,method=method,
               inputs=[packet(x) for x in inputs],expected=[packet(y) if y is not None else None for y in outputs],probes=probes,
               gradients=[packet(x.grad) if x.grad is not None else None for x in inputs],
               parameters=parameters,initial=initial,initial_rng=initial_rng,lengths=packet(length_input) if length_input is not None else None,
               parameter_gradients={key:sampled(value.grad) if value.grad is not None else None for key,value in model.named_parameters()},
               buffers={key:packet(value) for key,value in model.named_buffers()},rng_after=packet(torch.randn(8)))
    cases.append(row)
    print(row['id'],flush=True)
source = Path(inspect.getfile(W))
args.output.write_text(json.dumps(dict(torch=torch.__version__,torchaudio=torchaudio.__version__,source_hashes={str(source):hashlib.sha256(source.read_bytes()).hexdigest()},cases=cases),indent=2))
print(args.output)
