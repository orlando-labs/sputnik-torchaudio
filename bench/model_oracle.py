"""Optional external model oracle; run only after performance measurement."""
import json
import argparse
import hashlib
import inspect
from pathlib import Path
import torch
import torchaudio

torch.set_num_threads(1)
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=Path(__file__).parent.parent/'tests/fixtures/model-current.json')
options_cli=parser.parse_args()

def packet(x):
    return dict(data=x.detach().cpu().tolist(),dtype=str(x.dtype).split('.')[-1])

cases=[]
configs=[('DeepSpeech',[5],dict(n_hidden=8,n_class=4),[2,1,7,5],False),
         ('DeepSpeech',[5],dict(n_hidden=8,n_class=4,dropout=.3),[2,1,7,5],True)]
for kind in ('mfcc','power_spectrum','waveform'):
    configs.append(('Wav2Letter',[],dict(num_classes=5,input_type=kind,num_features=3 if kind!='waveform' else 1),
                    [1,3,48] if kind!='waveform' else [1,1,4800],False))
for group in (False,True):
    for conv_first in (False,True):
        configs.append(('Conformer',[8,2,16,2,3],dict(use_group_norm=group,convolution_first=conv_first),[2,6,8],False))
configs.append(('Conformer',[8,2,16,2,3],dict(dropout=.2,use_group_norm=False),[2,6,8],True))
configs.append(('Conformer',[8,2,16,2,3],dict(dropout=0.0,use_group_norm=False),[2,6,8],True))
for width,frames,activation in ((8,32,'sigmoid'),(8,33,'relu'),(7,33,'sigmoid')):
    configs.append(('ConvTasNet',[],dict(num_sources=2,enc_kernel_size=width,enc_num_feats=8,
        msk_num_feats=4,msk_num_hidden_feats=8,msk_num_layers=2,msk_num_stacks=2,msk_activate=activation),
        [2,1,frames],False))
for name,args,options,shape,training in configs:
    torch.manual_seed(19)
    model=getattr(torchaudio.models,name)(*args,**options)
    model.train(training)
    initial={key:packet(value.detach().flatten()[[0,value.numel()//2,value.numel()-1]])
             for key,value in model.named_parameters()}
    initial_rng=packet(torch.randn(8))
    parameters=[]
    with torch.no_grad():
        for index,(key,value) in enumerate(model.named_parameters()):
            seed=100+index
            rng=torch.Generator().manual_seed(seed)
            value.copy_(torch.randn(value.shape,generator=rng)*.03)
            parameters.append(dict(name=key,shape=list(value.shape),seed=seed))
    count=1
    for size in shape:count*=size
    x=(torch.arange(count,dtype=torch.float32)*.17).sin().reshape(shape).requires_grad_()
    torch.manual_seed(88)
    lengths=torch.tensor([6,4]) if name=='Conformer' else None
    y=model(x,lengths)[0] if lengths is not None else model(x)
    probe=(torch.arange(y.numel(),dtype=y.dtype)*.31).cos().reshape(y.shape)
    (y*probe).sum().backward()
    parameter_gradients={key:packet(value.grad.detach().flatten()[[0,value.numel()//2,value.numel()-1]])
                         for key,value in model.named_parameters()}
    cases.append(dict(id=name+'_'+str(options),name=name,args=args,options=options,
                      parameters=parameters,initial=initial,initial_rng=initial_rng,probe=packet(probe),
                      parameter_gradients=parameter_gradients,
                      input=packet(x),expected=packet(y),gradient=packet(x.grad),training=training,seed=88,
                      lengths=packet(lengths) if lengths is not None else None,
                      buffers={key:packet(value) for key,value in model.named_buffers()}))
path=options_cli.output
device_regressions={}
from torchaudio.models.deepspeech import FullyConnected
for device in ('cpu','mps') if torch.backends.mps.is_available() else ('cpu',):
    model=FullyConnected(5,5,0.0).eval().to(device)
    with torch.no_grad():
        model.fc.weight.copy_(torch.eye(5,device=device));model.fc.bias.zero_()
    value=torch.tensor([[-1.,0.,20.,21.,5.]],device=device,requires_grad=True)
    result=model(value);result.sum().backward()
    device_regressions[device]=dict(expected=packet(result),gradient=packet(value.grad))
sources={inspect.getfile(getattr(torchaudio.models,name)) for name,*_ in configs}
hashes={file:hashlib.sha256(Path(file).read_bytes()).hexdigest() for file in sorted(sources)}
path.write_text(json.dumps(dict(torch=torch.__version__,torchaudio=torchaudio.__version__,source_hashes=hashes,
    device_regressions=device_regressions,cases=cases),indent=2))
print(path)
