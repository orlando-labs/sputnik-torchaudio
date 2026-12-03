"""Optional independent RNNT gradient cases; no package/test Python dependency."""
import json
from pathlib import Path
import torch
import torchaudio

torch.set_num_threads(1)

def packet(value):
    return dict(data=value.detach().tolist(), dtype=str(value.dtype).split('.')[-1])

rows=[]
for index,shape in enumerate(((1,1,1,4),(2,6,4,8),(2,16,6,8),(1,32,12,16))):
    batch,time,units,alphabet=shape
    generator=torch.Generator().manual_seed(103+index)
    original=torch.randn(shape,generator=generator)*2
    blank=0 if index%2 else alphabet-1
    targets=torch.tensor([[1+i%(alphabet-2) for i in range(units-1)]]*batch,dtype=torch.int32)
    times=torch.tensor([time-i*2 for i in range(batch)],dtype=torch.int32)
    sizes=torch.tensor([max(0,units-1-i) for i in range(batch)],dtype=torch.int32)
    for fused in (False,True):
        for clamp in (-1.0,0.0,.03):
            logits=(original if fused else original.log_softmax(-1)).detach().requires_grad_()
            options=dict(blank=blank,clamp=clamp,fused_log_softmax=fused,reduction='sum' if clamp==.03 else 'none')
            loss=torchaudio.functional.rnnt_loss(logits,targets,times,sizes,**options)
            loss.square().sum().backward()
            rows.append(dict(id=f'{shape}_{fused}_{clamp}',inputs=[packet(v) for v in (logits,targets,times,sizes)],
                             options=options,expected=packet(loss),gradient=packet(logits.grad)))
output=Path(__file__).resolve().parents[1]/'tests/fixtures/rnnt-current.json'
output.write_text(json.dumps(dict(torch=torch.__version__,torchaudio=torchaudio.__version__,cases=rows),indent=2))
print('Wrote',len(rows),'RNNT value/gradient cases:',output)
