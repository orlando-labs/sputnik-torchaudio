"""Optional Python reference for shared audio state-dict semantics."""
import hashlib,inspect,json
from pathlib import Path
import torch,torchaudio
from torchaudio.models.wavernn import ResBlock

torch.set_num_threads(1)
def packet(value):return dict(data=value.detach().tolist(),shape=list(value.shape),dtype=str(value.dtype).split('.')[-1])
rows=[]
for name,kind,strict in [('partial','model',False),('strict_partial','model',True),('cast','transform',True),
                         ('shape_error','model',False),('type_error','model',False),('legacy_counter','block',True),
                         ('scalar_counter','block',True),('complete','model',True)]:
 torch.manual_seed(19)
 model=torchaudio.models.DeepSpeech(3,4,2) if kind=='model' else (torchaudio.transforms.Spectrogram(8,hop_length=4) if kind=='transform' else ResBlock(4))
 if kind=='block':
  for key,buffer in model.named_buffers():
   if key.endswith('num_batches_tracked'):buffer.fill_(7)
 state={};has_double=False
 if name in ('cast','complete','legacy_counter','scalar_counter'):
  for i,(key,value) in enumerate(model.state_dict().items()):
   if name=='legacy_counter' and key.endswith('num_batches_tracked'):continue
   source=torch.full(value.shape,(i+1)*.07,dtype=torch.float64) if value.is_floating_point() else torch.full(value.shape,5,dtype=value.dtype)
   if name=='scalar_counter' and source.ndim==0:source=source.reshape(1)
   state[key]=source;has_double |= source.dtype==torch.float64
 else:
  state['fc1.fc.weight']=torch.full_like(model.fc1.fc.weight,.125)
  if name=='shape_error':state['out.weight']=torch.ones(1)
  elif name=='type_error':state['out.weight']='invalid'
  else:state['unknown.weight']=torch.ones(1)
 error=False;missing=unexpected=None
 try:
  result=model.load_state_dict(state,strict=strict);missing=result.missing_keys;unexpected=result.unexpected_keys
 except RuntimeError:error=True
 rows.append(dict(id=name,kind=kind,strict=strict,error=error,has_double=has_double,
  state={key:packet(value) if isinstance(value,torch.Tensor) else value for key,value in state.items()},
  expected={key:packet(value) for key,value in model.state_dict().items()},missing=missing,unexpected=unexpected))
path=Path(__file__).parent.parent/'tests/fixtures/state-current.json'
path.write_text(json.dumps(dict(torch=torch.__version__,torchaudio=torchaudio.__version__,cases=rows),indent=2));print(path)
