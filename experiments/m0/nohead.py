import torch
from kev.checkpoint import Checkpoint, LoadOptions
import inspect, kev.checkpoint as c
ck=Checkpoint('jaredpalmer/kev-0.8b') if not hasattr(Checkpoint,'open') else Checkpoint.open('jaredpalmer/kev-0.8b')
tok,m=ck.load('cuda',LoadOptions())
print('gpu',torch.cuda.get_device_name(),'class',type(m.lm).__name__)
print('text output layers:',[n for n,_ in m.named_modules() if 'lm_head' in n] or 'NONE','| can generate:',hasattr(m.lm,'generate') and bool(getattr(m.lm,'can_generate',lambda:False)()))
print('decision layer:',m.head,'params',sum(p.numel() for p in m.head.parameters()),'| temperature',m.head.temperature)
