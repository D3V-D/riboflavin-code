from pathlib import Path
import hashlib
p=Path(__file__).resolve().parent
s=Path('train_text_to_image_lora.py').read_text()
def patch(old,new):
    global s
    assert s.count(old)==1,old
    s=s.replace(old,new)
patch('from structural import structural_loss','from objective import loss as structural_loss\nfrom guard import combine')
patch('hinge=args.balanced_v2)','hinge=args.balanced_v2, mode=os.environ["HARMONIZED_MODE"])')
patch('                pixel = loss.detach()', '''                before = ratio = 0.
                combined = False
                pixel = loss.detach()''')
patch('                    penalty = weight * raw','''                    if raw.requires_grad and raw.detach().item()>0:
                        weight,before,ratio=combine(loss,raw,weight,lora_layers,accelerator)
                        combined=True
                    penalty = weight * raw.detach()''')
patch('                accelerator.backward(loss)','                if not combined: accelerator.backward(loss)')
patch('logs.update(raw=raw.item(), weight=weight.item())','logs.update(raw=raw.item(), weight=weight.item(), uncapped_ratio=before, applied_ratio=ratio)')
compile(s,'trainer.py','exec')
(p/'trainer.py').write_text(s)
print('Isolated trainer',hashlib.sha256(s.encode()).hexdigest())

