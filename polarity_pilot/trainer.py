import sys,features,run_all_24_loras,config_external
from PIL import ImageOps
from pathlib import Path
run_all_24_loras.caption=config_external.caption
if '--invert' in sys.argv:
    sys.argv.remove('--invert')
    original=features.prepare
    def inverted(path):return ImageOps.invert(original(path))
    features.prepare=inverted
src=Path('train_text_to_image_lora.py').read_text(encoding='utf-8-sig')
assert src.count('if args.noise_offset:')==1
src=src.replace('if args.noise_offset:', 'if True:  # matched random draws')
exec(compile(src,'train_text_to_image_lora.py','exec'),globals())
