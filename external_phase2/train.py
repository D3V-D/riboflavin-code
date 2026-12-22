import runpy
import run_all_24_loras as original
import structural,detail_loss
from config_external import caption
original.caption=caption
structural.structural_loss=detail_loss.structural_loss
runpy.run_path('train_text_to_image_lora.py',run_name='__main__')
