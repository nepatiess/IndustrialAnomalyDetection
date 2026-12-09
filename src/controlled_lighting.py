import numpy as np
from PIL import Image, ImageEnhance
from torchvision.transforms import v2, InterpolationMode

KNOWN = ('original','brightness_07','brightness_13','contrast_08','contrast_12','local_shadow')
UNSEEN = ('brightness_05','brightness_15','contrast_06','contrast_14','strong_shifted_shadow','combined_dark_contrast','combined_bright_shadow')
CONDITIONS = KNOWN + UNSEEN
RESIZE = v2.Resize((256,256), interpolation=InterpolationMode.BILINEAR, antialias=True)

def shadow(image, strength, cx, cy):
    pixels = np.asarray(image).astype(np.float32)
    h,w = pixels.shape[:2]
    yy,xx = np.mgrid[0:h,0:w]
    distance = ((xx-w*cx)/(w*.25))**2 + ((yy-h*cy)/(h*.4))**2
    return Image.fromarray(np.clip(pixels*(1-strength*np.exp(-.5*distance))[...,None],0,255).astype(np.uint8))

def apply_lighting(image, condition):
    image = RESIZE(image.convert('RGB'))
    if condition == 'original': return image
    if condition in ('brightness_07','brightness_13','brightness_05','brightness_15'):
        return ImageEnhance.Brightness(image).enhance(int(condition[-2:])/10)
    if condition in ('contrast_08','contrast_12','contrast_06','contrast_14'):
        return ImageEnhance.Contrast(image).enhance(int(condition[-2:])/10)
    if condition == 'local_shadow': return shadow(image,.4,.75,.5)
    if condition == 'strong_shifted_shadow': return shadow(image,.6,.30,.65)
    if condition == 'combined_dark_contrast': return ImageEnhance.Contrast(ImageEnhance.Brightness(image).enhance(.7)).enhance(.8)
    if condition == 'combined_bright_shadow': return shadow(ImageEnhance.Brightness(image).enhance(1.3),.6,.30,.65)
    raise ValueError(condition)
