from io import BytesIO
import logging
import numpy as np
from tqdm.auto import tqdm
import torchvision.io as io
import torch

class JpegCompression:
    params = ["quality", "channels_first", "clip_values", "verbose"]
    
    def __init__(self, 
                 clip_values = (0, 1), 
                 quality = 50, 
                 channels_first = True, 
                 apply_fit = True, 
                 apply_predict = True,
                 verbose = False,
                 mean = [0.485, 0.456, 0.406], 
                 std = [0.229, 0.224, 0.225]):
        """
        Create an instance of JPEG compression.

        :param clip_values: Tuple of the form `(min, max)` representing the minimum and maximum values allowed
               for features.
        :param quality: The image quality, on a scale from 1 (worst) to 95 (best). Values above 95 should be avoided.
        :param channels_first: Set channels first or last.
        :param apply_fit: True if applied during fitting/training.
        :param apply_predict: True if applied during predicting.
        :param verbose: Show progress bars.
        """
        self.apply_fit = apply_fit
        self.apply_predict = apply_predict
        self.quality = quality
        self.channels_first = channels_first
        self.clip_values = clip_values
        self.verbose = verbose
        self.mean = mean
        self.std = std
        self._check_params()
        
    def _compress(self, x):
        jpeg_bytes = io.encode_jpeg(x, quality = self.quality)
        img_jpeg = io.decode_jpeg(jpeg_bytes, mode = io.ImageReadMode.UNCHANGED)
        return img_jpeg
        
    def __call__(self, x, y):
        """
        Apply JPEG compression to a sample x
        :param x: Sample to be compressed.
        :param y: albels of the sample x.
        :return: compressed sample.
        """
        x_ndim = x.ndim
        if x_ndim not in [4,5]:
            raise ValueError("Unrecognized input dimension")
        mean = torch.tensor(self.mean, device=x.device, dtype=x.dtype).view(1, -1, 1, 1)
        std = torch.tensor(self.std, device=x.device, dtype=x.dtype).view(1, -1, 1, 1)
        
        x = x * std + mean
        x = torch.clamp(x, 0, 1)
        
        if x.min() < 0.0:
            raise ValueError("Negative values in x")
            
        original_device = x.device
        x = x.detach().cpu()
        if self.clip_values[1] == 1.0:
            x = x * 255.0
        
        x = x.clamp(0, 255).to(torch.uint8)
        B, C, H, W = x.shape
        x_jpeg = torch.empty_like(x)
        iterator = range(B)
        
        if self.verbose:
            iterator = tqdm(
                iterator,
                desc="JPEG compression"
            )

        for i in iterator:
            img = x[i]
            if C == 1:
                img_jpeg = self._compress(img)

            elif C == 3:
                img_jpeg = self._compress(img)
            else:
                channels = []
                for c in range(C):
                    channel = img[c:c+1]
                    channel_jpeg = self._compress(channel)
                    channels.append(channel_jpeg)

                img_jpeg = torch.cat(
                    channels,
                    dim=0
                )
            x_jpeg[i] = img_jpeg
        
        x_jpeg = x_jpeg.float()
        if self.clip_values[1] == 1.0:
            x_jpeg /= 255.0
        
        x_jpeg = x_jpeg.to(original_device)  
        x_jpeg = (x_jpeg - mean) / std
             
        return x_jpeg, y
    
    def _check_params(self) -> None:
        if not isinstance(self.quality, int) or self.quality <= 0 or self.quality > 100:
            raise ValueError("Image quality must be a positive integer <= 100.")

        if len(self.clip_values) != 2:
            raise ValueError("'clip_values' should be a tuple of 2 floats or arrays containing the allowed data range.")

        if np.array(self.clip_values[0] >= self.clip_values[1]).any():
            raise ValueError("Invalid 'clip_values': min >= max.")

        if self.clip_values[0] != 0:
            raise ValueError("'clip_values' min value must be 0.")

        if self.clip_values[1] != 1.0 and self.clip_values[1] != 255:
            raise ValueError("'clip_values' max value must be either 1 or 255.")

        if not isinstance(self.verbose, bool):
            raise ValueError("The argument `verbose` has to be of type bool.")

        
        