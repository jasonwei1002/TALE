from torch import nn

import configs
from models.JEPA import JEPA
from models.predictor import Predictor
from models.utils import apply_mask
from models.vision_transformer import VisionTransformer


class MAE(nn.Module):
  """Masked autoencoder with the JEPA encoder, masks and predictor (Stage-1 control for the JEPA objective).

  Same encoder and block masks as JEPA; the predictor acts as the decoder and a linear head maps its
  output to the raw samples of each masked patch (12 leads x patch_size), trained with MSE on
  per-patch normalized targets (MAE's norm_pix_loss). There is no momentum encoder: `target_encoder`
  is the encoder itself, so probing and the Stage-2 loader (`target_encoder.*` keys) work unchanged.
  """
  def __init__(self, config: configs.pretrain.Config, momentum_schedule=None, use_sdp_kernel=True):
    super().__init__()
    self.config = config
    self.encoder = VisionTransformer(config, use_sdp_kernel=use_sdp_kernel)
    self.predictor = Predictor(config, use_sdp_kernel=use_sdp_kernel)
    self.head = nn.Linear(config.dim, config.num_channels * config.patch_size)
    nn.init.trunc_normal_(self.head.weight, mean=0., std=0.02)
    nn.init.zeros_(self.head.bias)
    self.target_encoder = self.encoder

  def patchify(self, x):  # (B, C, L) -> (B, N, C * patch_size), patch i = samples [i*P, (i+1)*P) of all leads
    B, C, L = x.size()
    P = self.config.patch_size
    return x.reshape(B, C, L // P, P).permute(0, 2, 1, 3).reshape(B, L // P, C * P)

  def forward(self, x, mask_encoder, mask_predictor):
    target = apply_mask(self.patchify(x), mask_predictor)
    mean, var = target.mean(dim=-1, keepdim=True), target.var(dim=-1, keepdim=True)
    target = (target - mean) / (var + 1e-6) ** 0.5
    z = self.encoder(x, mask_encoder)
    z = self.predictor(z, mask_encoder, mask_predictor)
    pred = self.head(z)
    return ((pred.float() - target.float()) ** 2).mean()

  get_optimizer = JEPA.get_optimizer
