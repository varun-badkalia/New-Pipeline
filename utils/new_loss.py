import torch
import torch.nn as nn
import torch.nn.functional as F



class SAAIBrokerLoss(nn.Module):
    """
    Enhanced loss function for multimodal RGBT crowd counting with
    density, domain, count, SSIM, and regional losses.
    """
    def __init__(self,
                 alpha=0.1,     # density loss weight
                 beta=1.0,      # count loss weight (increased)
                 gamma=1.0,     # domain loss weight
                 w_ssim=0.5,    # SSIM loss weight
                 w_regional=0.1 # regional loss weight
                 ):
        super(SAAIBrokerLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.w_ssim = w_ssim
        self.w_regional = w_regional

        self.ssim_loss_fn = SSIMLoss()
        self.regional_loss_fn = RegionalLoss()

    def forward(self, pred_density, gt_density, keypoints_list, domain_pred_rgb=None, domain_pred_thermal=None):

        """
        Args:
            preds: predicted density maps [B, 1, H, W]
            gts: GT density maps [B, 1, H, W]
            keypoints_list: list of keypoints per image
            domain_loss: scalar tensor from domain classifier
        Returns:
            total_loss, loss_dict
        """
        B, _, H, W = preds.shape
        device = preds.device

        # 1️⃣ Density loss — scale by pixel count so magnitude matters
        density_loss = F.mse_loss(preds, gts) * (H * W)

        # 2️⃣ Count loss — L1 between predicted and actual person count
        pred_counts = preds.sum(dim=(2,3)).squeeze()      # [B]
        gt_counts = torch.tensor(
            [len(k) for k in keypoints_list],
            dtype=torch.float32, device=device
        )
        count_loss = F.l1_loss(pred_counts, gt_counts)

        # 3️⃣ SSIM loss (for structure preservation)
        ssim_loss = self.ssim_loss_fn(preds, gts)

        # 4️⃣ Regional loss (region-level count consistency)
        regional_loss = self.regional_loss_fn(preds, gts)

        # 5️⃣ Domain loss
        dom_loss = domain_loss.mean() if domain_loss is not None else torch.tensor(0.0, device=device)

        # 6️⃣ Weighted total loss
        total_loss = (
            self.alpha * density_loss +
            self.beta * count_loss +
            self.gamma * dom_loss +
            self.w_ssim * ssim_loss +
            self.w_regional * regional_loss
        )

        loss_dict = {
            'total': total_loss.item(),
            'density': density_loss.item(),
            'count': count_loss.item(),
            'domain': dom_loss.item(),
            'ssim': ssim_loss.item(),
            'regional': regional_loss.item()
        }
        return total_loss, loss_dict


# -------------------------------------------------
# SSIM loss
# -------------------------------------------------
import pytorch_msssim

class SSIMLoss(nn.Module):
    def __init__(self):
        super(SSIMLoss, self).__init__()
        self.ssim = pytorch_msssim.SSIM(data_range=1.0, size_average=True, channel=1)

    def forward(self, pred, gt):
        return 1 - self.ssim(pred, gt)


# -------------------------------------------------
# Regional loss
# -------------------------------------------------
class RegionalLoss(nn.Module):
    """
    Divide density map into fixed regions and penalize count mismatch per region.
    Works well with gt_density maps.
    """
    def __init__(self, grid=(4,4)):  # 4x4 = 16 regions
        super(RegionalLoss, self).__init__()
        self.grid = grid

    def forward(self, pred, gt):
        B, _, H, W = pred.shape
        gh, gw = self.grid
        region_h = H // gh
        region_w = W // gw
        loss = 0.0

        for i in range(gh):
            for j in range(gw):
                ph_start, ph_end = i*region_h, (i+1)*region_h
                pw_start, pw_end = j*region_w, (j+1)*region_w
                region_pred = pred[:, :, ph_start:ph_end, pw_start:pw_end].sum(dim=(2,3))
                region_gt   = gt[:, :, ph_start:ph_end, pw_start:pw_end].sum(dim=(2,3))
                loss += torch.mean(torch.abs(region_pred - region_gt))

        return loss / (gh * gw)
