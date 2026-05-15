import torch


class SegmentationMetrics:
    def __init__(self, num_classes=3, device="cpu"):
        self.num_classes = num_classes
        self.confusion = torch.zeros(num_classes, num_classes, dtype=torch.float64, device=device)

    def update(self, logits, target):
        pred = torch.argmax(logits, dim=1)
        pred = pred.view(-1)
        target = target.view(-1)
        valid = (target >= 0) & (target < self.num_classes)
        pred = pred[valid]
        target = target[valid]
        index = target * self.num_classes + pred
        hist = torch.bincount(index, minlength=self.num_classes ** 2).reshape(self.num_classes, self.num_classes)
        self.confusion += hist

    def compute(self):
        eps = 1e-8
        hist = self.confusion
        diag = torch.diag(hist)
        total = hist.sum()
        pixel_acc = diag.sum() / (total + eps)
        union = hist.sum(dim=1) + hist.sum(dim=0) - diag
        iou = diag / (union + eps)
        dice = 2.0 * diag / (hist.sum(dim=1) + hist.sum(dim=0) + eps)
        return {
            "pixel_acc": pixel_acc.item(),
            "miou": iou.mean().item(),
            "mean_dice": dice.mean().item(),
            "iou_per_class": iou.detach().cpu().tolist(),
            "dice_per_class": dice.detach().cpu().tolist(),
        }
