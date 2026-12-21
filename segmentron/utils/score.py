"""Evaluation Metrics for Semantic Segmentation"""
import torch
import numpy as np
import copy

from .distributed import all_reduce_sum

__all__ = ['SegmentationMetric', 'batch_pix_accuracy', 'batch_pix_accuracy_legacy', 'batch_intersection_union',
           'pixelAccuracy', 'intersectionAndUnion', 'hist_info', 'compute_score']


class SegmentationMetric(object):
    """Computes pixAcc, mIoU and the mean class accuracy (mAcc). With distributed=True each process accumulates
    its own images and the getters sum the counts of all processes, so every process must call them (in the
    same order); the processes may have different numbers of images.
    """

    def __init__(self, nclass, distributed):
        super(SegmentationMetric, self).__init__()
        self.nclass = nclass
        self.distributed = distributed
        self.reset()

    def update(self, preds, labels):
        """Updates the internal evaluation result.

        Parameters
        ----------
        labels : 'NumpyArray' or list of `NumpyArray`
            The labels of the data.
        preds : 'NumpyArray' or list of `NumpyArray`
            Predicted values.
        """

        def evaluate_worker(self, pred, label):
            # negative labels are ignored; larger ones would count as labelled pixels that are never correct
            if (label >= self.nclass).any():
                raise ValueError('labels {} are not class ids of the {} classes; check the mask encoding'.format(
                    torch.unique(label[label >= self.nclass])[:10].tolist(), self.nclass))
            correct, labeled = batch_pix_accuracy(pred, label)
            correct_legacy, _ = batch_pix_accuracy_legacy(pred, label)
            inter, union, area_lab = batch_intersection_union(pred, label, self.nclass, return_label_area=True)
            self.stats += torch.cat([torch.stack([correct.cpu(), correct_legacy.cpu(), labeled.cpu()]).double(),
                                     inter.double(), union.double(), area_lab.double()])
            self._reduced = None

        if isinstance(preds, torch.Tensor):
            evaluate_worker(self, preds, labels)
        elif isinstance(preds, (list, tuple)):
            for (pred, label) in zip(preds, labels):
                evaluate_worker(self, pred, label)

    def get(self, return_category_iou=False, local=False):
        """Gets the current evaluation result: pixAcc and mIoU (and the per-class IoU). local=True uses this
        process's images only, without communication, e.g. for a running log inside the evaluation loop.
        """
        total = self._totals(local)
        pixAcc = 1.0 * total['correct'] / (2.220446049250313e-16 + total['label'])  # remove np.spacing(1)
        IoU = 1.0 * total['inter'] / (2.220446049250313e-16 + total['union'])
        mIoU = IoU.mean().item()
        if return_category_iou:
            return pixAcc, mIoU, IoU.cpu().numpy()
        return pixAcc, mIoU

    def get_class_accuracy(self):
        """Mean class accuracy (mAcc, e.g. TROSD Table 4) over the classes present in the GT, and per class."""
        total = self._totals()
        acc = (total['inter'] / total['area_label']).numpy()
        return float(np.nanmean(acc)), acc

    def get_legacy_pixacc(self):
        """pixAcc as computed by SegmenTron/Trans2Seg (argmax of truncated logits); see batch_pix_accuracy_legacy."""
        total = self._totals()
        return 1.0 * total['correct_legacy'] / (2.220446049250313e-16 + total['label'])

    def _totals(self, local=False):
        """Counts summed over all processes (one all_reduce per update/get cycle)."""
        if local:
            stats, n = self.stats, self.nclass
            return {'correct': stats[0].item(), 'label': stats[2].item(),
                    'inter': stats[3:3 + n], 'union': stats[3 + n:3 + 2 * n]}
        if self._reduced is None:
            stats = all_reduce_sum(self.stats.clone()) if self.distributed else self.stats
            n = self.nclass
            self._reduced = {'correct': stats[0].item(), 'correct_legacy': stats[1].item(), 'label': stats[2].item(),
                             'inter': stats[3:3 + n], 'union': stats[3 + n:3 + 2 * n], 'area_label': stats[3 + 2 * n:]}
        return self._reduced

    def reset(self):
        """Resets the internal evaluation result to initial state."""
        # correct, correct (legacy), labelled, then the per-class intersection, union and label areas
        self.stats = torch.zeros(3 + 3 * self.nclass, dtype=torch.float64)
        self._reduced = None


def batch_pix_accuracy(output, target):
    """PixAcc"""
    # inputs are numpy array, output 4D, target 3D
    predict = torch.argmax(output, 1) + 1
    target = target.long() + 1

    pixel_labeled = torch.sum(target > 0)#.item()
    pixel_correct = torch.sum((predict == target) * (target > 0))#.item()
    assert pixel_correct <= pixel_labeled, "Correct area should be smaller than Labeled"
    return pixel_correct, pixel_labeled


def batch_pix_accuracy_legacy(output, target):
    """PixAcc of the original SegmenTron code, which the Trans10K-v2 'Acc' columns were probably computed with.
    It takes the argmax of the logits truncated to integers, so ties between classes with the same integer
    part go to the lowest class index."""
    predict = torch.argmax(output.long(), 1) + 1
    target = target.long() + 1

    pixel_labeled = torch.sum(target > 0)
    pixel_correct = torch.sum((predict == target) * (target > 0))
    return pixel_correct, pixel_labeled


def batch_intersection_union(output, target, nclass, return_label_area=False):
    """mIoU"""
    # inputs are numpy array, output 4D, target 3D
    mini = 1
    maxi = nclass
    nbins = nclass
    predict = torch.argmax(output, 1) + 1
    target = target.float() + 1

    predict = predict.float() * (target > 0).float()
    intersection = predict * (predict == target).float()
    # areas of intersection and union
    # element 0 in intersection occur the main difference from np.bincount. set boundary to -1 is necessary.
    area_inter = torch.histc(intersection.cpu(), bins=nbins, min=mini, max=maxi)
    area_pred = torch.histc(predict.cpu(), bins=nbins, min=mini, max=maxi)
    area_lab = torch.histc(target.cpu(), bins=nbins, min=mini, max=maxi)
    area_union = area_pred + area_lab - area_inter
    assert torch.sum(area_inter > area_union).item() == 0, "Intersection area should be smaller than Union area"
    if return_label_area:
        return area_inter.float(), area_union.float(), area_lab.float()
    return area_inter.float(), area_union.float()


def pixelAccuracy(imPred, imLab):
    """
    This function takes the prediction and label of a single image, returns pixel-wise accuracy
    To compute over many images do:
    for i = range(Nimages):
         (pixel_accuracy[i], pixel_correct[i], pixel_labeled[i]) = \
            pixelAccuracy(imPred[i], imLab[i])
    mean_pixel_accuracy = 1.0 * np.sum(pixel_correct) / (np.spacing(1) + np.sum(pixel_labeled))
    """
    # Remove classes from unlabeled pixels in gt image.
    # We should not penalize detections in unlabeled portions of the image.
    pixel_labeled = np.sum(imLab >= 0)
    pixel_correct = np.sum((imPred == imLab) * (imLab >= 0))
    pixel_accuracy = 1.0 * pixel_correct / pixel_labeled
    return (pixel_accuracy, pixel_correct, pixel_labeled)


def intersectionAndUnion(imPred, imLab, numClass):
    """
    This function takes the prediction and label of a single image,
    returns intersection and union areas for each class
    To compute over many images do:
    for i in range(Nimages):
        (area_intersection[:,i], area_union[:,i]) = intersectionAndUnion(imPred[i], imLab[i])
    IoU = 1.0 * np.sum(area_intersection, axis=1) / np.sum(np.spacing(1)+area_union, axis=1)
    """
    # Remove classes from unlabeled pixels in gt image.
    # We should not penalize detections in unlabeled portions of the image.
    imPred = imPred * (imLab >= 0)

    # Compute area intersection:
    intersection = imPred * (imPred == imLab)
    (area_intersection, _) = np.histogram(intersection, bins=numClass, range=(1, numClass))

    # Compute area union:
    (area_pred, _) = np.histogram(imPred, bins=numClass, range=(1, numClass))
    (area_lab, _) = np.histogram(imLab, bins=numClass, range=(1, numClass))
    area_union = area_pred + area_lab - area_intersection
    return (area_intersection, area_union)


def hist_info(pred, label, num_cls):
    assert pred.shape == label.shape
    k = (label >= 0) & (label < num_cls)
    labeled = np.sum(k)
    correct = np.sum((pred[k] == label[k]))

    return np.bincount(num_cls * label[k].astype(int) + pred[k], minlength=num_cls ** 2).reshape(num_cls,
                                                                                                 num_cls), labeled, correct


def compute_score(hist, correct, labeled):
    iu = np.diag(hist) / (hist.sum(1) + hist.sum(0) - np.diag(hist))
    mean_IU = np.nanmean(iu)
    mean_IU_no_back = np.nanmean(iu[1:])
    freq = hist.sum(1) / hist.sum()
    # freq_IU = (iu[freq > 0] * freq[freq > 0]).sum()
    mean_pixel_acc = correct / labeled

    return iu, mean_IU, mean_IU_no_back, mean_pixel_acc
