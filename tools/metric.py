import numpy as np
import cv2
from scipy.ndimage import distance_transform_edt

class Evaluator(object):
    def __init__(self, num_class):
        self.num_class = num_class
        self.confusion_matrix = np.zeros((self.num_class,) * 2)
        self.eps = 1e-8

        self.total_biou = 0
        self.total_l1_error = 0
        self.image_count = 0

    def get_tp_fp_tn_fn(self):
        tp = np.diag(self.confusion_matrix)
        fp = self.confusion_matrix.sum(axis=0) - np.diag(self.confusion_matrix)
        fn = self.confusion_matrix.sum(axis=1) - np.diag(self.confusion_matrix)
        tn = np.diag(self.confusion_matrix).sum() - np.diag(self.confusion_matrix)
        return tp, fp, tn, fn

    def Precision(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        precision = tp / (tp + fp)
        return precision

    def Recall(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        recall = tp / (tp + fn)
        return recall

    def F1(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        Precision = tp / (tp + fp)
        Recall = tp / (tp + fn)
        F1 = (2.0 * Precision * Recall) / (Precision + Recall)
        return F1

    def OA(self):
        OA = np.diag(self.confusion_matrix).sum() / (self.confusion_matrix.sum() + self.eps)
        return OA

    def Intersection_over_Union(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        IoU = tp / (tp + fn + fp)
        return IoU

    def Dice(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        Dice = 2 * tp / ((tp + fp) + (tp + fn))
        return Dice

    def Pixel_Accuracy_Class(self):
        #         TP                                  TP+FP
        Acc = np.diag(self.confusion_matrix) / (self.confusion_matrix.sum(axis=0) + self.eps)
        return Acc

    def Frequency_Weighted_Intersection_over_Union(self):
        freq = np.sum(self.confusion_matrix, axis=1) / (np.sum(self.confusion_matrix) + self.eps)
        iou = self.Intersection_over_Union()
        FWIoU = (freq[freq > 0] * iou[freq > 0]).sum()
        return FWIoU

    def _generate_matrix(self, gt_image, pre_image):
        mask = (gt_image >= 0) & (gt_image < self.num_class)
        label = self.num_class * gt_image[mask].astype('int') + pre_image[mask]
        count = np.bincount(label, minlength=self.num_class ** 2)
        confusion_matrix = count.reshape(self.num_class, self.num_class)
        return confusion_matrix

    def add_batch(self, gt_image, pre_image):
        assert gt_image.shape == pre_image.shape, 'pre_image shape {}, gt_image shape {}'.format(pre_image.shape,
                                                                                                 gt_image.shape)
        self.confusion_matrix += self._generate_matrix(gt_image, pre_image)

    def reset(self):
        self.confusion_matrix = np.zeros((self.num_class,) * 2)
        
    def Accuracy(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        accuracy = (tp + tn) / (tp + fn + fp + tn + self.eps)
        return accuracy
    
    def Specificity(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        specificity = tn / (tn + fp + self.eps)
        return specificity
    
    def JAC(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        jac = tp / (tp + fp + fn + self.eps)
        return jac
    
    def MCC(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        mcc = (tp * tn - fp * fn) / np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn) + self.eps)
        return mcc
    
    def KC(self):
        tp, fp, tn, fn = self.get_tp_fp_tn_fn()
        total = tp + fp + tn + fn + self.eps
        po = (tp + tn) / total
        pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (total * total)
        kappa = (po - pe) / (1 - pe + self.eps)
        return kappa

    def _calculate_boundary_iou(self, gt, pre, dilation_width=20):

        def get_boundary(mask):
            kernel = np.ones((3, 3), np.uint8)

            mask_dilate = cv2.dilate(mask.astype(np.uint8), kernel, iterations=dilation_width)
            mask_erode = cv2.erode(mask.astype(np.uint8), kernel, iterations=dilation_width)
            return (mask_dilate - mask_erode) > 0


        gt_boundary = get_boundary(gt == 1)
        pre_boundary = get_boundary(pre == 1)

        intersection = ((gt_boundary & (gt == 1)) & (pre_boundary & (pre == 1))).sum()
        union = ((gt_boundary & (gt == 1)) | (pre_boundary & (pre == 1))).sum()

        return intersection / (union + self.eps)

    def _calculate_l1_boundary_error(self, gt, pre):

        def extract_edge(mask):
            edge = cv2.Canny((mask * 255).astype(np.uint8), 100, 200)
            return edge > 0

        gt_edge = extract_edge(gt == 1)
        pre_edge = extract_edge(pre == 1)

        if not pre_edge.any(): return 0.0
        

        dist_transform = distance_transform_edt(~gt_edge)

        return dist_transform[pre_edge].mean()


    def add_batch(self, gt_image, pre_image):
        assert gt_image.shape == pre_image.shape
        self.confusion_matrix += self._generate_matrix(gt_image, pre_image)
        

        if len(gt_image.shape) == 3:
            for i in range(gt_image.shape[0]):
                self.total_biou += self._calculate_boundary_iou(gt_image[i], pre_image[i])
                self.total_l1_error += self._calculate_l1_boundary_error(gt_image[i], pre_image[i])
                self.image_count += 1
        else:
            self.total_biou += self._calculate_boundary_iou(gt_image, pre_image)
            self.total_l1_error += self._calculate_l1_boundary_error(gt_image, pre_image)
            self.image_count += 1

    def Boundary_IoU(self):
        return self.total_biou / (self.image_count + self.eps)

    def L1_Boundary_Error(self):
        return self.total_l1_error / (self.image_count + self.eps)

    def _generate_matrix(self, gt_image, pre_image):
        mask = (gt_image >= 0) & (gt_image < self.num_class)
        label = self.num_class * gt_image[mask].astype('int') + pre_image[mask]
        count = np.bincount(label, minlength=self.num_class ** 2)
        return count.reshape(self.num_class, self.num_class)

    def reset(self):
        self.confusion_matrix = np.zeros((self.num_class,) * 2)
        self.total_biou = 0
        self.total_l1_error = 0
        self.image_count = 0

if __name__ == '__main__':

    gt = np.array([[0, 2, 1],
                   [1, 2, 1],
                   [1, 0, 1]])

    pre = np.array([[0, 1, 1],
                   [2, 0, 1],
                   [1, 1, 1]])

    eval = Evaluator(num_class=3)
    eval.add_batch(gt, pre)
    print(eval.confusion_matrix)
    print(eval.get_tp_fp_tn_fn())
    print(eval.Precision())
    print(eval.Recall())
    print(eval.Intersection_over_Union())
    print(eval.OA())
    print(eval.F1())
    print(eval.Frequency_Weighted_Intersection_over_Union())
