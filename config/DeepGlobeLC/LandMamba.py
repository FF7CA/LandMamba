from torch.utils.data import DataLoader
from geoseg.losses import *
from geoseg.datasets.DeepGlobeLC import *
from tools.utils import Lookahead
from tools.utils import process_model_params


# training hparam
max_epoch = 60
ignore_index = len(CLASSES)
train_batch_size = 56
val_batch_size = 56
lr = 1e-3
weight_decay = 0.0025
backbone_lr = 1e-3
backbone_weight_decay = 0.0025
num_classes = len(CLASSES)
classes = CLASSES

weights_name = "LandMamba"
weights_path = "/root/autodl-tmp/model_weights/DeepGlobeLC/{}".format(weights_name)
test_weights_name = weights_name
log_name = "/root/autodl-tmp/model_weights/DeepGlobeLC/{}/lightning_logs/DeepGlobeLC_log".format(weights_name)
monitor = 'val_mIoU'
monitor_mode = 'max'
save_top_k = 1
save_last = False
check_val_every_n_epoch = 1
pretrained_ckpt_path = False

gpus = 'auto'
resume_ckpt_path = None

# define the network
from geoseg.models.LandMamba import LandMamba
net = LandMamba(num_classes=num_classes)

# define the loss
loss = JointLoss(SoftCrossEntropyLoss(smooth_factor=0.05, ignore_index=ignore_index),
                 DiceLoss(smooth=0.05, ignore_index=ignore_index), 1.0, 1.0)
use_aux_loss = False

# define the dataloader
train_dataset = DeepGlobeLCDataset(data_root=data_path, mode='train', mosaic_ratio=0.25, transform=get_training_transform())
val_dataset = DeepGlobeLCDataset(data_root=data_path, mode='val', transform=get_validation_transform())
test_dataset = DeepGlobeLCDataset(data_root=data_path, mode='test', transform=get_test_transform())

train_loader = DataLoader(dataset=train_dataset,
                        batch_size=train_batch_size,
                        num_workers=4,
                        pin_memory=True,
                        shuffle=True,
                        drop_last=True,
                        persistent_workers=True)

val_loader = DataLoader(dataset=val_dataset,
                        batch_size=val_batch_size,
                        num_workers=4,
                        shuffle=False,
                        pin_memory=True,
                        drop_last=False,
                        persistent_workers=True)

######################## optimizer_config ######################
layerwise_params = {"backbone.*": dict(lr=backbone_lr, weight_decay=backbone_weight_decay)}
net_params = process_model_params(net, layerwise_params=layerwise_params)
base_optimizer = torch.optim.AdamW(net_params, lr=lr, weight_decay=weight_decay)
optimizer = Lookahead(base_optimizer)
lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2)
