import torch
import torch.nn.functional as F
import torch.nn as nn

import numpy as np
import os, argparse
import cv2
# from models.TCINet import TCINet
# from models.TCINet1 import TCINet#RGBT-low
from models.TCINet2 import TCINet#RGBT-the final model!!!

##XR
from models.TCINet_wodca import TCINet_wodca
from models.TCINet_wodcaH import TCINet_wodcaH
from models.TCINet_wodcaW import TCINet_wodcaW
from models.TCINet_wodcaC import TCINet_wodcaC
from models.TCINet_woaclcross import TCINet_woaclcross
from models.TCINet_woaclintra import TCINet_woaclintra
from models.TCINet_woacl import TCINet_woacl
from models.TCINet_woSGFI import TCINet_woSGFI

from data import Test_dataset, Test_dataset2
import torch.utils.data as data
from datetime import datetime

# import os
# os.environ['CUDA_VISIBLE_DEVICES']="1"

parser = argparse.ArgumentParser()

parser.add_argument('--test_path',type=str,default='RGBT_dataset/test/VT5000',help='test dataset path')
# parser.add_argument('--test_path',type=str,default='RGBT_dataset/RGBD_for_test/STERE',help='test dataset path')
opt = parser.parse_args()

dataset_path = opt.test_path


def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--model', type=str, default='TCINet_woSGFI',
                        choices=['full', 'no_attention', 'no_fusion', 'no_aux'],
                        help='Ablation model setting')

    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=8)
    parser.add_argument('--epoch', type=int, default=50, help='epoch number')

    return parser.parse_args()


args = get_args()

# load the model

if args.model == 'full':
    model = nn.DataParallel(TCINet())
elif args.model == 'TCINet_wodca':
    model = nn.DataParallel(TCINet_wodca() )
elif args.model == 'TCINet_wodcaH':
    model = nn.DataParallel(TCINet_wodcaH())
elif args.model == 'TCINet_wodcaW':
    model = nn.DataParallel(TCINet_wodcaW())
elif args.model == 'TCINet_wodcaC':
    model = nn.DataParallel(TCINet_wodcaC())
elif args.model == 'TCINet_woaclcross':
    model = nn.DataParallel(TCINet_woaclcross())
elif args.model == 'TCINet_woaclintra':
    model = nn.DataParallel(TCINet_woaclintra())
elif args.model == 'TCINet_woacl':
    model = nn.DataParallel(TCINet_woacl())
elif args.model == 'TCINet_woSGFI':
    model = nn.DataParallel(TCINet_woSGFI())
else:
    raise ValueError(f"Unknown model type: {args.model}")

# model = nn.DataParallel(TCINet())
image_root = dataset_path + '/RGB/'
gt_root = dataset_path +'/GT/'
depth_root=dataset_path +'/T/'
test_dataset=Test_dataset(image_root, gt_root,depth_root, 384)
batch= 128
data_loader= data.DataLoader(dataset=test_dataset,
    batch_size=batch,
    shuffle=False,
    num_workers=4,
    pin_memory=True)

#test start
save_path=f'{args.model}/rgbt/'
if not os.path.exists(save_path):
    os.makedirs(save_path)
now = datetime.now()
dt_string = now.strftime(".%d.%m.%Y_%H-%M-%S")  # 替换冒号避免路径问题
save_dir = os.path.join(save_path, f"Test_map{dt_string}")
os.makedirs(save_dir, exist_ok=True)


# for checkp in range(20, 120+1):#1，,121
for checkp in range(40, 60+1):#1，,121

    if checkp % 1 ==0:
    
        with torch.no_grad():
            # modelpath= '/media/yxy/Doc/model/TCINet_woSGFI/rgbt/Time.06.04.2026_22-24-16/BBSNet_epoch_' + str(checkp)+ '.pth'
            modelpath= '/media/yxy/Doc/model/TCINet_woSGFI/rgbt/Time.06.04.2026_22-24-16/BBSNet_epoch_48.pth'  #跑Test

            model.load_state_dict(torch.load(modelpath))
        
            model.cuda()
            model.eval()
            save_path = './'+save_dir+'/VT5000/'+str(checkp)+ '/'
            if not os.path.exists(save_path):
                os.makedirs(save_path)
            loss_e= 0

            for i, (image, gt_shape, depth, name) in enumerate(data_loader):
                print('batch {:4d}'.format(i))
                image = image.cuda()
                depth = depth.cuda()
                
                bz= image.shape[0]
                pred,_,_,_,_,_,_ = model(image, depth)

                for j in range(bz):
                    res2= pred[j]
                    res2 = torch.sigmoid(res2).data.cpu().numpy().squeeze()
                    name2= name[j]
                    res2 = (res2 - res2.min()) / (res2.max() - res2.min() + 1e-8)
                    res2= res2*255
                    cv2.imwrite(save_path+ name2, res2)
            print('Test Done!', checkp)


# #####VT1000
# dataset_path= './VT1000/'
# image_root = dataset_path + '/RGB/'
# gt_root = dataset_path +  '/GT/'
# depth_root=dataset_path +'/T/'
# test_dataset=Test_dataset2(image_root, gt_root,depth_root, 384)
# batch= 1
# data_loader= data.DataLoader(dataset=test_dataset,
#     batch_size=batch,
#     shuffle=False,
#     num_workers=4,
#     pin_memory=True)
# for checkp in range(1, 120+1):
#     if checkp % 1 ==0:
#         with torch.no_grad():
#             modelpath= './BBSNet_cpts/BBSNet_epoch_' + str(checkp)+ '.pth'
#             model.load_state_dict(torch.load(modelpath))

#             model.cuda()
#             model.eval()
#             save_path = './test_maps/VT1000/'+str(checkp)+ '/'
#             if not os.path.exists(save_path):
#                 os.makedirs(save_path)
#             loss_e= 0

#             for i, (image, gt_shape, depth, name) in enumerate(data_loader):
    
#                 print('batch {:4d}'.format(i))
#                 image = image.cuda()
#                 depth = depth.cuda()
#                 bz= image.shape[0]
#                 pred,_,_,_,_,_,_ = model(image, depth)

#                 for j in range(bz):
#                     res2= pred[j]
#                     res2 = torch.sigmoid(res2).data.cpu().numpy().squeeze()
#                     name2= name[j]
#                     res2 = (res2 - res2.min()) / (res2.max() - res2.min() + 1e-8)
#                     res2= res2*255
#                     cv2.imwrite(save_path+ name2, res2)

#             print('Test Done!', checkp)

# # #####VT821
# # dataset_path= './VT821'
# image_root = dataset_path + '/RGB/'
# gt_root = dataset_path +  '/GT/'
# depth_root=dataset_path +'/T/'
# test_dataset=Test_dataset2(image_root, gt_root,depth_root, 384)
# batch= 1
# data_loader= data.DataLoader(dataset=test_dataset,
#     batch_size=batch,
#     shuffle=False,
#     num_workers=4,
#     pin_memory=True)
# for checkp in range(1, 120+1):
#     if checkp % 1 ==0:
#         with torch.no_grad():
#             modelpath= './BBSNet_cpts/BBSNet_epoch_' + str(checkp)+ '.pth'
#             model.load_state_dict(torch.load(modelpath))
#             model.cuda()
#             model.eval()
#             save_path = './test_maps/VT821/'+str(checkp)+ '/'
#             if not os.path.exists(save_path):
#                 os.makedirs(save_path)
#             loss_e= 0
#             for i, (image, gt_shape, depth, name) in enumerate(data_loader):
#                 print('batch {:4d}'.format(i))
#                 image = image.cuda()
#                 depth = depth.cuda()
#                 bz= image.shape[0]
#                 pred,_,_,_,_,_,_ = model(image, depth)
#                 for j in range(bz):
#                     res2= pred[j]
#                     res2 = torch.sigmoid(res2).data.cpu().numpy().squeeze()
#                     name2= name[j]
#                     res2 = (res2 - res2.min()) / (res2.max() - res2.min() + 1e-8)
#                     res2= res2*255
#                     cv2.imwrite(save_path+ name2, res2)

#             print('Test Done!', checkp)


#RGBD
# =============================================================================
# # load the model
# model = nn.DataParallel(TCINet())
# image_root = dataset_path + '/RGB/'
# gt_root = dataset_path +'/GT/'
# depth_root=dataset_path +'/depth/'
# test_dataset=Test_dataset(image_root, gt_root,depth_root, 384)
# batch= 128
# data_loader= data.DataLoader(dataset=test_dataset,
#     batch_size=batch,
#     shuffle=False,
#     num_workers=4,
#     pin_memory=True)

# #test start
# save_path=f'{args.model}/rgbd/'
# if not os.path.exists(save_path):
#     os.makedirs(save_path)
# now = datetime.now()
# dt_string = now.strftime(".%d.%m.%Y_%H-%M-%S")  # 替换冒号避免路径问题
# save_dir = os.path.join(save_path, f"Test_map{dt_string}")
# os.makedirs(save_dir, exist_ok=True)

# for checkp in range(20, 120+1):
#     if checkp % 1 ==0:
    
#         with torch.no_grad():
#             modelpath= 'full/rgbd/Time.03.02.2026_00-48-00/BBSNet_epoch_' + str(checkp)+ '.pth'
#             model.load_state_dict(torch.load(modelpath))
        
#             model.cuda()
#             model.eval()
#             save_path = './'+save_dir+'/NLPR/'+str(checkp)+ '/'
#             if not os.path.exists(save_path):
#                 os.makedirs(save_path)
#             loss_e= 0

#             for i, (image, gt_shape, depth, name) in enumerate(data_loader):
#                 print('batch {:4d}'.format(i))
#                 image = image.cuda()
#                 depth = depth.cuda()
                
#                 bz= image.shape[0]
#                 pred,_,_,_,_,_,_ = model(image, depth)

#                 for j in range(bz):
#                     res2= pred[j]
#                     res2 = torch.sigmoid(res2).data.cpu().numpy().squeeze()
#                     name2= name[j]
#                     res2 = (res2 - res2.min()) / (res2.max() - res2.min() + 1e-8)
#                     res2= res2*255
#                     cv2.imwrite(save_path+ name2, res2)
#             print('Test Done!', checkp)
# # =============================================================================
