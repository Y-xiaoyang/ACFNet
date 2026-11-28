# -*- coding: utf-8 -*-


import torch
from torch import nn
from torch.nn import functional as F
from models.swinNet import SwinTransformer


class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(ChannelAttention, self).__init__()

        self.max_pool = nn.AdaptiveMaxPool2d(1)

        self.fc1 = nn.Conv2d(in_planes, in_planes // 16, 1, bias=False)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Conv2d(in_planes // 16, in_planes, 1, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out = self.fc2(self.relu1(self.fc1(self.max_pool(x))))
        out = max_out
        return torch.sigmoid(out)

class BasicConv2d_relu(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1):
        super(BasicConv2d_relu, self).__init__()
        self.conv = nn.Conv2d(in_planes, out_planes,
                              kernel_size=kernel_size, stride=stride,
                              padding=padding, dilation=dilation, bias=False)
        self.bn = nn.BatchNorm2d(out_planes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.relu(self.bn(x))
        return x


  
class HeightAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(HeightAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d((None, 1))  # 压缩 W 维，保留 H
        self.max_pool = nn.AdaptiveMaxPool2d((None, 1))

        self.fc1 = nn.Conv2d(1, 1, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(1, 1, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):  # x: [B, C, H, W]
        # 压缩通道维
        avg_pool = torch.mean(self.avg_pool(x), dim=1, keepdim=True)  # [B, 1, H, 1]
        max_pool, _ = torch.max(self.max_pool(x), dim=1, keepdim=True)  # [B, 1, H, 1]

        avg_out = self.fc2(self.relu(self.fc1(avg_pool)))
        max_out = self.fc2(self.relu(self.fc1(max_pool)))
        out = avg_out + max_out
        return self.sigmoid(out)  # [B, 1, H, 1]    
    
class WidthAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super(WidthAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d((1, None))  # 压缩 H 维，保留 W
        self.max_pool = nn.AdaptiveMaxPool2d((1, None))

        self.fc1 = nn.Conv2d(1, 1, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(1, 1, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):  # x: [B, C, H, W]
        # 压缩通道维
        avg_pool = torch.mean(self.avg_pool(x), dim=1, keepdim=True)  # [B, 1, 1, W]
        max_pool, _ = torch.max(self.max_pool(x), dim=1, keepdim=True)  # [B, 1, 1, W]

        avg_out = self.fc2(self.relu(self.fc1(avg_pool)))
        max_out = self.fc2(self.relu(self.fc1(max_pool)))
        out = avg_out + max_out
        return self.sigmoid(out)  # [B, 1, 1, W]
    

   
class ACL(nn.Module):
    
    def __init__(self, in_channels, out_channels, stride = 1):
        super(ACL, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size = 3, stride = stride, padding = 1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.ReLU = nn.ReLU(inplace = True) # in relu inplace = true
        self.conv2 = nn.Conv2d(in_channels, out_channels, kernel_size = 3, padding = 1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv3 = nn.Conv2d(in_channels, out_channels, kernel_size = 3, padding = 1)
        self.bn3 = nn.BatchNorm2d(out_channels)
        if stride != 1 or out_channels != in_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size = 1, stride = stride),
                nn.BatchNorm2d(out_channels))
        else:
            self.shortcut = None
        
        self.ca_c = ChannelAttention(out_channels)
        self.ca_h = HeightAttention(out_channels)
        self.ca_w = WidthAttention(out_channels)
        
        self.ca_c2 = ChannelAttention(out_channels)
        self.ca_h2 = HeightAttention(out_channels)
        self.ca_w2 = WidthAttention(out_channels)
        
        self.ca_c3 = ChannelAttention(out_channels)
        self.ca_h3 = HeightAttention(out_channels)
        self.ca_w3 = WidthAttention(out_channels)
        
        self.fu1 =nn.Sequential(
            nn.Conv2d(4*out_channels, out_channels, kernel_size = 3, padding = 1),
            nn.BatchNorm2d(out_channels))
        self.fu2 =nn.Sequential(
            nn.Conv2d(4*out_channels, out_channels, kernel_size = 3, padding = 1),
            nn.BatchNorm2d(out_channels))
        self.fu3 =nn.Sequential(
            nn.Conv2d(4*out_channels, out_channels, kernel_size = 3, padding = 1),
            nn.BatchNorm2d(out_channels))

    def forward(self, x1,x2):
        B, C, H, W = x1.shape
        residual1 = x1
        if self.shortcut is not None:
            residual1 = self.shortcut(x1)
        out1 = self.conv1(x1)
        out1 = self.bn1(out1)
        out1 = self.ReLU(out1)
    
        out_c1 = self.ca_c(out1)*out1
        out_h1 = self.ca_h(out1)*out1
        out_w1 = self.ca_w(out1)*out1
        
   
        # 融合注意力结果
        # out = (out_c + out_h + out_w) / 3
        
        out1=self.fu1(torch.cat((out1,out_c1,out_h1,out_w1),1))
        
        residual2 = x2
        if self.shortcut is not None:
            residual2 = self.shortcut(x2)
        out2 = self.conv2(x2)
        out2 = self.bn2(out2)
        out2 = self.ReLU(out2)
    
        out_c2 = self.ca_c2(out2)*out2
        out_h2 = self.ca_h2(out2)*out2
        out_w2 = self.ca_w2(out2)*out2
        
   
        # 融合注意力结果
        # out = (out_c + out_h + out_w) / 3
        
        out2=self.fu2(torch.cat((out2,out_c2,out_h2,out_w2),1))        
        
        
        
        residual=residual1+residual2
        out3 = out1+out2+residual
        
        out3 = self.conv3(out3)
        out3 = self.bn3(out3)
        out3 = self.ReLU(out3)
    
        out_c3 = self.ca_c3(out3)*out3
        out_h3 = self.ca_h3(out3)*out3
        out_w3 = self.ca_w3(out3)*out3
        
        out3=self.fu3(torch.cat((out3,out_c3,out_h3,out_w3),1))        

        out_final = self.ReLU(out3+residual)
        
        return out_final


class SGFI(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        
        self.conv_1= BasicConv2d_relu(in_channels*2,in_channels,3,1,1)
        self.conv_2= BasicConv2d_relu(in_channels*2,in_channels,3,1,1)
        self.dec_fus4= BasicConv2d_relu(in_channels*2,in_channels,3,1,1)
        self.upsample2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.down2= nn.AvgPool2d(2,2)
    def forward(self, f4, f5):

        f5_2= self.conv_1(torch.cat([self.down2(f4), f5],dim=1))+ f5
        f4_2= self.conv_2(torch.cat([f4, self.upsample2(f5)],dim=1))+ f4

        f4= self.dec_fus4(torch.cat([f4_2,self.upsample2(f5_2)],dim=1))

        return f4

class ACFNet(nn.Module):
  def __init__(self):
    super(ACFNet, self).__init__()

    channel_decoder = 32
    # encoder
    self.rgb_swin= SwinTransformer(embed_dim=128, depths=[2,2,18,2], num_heads=[4,8,16,32])

    self.rfb5= BasicConv2d_relu(512*2,channel_decoder,3,1,1)
    self.rfb4= BasicConv2d_relu(256*2,channel_decoder,3,1,1)
    self.rfb3= BasicConv2d_relu(128*2,channel_decoder,3,1,1)
    self.rfb2= BasicConv2d_relu(64*2,channel_decoder,3,1,1)

    self.rfb5_t= BasicConv2d_relu(512*2,channel_decoder,3,1,1)
    self.rfb4_t= BasicConv2d_relu(256*2,channel_decoder,3,1,1)
    self.rfb3_t= BasicConv2d_relu(128*2,channel_decoder,3,1,1)
    self.rfb2_t= BasicConv2d_relu(64*2,channel_decoder,3,1,1)
    
    self.cro_mod_5= ACL(channel_decoder,channel_decoder)
    self.cro_mod_4= ACL(channel_decoder,channel_decoder)
    self.cro_mod_3= ACL(channel_decoder,channel_decoder)
    self.cro_mod_2= ACL(channel_decoder,channel_decoder)

    self.dec_fus_r4= SGFI(channel_decoder)
    self.dec_fus_r3= SGFI(channel_decoder)
    self.dec_fus_r2= SGFI(channel_decoder)

    self.dec_fus_t4= SGFI(channel_decoder)
    self.dec_fus_t3= SGFI(channel_decoder)
    self.dec_fus_t2= SGFI(channel_decoder)
    

    self.conv_pre_r2= nn.Conv2d(channel_decoder,1,1,1,0)
    self.conv_pre_t2= nn.Conv2d(channel_decoder,1,1,1,0)
    
    self.conv_pre_f5= nn.Conv2d(channel_decoder,1,1,1,0)
    self.conv_pre_f4= nn.Conv2d(channel_decoder,1,1,1,0)
    self.conv_pre_f3= nn.Conv2d(channel_decoder,1,1,1,0)
    self.conv_pre_f2= nn.Conv2d(channel_decoder,1,1,1,0)


    self.upsample2 = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
    self.upsample4 = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=True)
    self.upsample8 = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=True)
    self.upsample16 = nn.Upsample(scale_factor=16, mode='bilinear', align_corners=True)
    self.upsample32 = nn.Upsample(scale_factor=32, mode='bilinear', align_corners=True)


  def load_pre(self, pre_model):
    self.rgb_swin.load_state_dict(torch.load(pre_model)['model'],strict=False)
    print(f"RGB SwinTransformer loading pre_model ${pre_model}")

  def forward(self, rgb, fss):

    E_rgb1, E_rgb2, E_rgb3, E_rgb4, E_rgb5 = self.rgb_swin(rgb)
    E_fs1, E_fs2, E_fs3, E_fs4, E_fs5 = self.rgb_swin(fss)

    E_rgb5= self.rfb5(E_rgb5)
    E_fs5= self.rfb5_t(E_fs5)
    E_fs5_enh= E_fs5
    E_rgb5_enh= E_rgb5
    f5= self.cro_mod_5(E_rgb5_enh,E_fs5_enh)
    
    E_rgb4= self.dec_fus_r4(self.rfb4(E_rgb4),f5)
    E_fs4= self.dec_fus_t4(self.rfb4_t(E_fs4),f5)
    E_fs4_enh= E_fs4
    E_rgb4_enh= E_rgb4
    f4= self.cro_mod_4(E_rgb4_enh,E_fs4_enh)

    E_rgb3= self.dec_fus_r3(self.rfb3(E_rgb3),f4)
    E_fs3= self.dec_fus_t3(self.rfb3_t(E_fs3),f4)
    E_fs3_enh= E_fs3
    E_rgb3_enh= E_rgb3
    f3= self.cro_mod_3(E_rgb3_enh,E_fs3_enh)

    E_rgb2= self.dec_fus_r2(self.rfb2(E_rgb2),f3)
    E_fs2= self.dec_fus_t2(self.rfb2_t(E_fs2),f3)

    E_fs2_enh= E_fs2
    E_rgb2_enh= E_rgb2
    
    f2= self.cro_mod_2(E_rgb2_enh,E_fs2_enh)
    
    pre_f5= self.conv_pre_f5(f5)
    
    pre_f4= self.conv_pre_f4(f4)
    
    pre_f3= self.conv_pre_f3(f3)

    xr2= self.conv_pre_r2(E_rgb2)
    xf2= self.conv_pre_t2(E_fs2)
    
    x2_pre= self.conv_pre_f2(f2)

    pre_f1_three= self.upsample4(xr2+xf2+x2_pre)

    return pre_f1_three,self.upsample4(x2_pre),self.upsample4(xr2),self.upsample4(xf2),self.upsample8(pre_f3),self.upsample16(pre_f4),self.upsample32(pre_f5)


  def initialize_weights(self):
    pass

if __name__ == '__main__':
    from thop import profile
    a = ACFNet()
    input1 = torch.randn(1, 3, 384, 384)
    input2 = torch.randn(1, 3, 384, 384)
    macs, params = profile(a, inputs=(input1,input2))
    print(macs,params)