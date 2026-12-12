"""
Implementation of PBNet for image demoireing
"""
import math

# import einops
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.nn.parameter import Parameter
from math import cos, pi, sqrt
import numpy as np
# from pytorch_wavelets import DWTForward, DWTInverse
import torchvision.transforms as transforms
from ops.dcn.deform_conv import ModulatedDeformConvPack,ModulatedDeformConv,DeformConv

class conv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, dilation_rate=1, padding=0, stride=1):
        super(conv, self).__init__()
        self.conv = nn.Conv2d(in_channels=in_channel, out_channels=out_channel, kernel_size=kernel_size, stride=stride,
                              padding=padding, bias=True, dilation=dilation_rate)

    def forward(self, x_input):
        out = self.conv(x_input)
        return out


class conv_relu(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, dilation_rate=1, padding=0, stride=1):
        super(conv_relu, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels=in_channel, out_channels=out_channel, kernel_size=kernel_size, stride=stride,
                      padding=padding, bias=True, dilation=dilation_rate),
            nn.ReLU(inplace=True)
        )

    def forward(self, x_input):
        out = self.conv(x_input)
        return out



'''--------------------------------------------------------------------------------------------------------------------------------'''

class FSL(nn.Module):
    def __init__(self, s=0.1):
        super().__init__()
        self.kernel = nn.Parameter( torch.tensor( s ) )

    def forward(self, input):
        y = input * self.kernel
        return y

    def compute_output_shape(self, input_shape):
        return input_shape


class FDIT(nn.Module):
    def __init__(self,size=8):
        super(FDIT, self).__init__()
        total = size**2
        conv_shape = (total, total, 1, 1)
        self.it_weights = nn.Parameter(torch.ones(1, total, 1, 1))
        # self.it_weights = torch.clamp(self.it_weights, min=0)    #要不要限定这一步？

        kernel = np.zeros(conv_shape, dtype='float32')
        r1 = sqrt(1.0 / size)
        r2 = sqrt(2.0 / size)
        for i in range(size):
            _u = 2 * i + 1
            for j in range(size):
                _v = 2 * j + 1
                index = i * size + j
                for u in range(size):
                    for v in range(size):
                        index2 = u * size + v
                        t = cos(_u * u * pi / size/2) * cos(_v * v * pi / size/2)
                        t = t * r1 if u == 0 else t * r2
                        t = t * r1 if v == 0 else t * r2
                        kernel[index, index2, 0, 0] = t       #kernel:(out_c,in_c,h,w)

        self.kernel = torch.from_numpy(kernel)
        self.kernel = self.kernel.cuda()

    def forward(self,inputs):
        it_weights = torch.clamp(self.it_weights, min=0)
        kernel = self.kernel*it_weights
        y = F.conv2d(inputs, kernel)      #kernel:(out_c,in_c,h,w)
        return y

    def compute_output_shape(self, input_shape):
        return input_shape




'''PBNet  start'''
class PBNet(nn.Module):
    def __init__(self,
                 en_feature_num,
                 en_inter_num,
                 de_feature_num,
                 de_inter_num,
                 sam_number=1,
                 ):
        super(PBNet, self).__init__()
        self.encoder = Encoder(feature_num=en_feature_num, inter_num=en_inter_num, sam_number=sam_number)
        self.decoder = Decoder(en_num=en_feature_num, feature_num=de_feature_num, inter_num=de_inter_num,
                               sam_number=sam_number)

    def forward(self, x):
        y_1, y_2, y_3 = self.encoder(x)
        out_1, out_2, out_3 = self.decoder(y_1, y_2, y_3)

        return out_1, out_2, out_3

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                m.weight.data.normal_(0.0, 0.02)
                if m.bias is not None:
                    m.bias.data.normal_(0.0, 0.02)
            if isinstance(m, nn.ConvTranspose2d):
                m.weight.data.normal_(0.0, 0.02)


class Encoder(nn.Module):
    def __init__(self, feature_num, inter_num, sam_number):
        super(Encoder, self).__init__()
        self.conv_first = nn.Sequential(
            nn.Conv2d(12, feature_num, kernel_size=5, stride=1, padding=2, bias=True),
            nn.ReLU(inplace=True)
        )
        self.encoder_1 = Encoder_Level(feature_num, inter_num, level=1, sam_number=sam_number)
        self.encoder_2 = Encoder_Level(2 * feature_num, inter_num, level=2, sam_number=sam_number)
        self.encoder_3 = Encoder_Level(4 * feature_num, inter_num, level=3, sam_number=sam_number)

    def forward(self, x):
        x = F.pixel_unshuffle(x, 2)
        x = self.conv_first(x)

        out_feature_1, down_feature_1 = self.encoder_1(x)
        out_feature_2, down_feature_2 = self.encoder_2(down_feature_1)
        out_feature_3 = self.encoder_3(down_feature_2)

        return out_feature_1, out_feature_2, out_feature_3


class Encoder_Level(nn.Module):
    def __init__(self, feature_num, inter_num, level, sam_number):
        super(Encoder_Level, self).__init__()
        self.rdb = RDB(in_channel=feature_num, d_list=(1, 2, 1), inter_num=inter_num)
        self.sam_blocks = nn.ModuleList()
        for _ in range(sam_number):
            sam_block = SAM_DC(in_channel=feature_num, d_list=(1, 2, 3, 2, 1), inter_num=inter_num)
            self.sam_blocks.append(sam_block)

        if level < 3:
            self.down = nn.Sequential(
                nn.Conv2d(feature_num, 2 * feature_num, kernel_size=3, stride=2, padding=1, bias=True),
                nn.ReLU(inplace=True)
            )
            # self.down = DWT_down(feature_num)
        self.level = level

    def forward(self, x):
        out_feature = self.rdb(x)
        for sam_block in self.sam_blocks:
            out_feature = sam_block(out_feature)
        if self.level < 3:
            down_feature = self.down(out_feature)
            return out_feature, down_feature
        return out_feature



class Decoder(nn.Module):  #EL
    def __init__(self, en_num, feature_num, inter_num, sam_number):
        super(Decoder, self).__init__()
        self.preconv_3 = conv_relu(4 * en_num, feature_num, 3, padding=1)  # 192->64
        self.decoder_3 = Decoder_Level(feature_num, inter_num, sam_number)

        self.FTB_layer2 = FTB(feature_num, 2 * en_num)
        self.preconv_2 = conv_relu(2 * en_num + feature_num, feature_num, 3, padding=1) # 160->64
        # self.preconv_2 = conv_relu(2 * en_num, feature_num, 3, padding=1)   #no concate
        self.decoder_2 = Decoder_Level(feature_num, inter_num, sam_number)

        self.FTB_layer1 = FTB(feature_num, en_num)
        self.preconv_1 = conv_relu(en_num + feature_num, feature_num, 3, padding=1) # 112->64
        # self.preconv_1 = conv_relu(en_num, feature_num, 3, padding=1)   #no concate
        self.decoder_1 = Decoder_Level(feature_num, inter_num, sam_number)

    def forward(self, y_1, y_2, y_3):
        x_3 = y_3
        x_3 = self.preconv_3(x_3)
        out_3, feat_3 = self.decoder_3(x_3)

        x_2_f = self.FTB_layer2(feat_3, y_2)  # x1,x2  ->feature_num
        x_2 = torch.cat([x_2_f, y_2], dim=1)
        x_2 = self.preconv_2(x_2)
        out_2, feat_2 = self.decoder_2(x_2)

        x_1_f = self.FTB_layer1(feat_2, y_1)
        x_1 = torch.cat([x_1_f, y_1], dim=1)
        x_1 = self.preconv_1(x_1)
        out_1 = self.decoder_1(x_1, feat=False)

        return out_1, out_2, out_3


class Decoder_Level(nn.Module):
    def __init__(self, feature_num, inter_num, sam_number):
        super(Decoder_Level, self).__init__()
        self.rdb = RDB(feature_num, (1, 2, 1), inter_num)
        self.sam_blocks = nn.ModuleList()
        for _ in range(sam_number):
            sam_block = SAM_DC(in_channel=feature_num, d_list=(1, 2, 3, 2, 1), inter_num=inter_num)
            self.sam_blocks.append(sam_block)
        self.conv = conv(in_channel=feature_num, out_channel=12, kernel_size=3, padding=1)


    def forward(self, x, feat=True):
        x = self.rdb(x)
        for sam_block in self.sam_blocks:
            x = sam_block(x)
        out = self.conv(x)
        out = F.pixel_shuffle(out, 2)

        if feat:
            feature = F.interpolate(x, scale_factor=2, mode='bilinear')
            return out, feature
        else:
            return out

class DB_3(nn.Module):
    def __init__(self, in_channel, d_list, inter_num):
        super(DB_3, self).__init__()
        self.d_list = d_list
        self.conv_layers = nn.ModuleList()
        c = in_channel
        for i in range(len(d_list)):
            dense_conv = conv_relu(in_channel=c, out_channel=inter_num, kernel_size=3, dilation_rate=d_list[i],
                                   padding=d_list[i])
            self.conv_layers.append(dense_conv)
            c = c + inter_num
        # self.conv_post = conv(in_channel=c, out_channel=in_channel, kernel_size=1)

        # self.CM1_8 = conv(in_channel=c, out_channel=64, kernel_size=3, padding=1)
        # self.l1_offset_conv1 = nn.Conv2d(c, c, 3, 1, 1, bias=True)
        self.l3_conv_offset_mask = nn.Conv2d(c,
                                          3*3*3,
                                          kernel_size=3,
                                          stride=1,
                                          padding=1,
                                          bias=True)
        self.l3_dcnpack = ModulatedDeformConv(c, 64, 3, stride=1, padding=1, dilation=1, deformable_groups=1)
        # self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

        self.CM2_8 = conv(in_channel=64, out_channel=in_channel, kernel_size=1)
        self.FDIT = FDIT(8)
        self.FSL = FSL(0.1)


    def forward(self, x):
        t = x
        for conv_layer in self.conv_layers:
            _t = conv_layer(t)
            t = torch.cat([_t, t], dim=1)


        out = self.l3_conv_offset_mask(t)
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        offset3 = torch.cat((o1, o2), dim=1)

        # offset1 = torch.clamp(offset1, -1, 1)

        mask = torch.sigmoid(mask)
        t = self.l3_dcnpack(t, offset3, mask)

        # t = self.CM1_8(t)
        t = self.FDIT(t)
        t = self.CM2_8(t)
        t = self.FSL(t)
        # t = self.conv_post(t)
        return offset3, t

class DB_2(nn.Module):
    def __init__(self, in_channel, d_list, inter_num):
        super(DB_2, self).__init__()
        self.d_list = d_list
        self.conv_layers = nn.ModuleList()
        c = in_channel
        for i in range(len(d_list)):
            dense_conv = conv_relu(in_channel=c, out_channel=inter_num, kernel_size=3, dilation_rate=d_list[i],
                                   padding=d_list[i])
            self.conv_layers.append(dense_conv)
            c = c + inter_num
        # self.conv_post = conv(in_channel=c, out_channel=in_channel, kernel_size=1)

        # self.CM1_8 = conv(in_channel=c, out_channel=64, kernel_size=3, padding=1)

        self.l2_conv_offset_mask = nn.Conv2d(c + 18,
                                          3*3*3,
                                          kernel_size=3,
                                          stride=1,
                                          padding=1,
                                          bias=True)
        self.l2_dcnpack = ModulatedDeformConv(c, 64, 3, stride=1, padding=1, dilation=1, deformable_groups=1)
        # self.l2_offset_conv1 = nn.Conv2d(c + 18, 18, 3, 1, 1, bias=True)
        # self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

        self.CM2_8 = conv(in_channel=64, out_channel=in_channel, kernel_size=1)
        self.FDIT = FDIT(8)
        self.FSL = FSL(0.1)

    def forward(self, offset3, x):
        t = x
        for conv_layer in self.conv_layers:
            _t = conv_layer(t)
            t = torch.cat([_t, t], dim=1)

        # t = self.CM1_8(t)

        offset3 = F.interpolate(offset3, scale_factor=2, mode='bilinear', align_corners=False)  #level_1 offset
        offset2 = torch.cat((t, offset3*2), dim=1) # c + 18

        out = self.l2_conv_offset_mask(offset2)
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        offset2 = torch.cat((o1, o2), dim=1)  #channel = 18
        # offset2 = torch.clamp(offset2, -1, 1)

        offset2 = offset2 + offset3*2
        mask = torch.sigmoid(mask)

        t = self.l2_dcnpack(t, offset2, mask)

        t = self.FDIT(t)
        t = self.CM2_8(t)
        t = self.FSL(t)
        # t = self.conv_post(t)
        return offset2, t

class DB_1(nn.Module):
    def __init__(self, in_channel, d_list, inter_num):
        super(DB_1, self).__init__()
        self.d_list = d_list
        self.conv_layers = nn.ModuleList()
        c = in_channel
        for i in range(len(d_list)):
            dense_conv = conv_relu(in_channel=c, out_channel=inter_num, kernel_size=3, dilation_rate=d_list[i],
                                   padding=d_list[i])
            self.conv_layers.append(dense_conv)
            c = c + inter_num
        # self.conv_post = conv(in_channel=c, out_channel=in_channel, kernel_size=1)

        # self.CM1_8 = conv(in_channel=c, out_channel=64, kernel_size=3, padding=1)
        self.l1_conv_offset_mask = nn.Conv2d(c+18,
                                          3*3*3,
                                          kernel_size=3,
                                          stride=1,
                                          padding=1,
                                          bias=True)
        self.l1_dcnpack = ModulatedDeformConv(c, 64, 3, stride=1, padding=1, dilation=1, deformable_groups=1)
        # self.l3_offset_conv1 = nn.Conv2d(36, 18, 3, 1, 1, bias=True)

        # self.lrelu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

        self.CM2_8 = conv(in_channel=64, out_channel=in_channel, kernel_size=1)
        self.FDIT = FDIT(8)
        self.FSL = FSL(0.1)

    def forward(self, offset2, x):
        t = x
        for conv_layer in self.conv_layers:
            _t = conv_layer(t)
            t = torch.cat([_t, t], dim=1)

        # t = self.CM1_8(t)

        offset2 = F.interpolate(offset2, scale_factor=2, mode='bilinear', align_corners=False)
        offset1 = torch.cat((t, offset2 * 2), dim=1)  # c + 18
        out = self.l1_conv_offset_mask(offset1)
        o1, o2, mask = torch.chunk(out, 3, dim=1)
        offset1 = torch.cat((o1, o2), dim=1)
        # offset3 = torch.clamp(offset3, -1, 1)

        offset1 = offset1 + offset2 * 2
        mask = torch.sigmoid(mask)

        t = self.l1_dcnpack(t, offset1, mask)

        t = self.FDIT(t)
        t = self.CM2_8(t)
        t = self.FSL(t)
        # t = self.conv_post(t)
        return t

class RDB(nn.Module):
    def __init__(self, in_channel, d_list, inter_num):
        super(RDB, self).__init__()
        self.d_list = d_list
        self.conv_layers = nn.ModuleList()
        c = in_channel
        for i in range(len(d_list)):
            dense_conv = conv_relu(in_channel=c, out_channel=inter_num, kernel_size=3, dilation_rate=d_list[i],
                                   padding=d_list[i])
            self.conv_layers.append(dense_conv)
            c = c + inter_num
        self.conv_post = conv(in_channel=c, out_channel=in_channel, kernel_size=1)

    def forward(self, x):
        t = x
        for conv_layer in self.conv_layers:
            _t = conv_layer(t)
            t = torch.cat([_t, t], dim=1)

        t = self.conv_post(t)
        return t + x

class SAM_DC(nn.Module):
    def __init__(self, in_channel, d_list, inter_num):
        super(SAM_DC, self).__init__()
        self.basic_block = DB_1(in_channel=in_channel, d_list=d_list, inter_num=inter_num)
        self.basic_block_2 = DB_2(in_channel=in_channel, d_list=d_list, inter_num=inter_num)
        self.basic_block_4 = DB_3(in_channel=in_channel, d_list=d_list, inter_num=inter_num)
        # self.fusion = CSAF(3 * in_channel)
        self.fusion = MFI(in_channel)

    def forward(self, x):
        x_0 = x
        x_2 = F.interpolate(x, scale_factor=0.5, mode='bilinear')
        x_4 = F.interpolate(x, scale_factor=0.25, mode='bilinear')

        offset3, y_4 = self.basic_block_4(x_4)
        offset2, y_2 = self.basic_block_2(offset3, x_2)
        y_0 = self.basic_block(offset2, x_0)

        # offset1, y_0 = self.basic_block(x_0)
        # offset2, y_2 = self.basic_block_2(offset1, x_2)
        # y_4 = self.basic_block_4(offset2, x_4)

        y_2 = F.interpolate(y_2, scale_factor=2, mode='bilinear')
        y_4 = F.interpolate(y_4, scale_factor=4, mode='bilinear')

        y = self.fusion(y_0, y_2, y_4)
        y = x + y

        return y

class MFI(nn.Module):
    def __init__(self,in_chnls, ratio=4):
        super(MFI, self).__init__()
        self.adaptive = nn.AdaptiveAvgPool2d((1,1))
        self.fusion = nn.Conv2d(in_chnls*3, in_chnls, 1, 1, 0)
        self.compress1 = nn.Conv2d(in_chnls*3, in_chnls*3 // ratio, 1, 1, 0)
        self.compress2 = nn.Conv2d(in_chnls*3 // ratio, in_chnls*3 // ratio, 1, 1, 0)
        self.excitation = nn.Conv2d(in_chnls*3 // ratio, in_chnls*3, 1, 1, 0)

    def forward(self, x0, x2, x4):
        x = torch.cat([x0, x2, x4], dim=1)
        s_hw = self.adaptive(x)#.sigmoid() # n, c, 1, 1
        s_hw = self.compress1(s_hw)
        s_hw = F.relu(s_hw)
        s_hw = self.compress2(s_hw)
        s_hw = F.relu(s_hw)
        s_hw = self.excitation(s_hw)
        s_hw = F.sigmoid(s_hw)
        x_hw = s_hw * x # n, c, h, w

        x1 = x_hw.permute(0,2,1,3) # n, h, c, w
        s_cw = self.adaptive(x1).sigmoid()  # n, h, 1, 1
        x_cw = (s_cw * x1).permute(0,2,1,3)   # n, h, c, w ===> n, c, h, w

        x2 = x_hw.permute(0,3,2,1) # n, w, h, c
        s_ch = self.adaptive(x2).sigmoid() # n, w, 1, 1
        x_ch = (s_ch * x2).permute(0,3,2,1)  # n, w, h, c ===> n, c, h, w

        out = x_cw + x_hw + x_ch
        out = self.fusion(out)

        return out

class FTB(nn.Module):
    def __init__(self,x1_num,x2_num):
        super(FTB, self).__init__()
        self.SFT_scale_conv0 = nn.Conv2d(x2_num, x2_num, 1)
        self.SFT_scale_conv1 = nn.Conv2d(x2_num, x1_num, 1)
        self.SFT_shift_conv0 = nn.Conv2d(x2_num, x2_num, 1)
        self.SFT_shift_conv1 = nn.Conv2d(x2_num, x1_num, 1)

    def forward(self, x1,x2):   #y_2,feature3
        # x[0]: fea; x[1]: cond
        # x1 = nn.InstanceNorm2d(3)(x1)
        scale = self.SFT_scale_conv1(F.leaky_relu(self.SFT_scale_conv0(x2), 0.01, inplace=True))
        shift = self.SFT_shift_conv1(F.leaky_relu(self.SFT_shift_conv0(x2), 0.01, inplace=True))
        return x1 * scale + shift
        # return torch.cat([x1 * scale + shift, x2], dim=1)




