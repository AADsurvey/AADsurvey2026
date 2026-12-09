import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils.registry import MODEL_REGISTRY

class MySpaceAttention(nn.Module):
    def __init__(self, channels_num, ta_do_percent, sample_len, sa_block_num):
        super(MySpaceAttention, self).__init__()
        se_cnn_num = 10
        self.conv = nn.Conv2d(1, se_cnn_num, kernel_size=(1, 1), stride=(1, 1), padding='same')
        self.max_pool = nn.MaxPool2d((1, se_cnn_num))
        self.dropout1 = nn.Dropout(ta_do_percent)
        self.fc1 = nn.Linear(channels_num, 8)
        self.elu = nn.ELU()
        self.dropout2 = nn.Dropout(ta_do_percent)
        self.fc2 = nn.Linear(8, channels_num)
        self.sample_len = sample_len
        self.sa_block_num = sa_block_num
        self.channels_num = channels_num
    
    def forward(self, x):
        x = x.view(-1, int(self.sample_len / self.sa_block_num), self.sa_block_num, self.channels_num)
        temp_x = x.permute(0, 2, 1, 3)

        x = self.conv(temp_x)
        x = x.permute(0, 3, 2, 1)
        x = self.max_pool(x)
        x = self.dropout1(x)
        x = x.permute(0, 2, 3, 1)  # Permute back to original shape for the linear layers
        # x = x.view(x.size(0), x.size(1), -1)  # Flatten the last two dimensions for the linear layer
        x = self.fc1(x)
        x = self.elu(x)
        x = self.dropout2(x)
        w = self.fc2(x)
        w = self.elu(w)
        temp_x = temp_x.permute(0, 2, 1, 3)
        
        # SE attention
        y = w * temp_x
        y = y.view(-1, self.channels_num, self.sample_len)

        return y

class MyTemporalAttention(nn.Module):
    def __init__(self, sa_block_num, cnn_kernel_num, sa_kq, ta_do_percent, sample_len):
        super(MyTemporalAttention, self).__init__()
        sa_channel_dense_num = cnn_kernel_num * sa_block_num
        self.dense_k = nn.Sequential(
            nn.Dropout(ta_do_percent),
            nn.Linear(sa_block_num * cnn_kernel_num, sa_kq),
            nn.ELU(),
        )
        self.dense_q = nn.Sequential(
            nn.Dropout(ta_do_percent),
            nn.Linear(sa_block_num * cnn_kernel_num, sa_kq),
            nn.ELU(),
        )
        self.dense_v = nn.Sequential(
            nn.Dropout(ta_do_percent),
            nn.Linear(sa_block_num * cnn_kernel_num, sa_channel_dense_num),
            nn.Tanh(),
        )
        self.my_se_softmax = nn.Softmax(dim=1)
        self.sample_len = sample_len

    def forward(self, x):
        x = x.permute(0,2,1)
        k = self.dense_k(x)
        q = self.dense_q(x)
        v = self.dense_v(x)
        w = torch.bmm(k, q.transpose(1, 2)) / math.sqrt(self.sample_len)
        w = self.my_se_softmax(w)
        y = torch.bmm(w, v)

        return y

@MODEL_REGISTRY.register("STANet")
class StaNet(nn.Module):
    def __init__(self, time_len: int = 1, channels_num: int = 64, cnn_kernel_num: int = 64, 
                 cnn_block_len: int = 4, sa_kq: int = 50, ta_do_percent: float = 0.5, 
                 is_space_attention: bool = True, is_temporal_attention: bool = True):
        super(StaNet, self).__init__()
        
        self.sample_len = int(128 * time_len)
        self.sa_block_num = math.ceil(time_len)
        self.cnn_kernel_num = cnn_kernel_num # Store cnn_kernel_num as an instance attribute

        self.batch_norm1 = nn.BatchNorm1d(channels_num)
        self.space_attention = MySpaceAttention(channels_num, ta_do_percent, self.sample_len, self.sa_block_num) if is_space_attention else nn.Identity()
        self.conv1 = nn.Conv1d(channels_num, self.cnn_kernel_num, kernel_size=5, stride=1, padding='same')
        self.max_pool = nn.MaxPool1d(cnn_block_len)
        self.temporal_attention = MyTemporalAttention(self.sa_block_num, self.cnn_kernel_num, sa_kq, ta_do_percent, self.sample_len) if is_temporal_attention else nn.Identity()
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(self.cnn_kernel_num * self.sa_block_num * int(self.sample_len / cnn_block_len / self.sa_block_num), 2)

    def forward(self, x):
        x = self.batch_norm1(x)
        x = self.space_attention(x)
        x = F.tanh(self.conv1(x))
        x = self.max_pool(x)
        x = x.view(x.size(0), self.sa_block_num * self.cnn_kernel_num,int(self.sample_len / 4 / self.sa_block_num))
        x = self.temporal_attention(x)
        x = self.flatten(x)
        x = self.dropout(x)
        x = F.softmax(self.fc(x), dim=1)
        return x