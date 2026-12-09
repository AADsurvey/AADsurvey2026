import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from ..utils.registry import MODEL_REGISTRY

@MODEL_REGISTRY.register("CNN_LSTM")
class CNN_LSTM(nn.Module):
    def __init__(self, channels_num=64, lstm_hidden_size=128, lstm_layers=3, output_size=2):
        super(CNN_LSTM, self).__init__()
        
        # CNN部分
        self.conv1 = nn.Conv1d(channels_num, 64, kernel_size=3, padding=1)
        self.pooling1 = nn.MaxPool1d(2)
        
        # 使用 LayerNorm 代替 BatchNorm，对于序列模型和变长输入更稳定
        self.layernorm = nn.LayerNorm(64)

        # LSTM部分
        self.lstm = nn.LSTM(input_size=64, hidden_size=lstm_hidden_size, num_layers=lstm_layers, batch_first=True)

        # 全连接层
        self.fc = nn.Linear(lstm_hidden_size, output_size)
        
        # 激活函数
        self.act = nn.ReLU()

        # 初始化权重
        self._initialize_weights()

    def forward(self, x):
        # Ensure no NaNs or Infs enter the model from data
        x = torch.nan_to_num(x)
        
        # CNN部分
        x = self.conv1(x)
        x = self.act(x)
        x = self.pooling1(x)
        
        # 调整维度 (batch_size, 时间特征, 通道数)
        x = x.permute(0, 2, 1)

        # 检查时间特征长度，防止池化后长度为0
        if x.size(1) == 0:
            # 返回全零输出，但保持与 fc 层的兼容性
            return torch.zeros((x.size(0), self.fc.out_features), 
                               dtype=x.dtype, device=x.device)

        # LayerNorm 层归一化
        x = self.layernorm(x)
        
        # 限制输入范围，防止 LSTM 在 FP16 下溢出/爆炸
        x = torch.clamp(x, min=-10.0, max=10.0)

        # LSTM部分
        lstm_out, _ = self.lstm(x)

        # 使用全局平均池化（Mean Pooling）
        # 增加 epsilon 防止除以 0 (虽然 size(1) > 0)
        out_feat = lstm_out.mean(dim=1) 
        
        # 全连接层
        out = self.fc(out_feat)
        
        # 最终输出清理，确保没有 NaN 传给 Loss
        return torch.nan_to_num(out)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.LayerNorm):
                nn.init.constant_(m.bias, 0)
                nn.init.constant_(m.weight, 1.0)
            elif isinstance(m, nn.LSTM):
                for name, param in m.named_parameters():
                    if 'weight_ih' in name:
                        nn.init.xavier_uniform_(param)
                    elif 'weight_hh' in name:
                        nn.init.orthogonal_(param)
                    elif 'bias' in name:
                        nn.init.constant_(param, 0)