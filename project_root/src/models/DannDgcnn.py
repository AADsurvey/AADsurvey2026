import torch
import torch.nn.functional as F
from .DGCNN import DGCNN
from .DGCNN import laplacian
from torch.autograd import Function

from ..utils.registry import MODEL_REGISTRY

class ReverseLayerF(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None


class Discriminator(torch.nn.Module):
    def __init__(self, input_dim=256, hidden_dim=256, num_domains=15):
        super(Discriminator, self).__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        layers = [
            torch.nn.Linear(input_dim, hidden_dim),
            torch.nn.LeakyReLU(), #######################################
            torch.nn.Dropout(0.5),
            torch.nn.BatchNorm1d(hidden_dim),
            torch.nn.Linear(hidden_dim, num_domains),
            torch.nn.Dropout(0.5),
        ]
        # layers = [
        #     torch.nn.Linear(input_dim, num_domains),  # easy disc
        #     torch.nn.Dropout(0.5),
        # ]
        self.layers = torch.nn.Sequential(*layers)

    def forward(self, x):
        return self.layers(x)
    def initialize(self):
        for m in self.modules():
            if isinstance(m, torch.nn.Linear):
                torch.nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')  # He initialization for ReLU
                if m.bias is not None:
                    torch.nn.init.zeros_(m.bias)


@MODEL_REGISTRY.register("DannDGCNN")
class DannDgcnn(DGCNN):
    def __init__(self, num_electrodes=64, in_channels=128, num_classes=2, k=2, relu_is=1, layers=None, dropout_rate=0.5, num_sources=14):
        super(DannDgcnn, self).__init__(
            num_electrodes=num_electrodes, 
            in_channels=in_channels, 
            num_classes=num_classes, 
            k=k, 
            relu_is=relu_is, 
            layers=layers, 
            dropout_rate=dropout_rate
        )
        self.alpha = 0.1
        self.num_sources = num_sources
        self.discriminator = Discriminator(self.num_electrodes * self.layers[-1], 256, self.num_sources)
        self.leaky_relus = torch.nn.ModuleList()
        for _ in range(len(self.layers)):
            self.leaky_relus.append(torch.nn.LeakyReLU())

    def featureExtract(self, x):
        adj = self.relu(self.adj + self.adj_bias)
        lap = laplacian(adj)
        for i in range(len(self.layers)):
            x = self.graphConvs[i](x, lap)
            x = self.dropout(x)
            x = self.leaky_relus[i](x)
        return x

    def classify(self, feature):
        x = feature.reshape(feature.shape[0], -1)
        x = self.dropout(x)
        feature_out = self.fc(x)
        x = self.dropout(feature_out)
        logits = self.fc2(x)
        return feature_out, logits

    def forward(self, x):
        # Handle case where x might be a dictionary from the trainer
        if isinstance(x, dict):
            x = x['inputs']
            
        features = self.featureExtract(x)
        
        # Domain Discriminator
        disc_input = ReverseLayerF.apply(features, self.alpha)
        disc_input = disc_input.reshape(disc_input.shape[0], -1)
        domain_logits = self.discriminator(disc_input)
        
        # Task Classifier
        feature_out, logits = self.classify(features)
        
        # Return a dictionary as expected by the trainer for multi-output models
        return {
            'logits': logits,
            'domain_logits': domain_logits,
            'features': feature_out
        }


