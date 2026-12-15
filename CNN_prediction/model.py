import torch
import torch.nn as nn

# General model, coarser granularity then the frequency net with bins of about ~200 Hz        
class CNN(nn.Module):
    def __init__(self, in_shape, hidden_dim=64, compounds=25) -> None:
        super().__init__()
        self.weights = None
        self.features = nn.Sequential(

            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),

            nn.Conv2d(64, 16, kernel_size=1)
        )
        
        self.features.eval()
        with torch.no_grad():
            n = self.features(torch.zeros(1, 1, *in_shape)).numel()
        self.features.train()
        
        self.regressor = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),

            nn.Linear(n, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.15),

            nn.Linear(hidden_dim, compounds)
        )

    def forward(self, x):
        return self.regressor(self.features(x))

