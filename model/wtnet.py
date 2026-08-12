import torch
import torch.nn as nn

from model.wrm import WaveletResidualBlock as WRM
from model.wrm import get_norm, get_act

class FRBWaveletNet(nn.Module):
    def __init__(self, num_classes=2, in_channels=1, norm_type="gn", act_type="relu"):
        super().__init__()

        # Stem
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, stride=2, padding=1, bias=False),
            get_norm(32, type=norm_type),
            get_act(type=act_type),

            nn.Conv2d(32, 32, 3, stride=1, padding=1, bias=False),
            get_norm(32, type=norm_type),
            get_act(type=act_type),

            nn.Conv2d(32, 64, 3, stride=2, padding=1, bias=False),
            get_norm(64, type=norm_type),
            get_act(type=act_type),

            nn.Conv2d(64, 64, 3, stride=1, padding=1, bias=False),
            get_norm(64, type=norm_type),
            get_act(type=act_type),
        )

        def make_stage(in_c, out_c, blocks, stride=1):

            layers = []

            if stride != 1 or in_c != out_c:
                layers.append(WRM(in_c, out_c, stride=2, downsample=True, norm_type=norm_type, act_type=act_type))
                cur_c = out_c
            else:
                layers.append(WRM(in_c, out_c, stride=1, downsample=False, norm_type=norm_type, act_type=act_type))
                cur_c = out_c

            for i in range(1, blocks):
                layers.append(WRM(cur_c, cur_c, stride=1, downsample=False, norm_type=norm_type, act_type=act_type))

            return nn.Sequential(*layers)

        # Config: [64, 128, 256, 512]
        self.stage1 = make_stage(64, 64, blocks=2, stride=1)
        self.stage2 = make_stage(64, 128, blocks=2, stride=2)
        self.stage3 = make_stage(128, 256, blocks=2, stride=2)
        self.stage4 = make_stage(256, 512, blocks=2, stride=2)


        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)


    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.classifier(x)
        return x



if __name__ == "__main__":
    from torchsummary import summary
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FRBWaveletNet(num_classes=2, in_channels=1).to(device)
    print(f"Total Params: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")
    summary(model, (1, 512, 512))
