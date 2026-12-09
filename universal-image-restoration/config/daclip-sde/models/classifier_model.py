import torch
import torch.nn as nn
import torchvision.models as models

class DegradationClassifierResnet(nn.Module):
    def __init__(self, num_classes, backbone='resnet18', pretrained=True):
        super().__init__()
        
        if backbone == 'resnet18':
            resnet = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
        elif backbone == 'resnet34':
            resnet = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)
        elif backbone == 'resnet50':
            resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None)
        else:
            raise ValueError(f"Unsupported backbone: {backbone}")

        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-1])  # output shape: (B, 512, 1, 1) or (B, 2048, 1, 1)
        feat_dim = 512 if '18' in backbone or '34' in backbone else 2048
        self.classifier_head = nn.Linear(feat_dim, num_classes)

    def forward(self, x):
        feat = self.feature_extractor(x).squeeze(-1).squeeze(-1)  # (B, feat_dim)
        logits = self.classifier_head(feat)  # (B, num_classes)
        return logits

class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()

        self.conv1 = nn.Conv2d(
            inplanes, planes, kernel_size=3,
            stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)

        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3,
            stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)

        self.downsample = downsample

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=1000):
        super().__init__()
        nc = 32
        self.inplanes = nc

        # Stem
        self.conv1 = nn.Conv2d(
            3, nc, kernel_size=7,
            stride=2, padding=3, bias=False
        )
        self.bn1 = nn.BatchNorm2d(nc)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(
            kernel_size=3, stride=2, padding=1
        )

        # Stages
        self.layer1 = self._make_layer(block, nc, layers[0])
        self.layer2 = self._make_layer(block, nc * 2, layers[1], stride=2)
        self.layer3 = self._make_layer(block, nc * 4, layers[2], stride=2)
        self.layer4 = self._make_layer(block, nc * 8, layers[3], stride=2)

        # Head
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        # self.avgpool = nn.AdaptiveMaxPool2d((1, 1))
        # self.avgpool = nn.AdaptiveAvgPool2d((4, 4))
        # self.fc = nn.Linear(nc * 8 * 16 * block.expansion, num_classes)
        self.fc = nn.Linear(nc * 8 * block.expansion, num_classes)

        self._initialize_weights()

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None

        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.inplanes, planes * block.expansion,
                    kernel_size=1, stride=stride, bias=False
                ),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion

        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_out", nonlinearity="relu"
                )
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)

        return x

def DegradationClassifier(num_classes=1000):
    return ResNet(BasicBlock, [1, 1, 1, 1], num_classes)