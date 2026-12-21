"""Small, explicit adaptations of published HMS ideas; not exact reproductions."""
import math
import torch
from torch import nn
from torch.nn import functional as F


PHASE2_MODEL_NAMES = ("eeg_to_image_b3", "cwt_b3", "cnn_squeezeformer")


class EEGToImageB3(nn.Module):
    """Learned 1D -> 3-channel image and central feature pooling, VIPEEG-inspired.

    A single Conv1d has three independent output filters; shared across electrodes.
    Our signed linear projection/standardization differs from the paper's positive
    weight parameterization and pixel scaling. It is labelled as an adaptation.
    """
    def __init__(self, *, pretrained=False, dropout=.2):
        super().__init__()
        import timm
        self.embedding = nn.Conv1d(1, 3, kernel_size=100, stride=10, padding=45, bias=False)
        self.backbone = timm.create_model("tf_efficientnetv2_b3.in1k", pretrained=pretrained,
                                         in_chans=3, num_classes=0, global_pool="")
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(self.backbone.num_features, 6)

    def forward(self, x):
        batch, channels, samples = x.shape
        image = self.embedding(x.reshape(batch*channels,1,samples))
        image = image.reshape(batch,channels,3,100,10).permute(0,2,1,4,3).reshape(batch,3,160,100)
        # Input canvas is deliberately smaller than the paper's 160x1000 to fit Kaggle.
        image = F.interpolate(image, size=(160,512), mode="bilinear", align_corners=False)
        mean = image.mean(dim=(-2,-1),keepdim=True)
        image = (image-mean)/image.std(dim=(-2,-1),keepdim=True,unbiased=False).clamp_min(1e-5)
        features = self.backbone.forward_features(image)
        width = features.shape[-1]
        centre = features[...,max(0,int(.4*width)):max(1,int(math.ceil(.6*width)))]
        return self.classifier(self.dropout(centre.mean(dim=(-2,-1))))


class SqueezeFeedForward(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(width), nn.Linear(width,4*width),
            nn.SiLU(),nn.Dropout(dropout),nn.Linear(4*width,width),nn.Dropout(dropout))
    def forward(self,x): return self.net(x)


class CompactSqueezeBlock(nn.Module):
    """Conformer/Squeezeformer-inspired FFN-attention-convolution-FFN block.

    No claim to reproduce the third-place implementation's exact squeeze schedule.
    GroupNorm avoids batch-size-one failures; real temporal tokens feed attention.
    """
    def __init__(self,width=128,heads=4,dropout=.2):
        super().__init__()
        self.ff1=SqueezeFeedForward(width,dropout); self.ff2=SqueezeFeedForward(width,dropout)
        self.attn_norm=nn.LayerNorm(width)
        self.attn=nn.MultiheadAttention(width,heads,dropout=dropout,batch_first=True)
        self.conv_norm=nn.LayerNorm(width)
        self.conv=nn.Sequential(nn.Conv1d(width,2*width,1),nn.GLU(dim=1),
            nn.Conv1d(width,width,15,padding=7,groups=width),nn.GroupNorm(8,width),
            nn.SiLU(),nn.Conv1d(width,width,1),nn.Dropout(dropout))
        self.out_norm=nn.LayerNorm(width)
    def forward(self,x):
        x=x+.5*self.ff1(x)
        h=self.attn_norm(x); x=x+self.attn(h,h,h,need_weights=False)[0]
        x=x+self.conv(self.conv_norm(x).transpose(1,2)).transpose(1,2)
        return self.out_norm(x+.5*self.ff2(x))


class CNNSqueezeformer(nn.Module):
    def __init__(self,dropout=.2):
        super().__init__()
        layers=[]
        for a,b in ((16,32),(32,64),(64,128)):
            layers += [nn.Conv1d(a,b,9,stride=4,padding=4,bias=False),nn.GroupNorm(8,b),nn.SiLU()]
        self.encoder=nn.Sequential(*layers)
        self.blocks=nn.ModuleList([CompactSqueezeBlock(dropout=dropout) for _ in range(4)])
        self.head=nn.Sequential(nn.Dropout(dropout),nn.Linear(256,6))
    def forward(self,x):
        x=self.encoder(x).transpose(1,2)  # 10000 samples -> 157 temporal tokens
        position=torch.arange(x.shape[1],device=x.device,dtype=torch.float32)[:,None]
        scale=torch.exp(torch.arange(0,128,2,device=x.device,dtype=torch.float32)*(-math.log(10000.)/128))
        pe=torch.zeros(x.shape[1],128,device=x.device)
        pe[:,0::2]=torch.sin(position*scale); pe[:,1::2]=torch.cos(position*scale)
        x=x+pe.to(x.dtype)[None]
        for block in self.blocks: x=block(x)
        centre=x[:,int(.4*x.shape[1]):int(math.ceil(.6*x.shape[1]))].mean(1)
        return self.head(torch.cat((x.mean(1),centre),dim=1))


def build_phase2_model(name,protocol,*,pretrained=False):
    if name=="eeg_to_image_b3": model=EEGToImageB3(pretrained=pretrained,dropout=protocol["dropout"])
    elif name=="cnn_squeezeformer":
        if pretrained: raise ValueError("No external pretrained checkpoint for this compact sequence model")
        model=CNNSqueezeformer(protocol["dropout"])
    elif name=="cwt_b3":
        import timm
        model=timm.create_model("tf_efficientnetv2_b3.in1k",pretrained=pretrained,
                               in_chans=4,num_classes=6,drop_rate=protocol["dropout"])
    else: raise ValueError("Unknown phase 2 architecture")
    model._hms_backbone={"architecture":name,"pretrained_loaded":bool(pretrained),
        "implementation":"hms-phase2-adaptations-v1","exact_published_reproduction":False}
    return model
