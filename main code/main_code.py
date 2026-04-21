class CMP(nn.Module):
    """高效通道注意力（ECA-Net）"""
    def __init__(self, c, gamma=2, b=1):
        super().__init__()
        t = int(abs((torch.log2(torch.tensor(c)) + b) / gamma))
        k = max(t if t % 2 else t + 1, 3)
        self.max = nn.AdaptiveMaxPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.max(x)          # B×C×1×1
        y = y.squeeze(-1).transpose(-1, -2)  # B×1×C
        y = self.conv(y)         # B×1×C
        y = y.transpose(-1, -2).unsqueeze(-1)  # B×C×1×1
        return self.sigmoid(y)   # B×C×1×1  → 通道权重

class CAP(nn.Module):
    """高效通道注意力（ECA-Net）"""
    def __init__(self, c, gamma=2, b=1):
        super().__init__()
        t = int(abs((torch.log2(torch.tensor(c)) + b) / gamma))
        k = max(t if t % 2 else t + 1, 3)
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k, padding=k // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y = self.avg(x)          # B×C×1×1
        y = y.squeeze(-1).transpose(-1, -2)  # B×1×C
        y = self.conv(y)         # B×1×C
        y = y.transpose(-1, -2).unsqueeze(-1)  # B×C×1×1
        return self.sigmoid(y)   # B×C×1×1  → 通道权重

class MCMix(nn.Module):
    def __init__(self, c1, c2, stride=1, scale=0.1, map_reduce=8):
        super(MCMix, self).__init__()
        self.scale = scale
        c_ = c1 // 8

        self.cv1 = BasicConv(c1, c2, kernel_size=1, stride=stride)
        self.cv2 = BasicConv(c1, c_, kernel_size=1, stride=stride)
        self.cv3 = BasicConv(c_, (c_ // 2) * 3, kernel_size=(1, 3), stride=stride, padding=(1, 0))
        self.cv4 = BasicConv((c_ // 2) * 3, 2 * c_, kernel_size=(3, 1), stride=1, padding=(0, 1))
        self.cv5 = BasicConv(2 * c_, 2 * c_, kernel_size=3, stride=1, padding=(5, 5), dilation=5, relu=False)
        self.cv6 = BasicConv(c_, (c_ // 2) * 5, kernel_size=(1, 5), stride=stride, padding=(1, 0))
        self.cv7 = BasicConv((c_ // 2) * 5, 2 * c_, kernel_size=(5, 1), stride=1, padding=(0, 1))
        self.cv8 = BasicConv(2 * c_, 2 * c_, kernel_size=3, stride=1, padding=(6, 6), dilation=5, relu=False)
        self.cv9 = BasicConv(c_, (c_ // 2) * 7, kernel_size=(1, 7), stride=stride, padding=(1, 0))
        self.cv10 = BasicConv((c_ // 2) * 7, 2 * c_, kernel_size=(7, 1), stride=1, padding=(0, 1))
        self.cv11 = BasicConv(2 * c_, 2 * c_, kernel_size=3, stride=1, padding=(7, 7), dilation=5, relu=False)
        self.cv12 = BasicConv(6 * c_, c2, kernel_size=1, stride=1, dilation=3)

        self.cv13 = BasicConv(c1,c2,kernel_size=1,stride=stride)
        self.max = MCA(c2)
        self.eca = ECA(c2)

        self.cv14 = BasicConv(c2*2,c2,kernel_size=1,stride=stride)


    def forward(self, x):
        x0 = self.cv1(x)
        x1 = self.cv5(self.cv4(self.cv3(self.cv2(x))))
        x2 = self.cv8(self.cv7(self.cv6(self.cv2(x))))
        x3 = self.cv11(self.cv10(self.cv9(self.cv2(x))))

        out1 = torch.cat((x1, x2, x3), 1)
        out1 = self.cv12(out1)
        out1 = out1 * self.scale + x0

        y1 = self.cv13(x)
        y2 = y1 * self.max(y1) * self.eca(y1)


        out = torch.cat((out1,y2),1)
        out = self.cv14(out)

        return out

class DFCF(nn.Module):
    """
    可学习的阈值版双模态 ECA 交叉通道替换模块
    输入：X1, X2  (B×C×H×W)
    输出：X1_out, X2_out  (与输入同形)
    """
    def __init__(self, c, init_thresh=0.45):        #cu121    bc=16   最好的是0.4    #cu113   bc=8
        super().__init__()

        self.cap2 = CAP(c)

        # 可学习阈值，初始化为 init_thresh
        self.thresh = nn.Parameter(torch.tensor(init_thresh))

    def forward(self, x1, x2):

        w2 = self.cap2(x2)      # B×C×1×1

        # 将阈值限定在 (0,1)
        gate = torch.sigmoid(self.thresh)

        # 用 sigmoid 生成软 mask，梯度可回传
        mask2 = torch.sigmoid((gate - w2) * 10)

        x2_out = x2 * (1 - mask2) + x1 * mask2

        return x2_out

class CLCA(nn.Module):
    def __init__(self, c1, c2, stride=1, scale=0.1):
        super(FEM_2, self).__init__()
        self.scale = scale
        c_ = c1 // 8
        self.cv1 = BasicConv(c1, c2, kernel_size=1, stride=stride)
        self.cv2 = BasicConv(c1, c_, kernel_size=1, stride=stride)
        self.cv3 = BasicConv(c_, (c_ // 2) * 3, kernel_size=(1, 3), stride=stride, padding=(1, 0))
        self.cv4 = BasicConv((c_ // 2) * 3, 2 * c_, kernel_size=(3, 1), stride=1, padding=(0, 1))
        self.cv5 = BasicConv(2 * c_, 2 * c_, kernel_size=3, stride=1, padding=(5, 5), dilation=5, relu=False)
        self.cv6 = BasicConv(3 * c_, (c_ // 2) * 5, kernel_size=(1, 5), stride=stride, padding=(1, 0))
        self.cv7 = BasicConv((c_ // 2) * 5, 4 * c_, kernel_size=(5, 1), stride=1, padding=(0, 1))
        self.cv8 = BasicConv(4 * c_, 4 * c_, kernel_size=3, stride=1, padding=(6, 6), dilation=5, relu=False)
        self.cv9 = BasicConv(5 * c_, (c_ // 2) * 7, kernel_size=(1, 7), stride=stride, padding=(1, 0))
        self.cv10 = BasicConv((c_ // 2) * 7, 6 * c_, kernel_size=(7, 1), stride=1, padding=(0, 1))
        self.cv11 = BasicConv(6 * c_, 6 * c_, kernel_size=3, stride=1, padding=(7, 7), dilation=5, relu=False)
        self.cv12 = BasicConv(12 * c_, c2, kernel_size=1, stride=1, dilation=3)
        self.scam = SCAM(c2)

    def forward(self, x):
        x0 = self.cv1(x)
        x1 = self.cv5(self.cv4(self.cv3(self.cv2(x))))
        x2 = self.cv8(self.cv7(self.cv6(torch.cat((self.cv2(x),x1),1))))
        x3 = self.cv11(self.cv10(self.cv9(torch.cat((self.cv2(x),x2),1))))

        out = torch.cat((x1, x2, x3), 1)
        out = self.cv12(out)
        out = out * self.scale + x0

        out = self.scam(out)

        return out