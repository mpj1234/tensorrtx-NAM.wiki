
我自己使用NAM的PyTorch代码。
```python
class NAMChannelAttention(nn.Module):
	def __init__(self, channels):
		super(NAMChannelAttention, self).__init__()
		self.channels = channels

		self.bn2 = nn.BatchNorm2d(self.channels, affine=True)

	def forward(self, x):
		residual = x

		x = self.bn2(x)
		weight_bn = self.bn2.weight.data.abs() / torch.sum(self.bn2.weight.data.abs())
		# x = x.permute(0, 2, 3, 1).contiguous()
		x = x.permute(0, 2, 3, 1)
		x = torch.mul(weight_bn, x)
		# x = x.permute(0, 3, 1, 2).contiguous()
		x = x.permute(0, 3, 1, 2)

		x = torch.sigmoid(x) * residual

		return x
```