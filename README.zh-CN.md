[English](README.md) | **简体中文**

![Zeta banner](images/zeta.png)

<p>
  <a href="https://github.com/kyegomez/zeta/blob/main/LICENSE">
    <img alt="MIT License" src="https://img.shields.io/badge/license-MIT-blue.svg" />
  </a>
  <a href="https://pypi.org/project/zetascale">
    <img alt="PyPI" src="https://badge.fury.io/py/zetascale.svg" />
  </a>
  <a href="https://zeta.readthedocs.io">
    <img alt="Docs" src="https://readthedocs.org/projects/zeta/badge/" />
  </a>
</p>

**Zeta** 是一个模块化的 PyTorch 框架，通过提供可复用、高性能的构建模块，旨在简化 AI 模型的开发。可以把它想象成一套用于 AI 的乐高积木：每个组件都经过精心设计、测试和优化，让你能够快速组装最先进的模型，而无需重复造轮子。


<p>
  <a href="https://discord.gg/EamjgSaEQf">
    <img src="https://img.shields.io/badge/Discord-Join%20our%20server-5865F2?style=for-the-badge&logo=discord&logoColor=white" alt="Join our Discord" />
  </a>
  <a href="https://www.youtube.com/@kyegomez3242">
    <img src="https://img.shields.io/badge/YouTube-Subscribe-red?style=for-the-badge&logo=youtube&logoColor=white" alt="Subscribe on YouTube" />
  </a>
  <a href="https://www.linkedin.com/in/kye-g-38759a207/">
    <img src="https://img.shields.io/badge/LinkedIn-Connect-blue?style=for-the-badge&logo=linkedin&logoColor=white" alt="Connect on LinkedIn" />
  </a>
  <a href="https://x.com/kyegomezb">
    <img src="https://img.shields.io/badge/X.com-Follow-1DA1F2?style=for-the-badge&logo=x&logoColor=white" alt="Follow on X.com" />
  </a>
</p>

## 概述

Zeta 提供了一套全面的模块化组件库，涵盖现代 AI 架构中常用的各类组件，包括：

- **注意力机制**：多查询注意力（Multi-query attention）、sigmoid 注意力、flash 注意力等
- **混合专家（MoE）**：高效的专家路由与门控机制
- **神经网络模块**：前馈网络、激活函数、归一化层
- **量化**：BitLinear、动态量化以及其他优化技术
- **架构**：Transformer、编码器、解码器、视觉 Transformer 以及完整的模型实现
- **训练工具**：优化算法、日志记录与性能监控


每个组件都遵循以下设计目标：
- **模块化**：可直接替换，与 PyTorch 无缝协作
- **高性能**：在适用处采用融合内核的优化实现
- **经过充分测试**：全面的测试覆盖确保可靠性
- **可用于生产**：已应用于各个领域的数百个模型中

## 安装

```bash
pip3 install -U zetascale
```

## 快速开始

### 多查询注意力

多查询注意力通过在注意力头之间共享键和值的投影，在保持模型质量的同时降低内存占用。

```python
import torch
from zeta import MultiQueryAttention

# Initialize the model
model = MultiQueryAttention(
    dim=512,
    heads=8,
)

# Forward pass
text = torch.randn(2, 4, 512)
output, _, _ = model(text)
print(output.shape)  # torch.Size([2, 4, 512])
```

### SwiGLU 激活

SwiGLU 激活函数通过门控机制有选择地让信息通过网络。

```python
import torch
from zeta.nn import SwiGLUStacked

x = torch.randn(5, 10)
swiglu = SwiGLUStacked(10, 20)
output = swiglu(x)
print(output.shape)  # torch.Size([5, 20])
```

### 相对位置偏置

相对位置偏置将位置之间的距离量化到多个桶中，并使用嵌入来提供具有位置感知的注意力偏置。

```python
import torch
from torch import nn
from zeta.nn import RelativePositionBias

# Initialize the module
rel_pos_bias = RelativePositionBias()

# Compute bias for attention mechanism
bias_matrix = rel_pos_bias(1, 10, 10)

# Use in custom attention
class CustomAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.rel_pos_bias = RelativePositionBias()

    def forward(self, queries, keys):
        bias = self.rel_pos_bias(queries.size(0), queries.size(1), keys.size(1))
        # Use bias in attention computation
        return None
```

### 前馈网络

一个灵活的前馈模块，可选 GLU 激活和 LayerNorm，常用于 Transformer 架构中。

```python
import torch
from zeta.nn import FeedForward

model = FeedForward(256, 512, glu=True, post_act_ln=True, dropout=0.2)
x = torch.randn(1, 256)
output = model(x)
print(output.shape)  # torch.Size([1, 512])
```

### BitLinear 量化

BitLinear 执行带量化和反量化的线性变换，在保持性能的同时降低内存占用。基于 [BitNet: Scaling 1-bit Transformers for Large Language Models](https://arxiv.org/abs/2310.11453)。

```python
import torch
from torch import nn
import zeta.quant as qt

class MyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = qt.BitLinear(10, 20)

    def forward(self, x):
        return self.linear(x)

model = MyModel()
input = torch.randn(128, 10)
output = model(input)
print(output.size())  # torch.Size([128, 20])
```

### PalmE：多模态架构

PalmE 多模态模型架构的完整实现，将 ViT 图像编码器与 Transformer 解码器结合，用于视觉-语言任务。

```python
import torch
from zeta.structs import (
    AutoRegressiveWrapper,
    Decoder,
    Encoder,
    Transformer,
    ViTransformerWrapper,
)

class PalmE(torch.nn.Module):
    """
    PalmE is a transformer architecture that uses a ViT encoder and a transformer decoder.
    
    This implementation demonstrates how to combine Zeta's modular components to build
    a complete multi-modal model architecture.
    """
    
    def __init__(
        self,
        image_size=256,
        patch_size=32,
        encoder_dim=512,
        encoder_depth=6,
        encoder_heads=8,
        num_tokens=20000,
        max_seq_len=1024,
        decoder_dim=512,
        decoder_depth=6,
        decoder_heads=8,
        alibi_num_heads=4,
        attn_kv_heads=2,
        use_abs_pos_emb=False,
        cross_attend=True,
        alibi_pos_bias=True,
        rotary_xpos=True,
        attn_flash=True,
        qk_norm=True,
    ):
        super().__init__()
        
        # Vision encoder
        self.encoder = ViTransformerWrapper(
            image_size=image_size,
            patch_size=patch_size,
            attn_layers=Encoder(
                dim=encoder_dim, 
                depth=encoder_depth, 
                heads=encoder_heads
            ),
        )
        
        # Language decoder
        self.decoder = Transformer(
            num_tokens=num_tokens,
            max_seq_len=max_seq_len,
            use_abs_pos_emb=use_abs_pos_emb,
            attn_layers=Decoder(
                dim=decoder_dim,
                depth=decoder_depth,
                heads=decoder_heads,
                cross_attend=cross_attend,
                alibi_pos_bias=alibi_pos_bias,
                alibi_num_heads=alibi_num_heads,
                rotary_xpos=rotary_xpos,
                attn_kv_heads=attn_kv_heads,
                attn_flash=attn_flash,
                qk_norm=qk_norm,
            ),
        )
        
        # Enable autoregressive generation
        self.decoder = AutoRegressiveWrapper(self.decoder)
    
    def forward(self, img: torch.Tensor, text: torch.Tensor):
        """Forward pass of the model."""
        encoded = self.encoder(img, return_embeddings=True)
        return self.decoder(text, context=encoded)

# Usage
img = torch.randn(1, 3, 256, 256)
text = torch.randint(0, 20000, (1, 1024))
model = PalmE()
output = model(img, text)
print(output.shape)
```

### U-Net 架构

完整的 U-Net 实现，适用于图像分割和生成任务。

```python
import torch
from zeta.nn import Unet

model = Unet(n_channels=1, n_classes=2)
x = torch.randn(1, 1, 572, 572)
y = model(x)
print(f"Input shape: {x.shape}")
print(f"Output shape: {y.shape}")
```

### 视觉嵌入

将图像转换为适用于基于 Transformer 的视觉模型的 patch 嵌入。

```python
import torch
from zeta.nn import VisionEmbedding

vision_embedding = VisionEmbedding(
    img_size=224,
    patch_size=16,
    in_chans=3,
    embed_dim=768,
    contain_mask_token=True,
    prepend_cls_token=True,
)

input_image = torch.rand(1, 3, 224, 224)
output = vision_embedding(input_image)
print(output.shape)
```

### 使用 Niva 进行动态量化

Niva 为特定的层类型提供动态量化，非常适合运行时激活值可变的模型。

```python
import torch
from torch import nn
from zeta import niva

# Load a pre-trained model
model = YourModelClass()

# Quantize the model dynamically
niva(
    model=model,
    model_path="path_to_pretrained_weights.pt",
    output_path="quantized_model.pt",
    quant_type="dynamic",
    quantize_layers=[nn.Linear, nn.Conv2d],
    dtype=torch.qint8,
)
```

### 融合算子

Zeta 包含若干融合算子，它们将多个操作合并为单个内核以提升性能。

#### FusedDenseGELUDense

将两个 dense 操作与 GELU 激活融合，最高可获得 2 倍加速。

```python
import torch
from zeta.nn import FusedDenseGELUDense

x = torch.randn(1, 512)
model = FusedDenseGELUDense(512, 1024)
out = model(x)
print(out.shape)  # torch.Size([1, 1024])
```

#### FusedDropoutLayerNorm

将 dropout 与层归一化融合，让前馈网络更快。

```python
import torch
from zeta.nn import FusedDropoutLayerNorm

model = FusedDropoutLayerNorm(dim=512)
x = torch.randn(1, 512)
output = model(x)
print(output.shape)  # torch.Size([1, 512])
```

### Mamba：状态空间模型

Mamba 状态空间模型架构的 PyTorch 实现。

```python
import torch
from zeta.nn import MambaBlock

block = MambaBlock(dim=64, depth=1)
x = torch.randn(1, 10, 64)
y = block(x)
print(y.shape)  # torch.Size([1, 10, 64])
```

### FiLM：特征级线性调制

特征级线性调制（Feature-wise Linear Modulation），用于条件特征变换。

```python
import torch
from zeta.nn import Film

film_layer = Film(dim=128, hidden_dim=64, expanse_ratio=4)
conditions = torch.randn(10, 128)
hiddens = torch.randn(10, 1, 128)
modulated_features = film_layer(conditions, hiddens)
print(modulated_features.shape)  # torch.Size([10, 1, 128])
```

### 模型优化

`hyper_optimize` 装饰器为多种优化技术提供了统一的接口。

```python
import torch
from zeta.nn import hyper_optimize

@hyper_optimize(
    torch_fx=False,
    torch_script=False,
    torch_compile=True,
    quantize=True,
    mixed_precision=True,
    enable_metrics=True,
)
def model(x):
    return x @ x

out = model(torch.randn(1, 3, 32, 32))
print(out)
```

### 直接策略优化（DPO）

DPO 实现，适用于基于人类反馈的强化学习（RLHF）场景。

```python
import torch
from torch import nn
from zeta.rl import DPO

class PolicyModel(nn.Module):
    def __init__(self, dim, output_dim):
        super().__init__()
        self.fc = nn.Linear(dim, output_dim)
    
    def forward(self, x):
        return self.fc(x)

dim = 10
output_dim = 5
policy_model = PolicyModel(dim, output_dim)
dpo_model = DPO(model=policy_model, beta=0.1)

preferred_seq = torch.randint(0, output_dim, (3, dim))
unpreferred_seq = torch.randint(0, output_dim, (3, dim))
loss = dpo_model(preferred_seq, unpreferred_seq)
print(loss)
```

### PyTorch 模型日志记录

一个用于全面记录模型执行过程的装饰器，包括参数、梯度和内存使用情况。

```python
import torch
from torch import nn
from zeta.utils.verbose_execution import verbose_execution

@verbose_execution(log_params=True, log_gradients=True, log_memory=True)
class YourPyTorchModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 64, 3)
        self.relu = nn.ReLU()
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(64 * 222 * 222, 10)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.flatten(x)
        x = self.fc(x)
        return x

model = YourPyTorchModel()
input_tensor = torch.randn(1, 3, 224, 224)
output = model(input_tensor)

# Gradient information requires backward pass
loss = output.sum()
loss.backward()
```

### Sigmoid 注意力

一种用 sigmoid 替代 softmax 的注意力机制，在保持性能的同时最高可提速 18%。

```python
import torch
from zeta import SigmoidAttention

batch_size = 32
seq_len = 128
dim = 512
heads = 8

x = torch.rand(batch_size, seq_len, dim)
mask = torch.ones(batch_size, seq_len, seq_len)

sigmoid_attn = SigmoidAttention(dim, heads, seq_len)
output = sigmoid_attn(x, mask)
print(output.shape)  # torch.Size([32, 128, 512])
```

## 文档

完整文档见 [zeta.apac.ai](https://zeta.apac.ai/)。

## 快速示例

在 [examples 文件夹](examples/README.md) 中有多种示例可供尝试

## 运行测试

运行完整的测试套件：

```bash
python3 -m pip install -e '.[testing]'  # Install extra dependencies for testing
python3 -m pytest tests/                # Run the entire test suite
```

更多细节请参考 CI 工作流配置。

## 社区

加入我们不断壮大的社区，获取实时支持、交流想法，并讨论如何构建更好的 AI 模型。

| 平台        | 链接                                                                         | 描述                        |
|-------------|------------------------------------------------------------------------------|-----------------------------|
| Docs        | [zeta.apac.ai](https://zeta.apac.ai)                                         | 官方文档                    |
| Discord     | [Join our Discord](https://discord.gg/EamjgSaEQf)                            | 实时聊天与社区              |
| Twitter     | [@kyegomez](https://twitter.com/kyegomez)                                    | 关注获取最新动态            |
| LinkedIn    | [The Swarm Corporation](https://www.linkedin.com/company/the-swarm-corporation) | 职业交流                    |
| YouTube     | [YouTube Channel](https://www.youtube.com/channel/UC9yXyitkbU_WSy7bd_41SqQ)  | 观看我们的视频              |

## 贡献

Zeta 是一个开源项目，欢迎贡献！如果你想添加新功能、修复 bug 或改进基础设施，我们非常期待你的参与。

**入门：**

- 挑选任意带有 `good first issue` 标签的 issue 开始
- 阅读我们的 [贡献指南](CONTRIBUTING.md)
- 查看我们的 [贡献看板](https://github.com/users/kyegomez/projects/1)，参与路线图讨论

**报告问题：**

- [Bug 报告](https://github.com/kyegomez/zeta/issues/new/choose)
- [功能请求](https://github.com/kyegomez/zeta/issues/new/choose)

## 我们的贡献者

感谢所有为这个优秀框架做出贡献的人 🙌

<a href="https://github.com/kyegomez/zeta/graphs/contributors">
  <img src="https://contrib.rocks/image?repo=kyegomez/zeta" alt="Contributors" />
</a>

---


## 引用

如果你在研究或项目中使用了 Zeta，请引用：

```bibtex
@misc{zetascale,
    title = {Zetascale Framework},
    author = {Kye Gomez},
    year = {2024},
    howpublished = {\url{https://github.com/kyegomez/zeta}},
}
```

## 许可证

Apache 2.0 许可证
