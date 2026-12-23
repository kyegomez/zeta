[![Multi-Modality](images/agorabanner.png)](https://discord.gg/qUtxnK2NMf)

# Zeta — Zetascale Transformer をシームレスに作る


[![Docs](https://readthedocs.org/projects/zeta/badge/)](https://zeta.readthedocs.io)

<p>
  <a href="https://github.com/kyegomez/zeta/blob/main/LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/license-MIT-blue.svg" /></a>
  <a href="https://pypi.org/project/zetascale"><img alt="MIT License" src="https://badge.fury.io/py/zetascale.svg" /></a>
</p>

最小行数で、超強力なマルチモダリティモデルをシームレスかつ効率的に作る。

# 🤝 1 対 1 セッションを予約
作成者の [Kye との 1 対 1 セッション](https://calendly.com/apacai/agora) を予約し、問題の議論、フィードバック、またはあなたのために Zeta を改善する方法を検討できる。

## インストール

インストール：
```
pip install zetascale
```

手元で開発するには：
```
git clone https://github.com/kyegomez/zeta.git
cd zeta
pip install -e .
```

## 旅の開始

前述のブレークスリー研究機能で強化されたモデルの作成は容易だ。有名な Flash Attention を素早く具現化する例：

```python
import torch
from zeta import FlashAttention

q = torch.randn(2, 4, 6, 8)
k = torch.randn(2, 4, 10, 8)
v = torch.randn(2, 4, 10, 8)

attention = FlashAttention(causal=False, dropout=0.1, flash=True)
output = attention(q, k, v)

print(output.shape) 

```

# ドキュメント
[ドキュメントはこちら、zeta.apac.ai にある](https://zeta.apac.ai)

# ビジョン
Zeta は、無限のスケーラビリティで最も高性能で信頼できる基盤モデルを effortless に作れる主要フレームワークとライブラリであることを願っている。

## 謝辞
Zeta は LucidRains のリポジトリと [FairSeq](https://github.com/facebookresearch/fairseq) および [UniLM](https://github.com/kyegomez/unilm) の要素に感化された傑作である。

## 貢献
貢献はあなた頼みだ；このリポジトリの保守は Kye 一人であり、とても難しい。だからどんな貢献も、私だけでなく、このリポジトリに倚って世界最高級の AI モデルを作る Zeta のユーザーにも無限に感謝される。

* プロジェクトボードへ行って、実装すべき開いた機能や挑むべきバグを見る

## Todo
* プロジェクトボードへ行って、実装すべき開いた機能や挑むべきバグを見る

## プロジェクトボード
[今週のイテレーションはここ](https://github.com/users/kyegomez/projects/7/views/2)