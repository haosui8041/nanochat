> この文書は [README.md](README.md) の日本語訳です。

# nanochat

![nanochat logo](dev/nanochat.png)
![scaling laws](dev/scaling_laws_jan26.png)

nanochatは、LLMを学習するための最もシンプルな実験基盤です。単一のGPUノード上で動作するように設計されており、コードは最小限でハック可能、そしてトークナイズ、事前学習、ファインチューニング、評価、推論、チャットUIといったLLMの主要な工程をすべてカバーしています。たとえば、（2019年には学習に約43,000ドルかかった）GPT-2相当の能力を持つLLMを、わずか48ドル（8×H100 GPUノードで約2時間）で自分で学習し、おなじみのChatGPT風のウェブUIで対話することができます。スポットインスタンスを使えば、総コストは約15ドルにまで近づけられます。より一般的には、nanochatは「複雑さのダイヤル」をたった1つ設定するだけで、計算最適なモデルのミニシリーズ全体を学習できるよう、すぐに使える形で構成されています。そのダイヤルが `--depth`、すなわちGPTトランスフォーマーモデルの層数です（GPT-2相当の能力はちょうど深さ26あたりで得られます）。その他のすべてのハイパーパラメータ（トランスフォーマーの幅、ヘッド数、学習率の調整、学習ホライズン、重み減衰など）は、最適になるよう自動的に計算されます。

リポジトリに関する質問については、Devin/Cognitionによる [DeepWiki](https://deepwiki.com/karpathy/nanochat) を使って質問するか、[Discussionsタブ](https://github.com/karpathy/nanochat/discussions) を利用するか、Discordの [#nanochat](https://discord.com/channels/1020383067459821711/1427295580895314031) チャンネルに立ち寄ることをおすすめします。

## GPT-2到達時間リーダーボード

現在、開発の主な焦点は、最も多くの計算を要する事前学習の段階のチューニングに置かれています。modded-nanogptリポジトリに着想を得て、また進歩とコミュニティの協力を促すために、nanochatは「GPT-2スピードラン」のリーダーボードを維持しています。これは、DCLM COREスコアで測定されるGPT-2相当の能力にnanochatモデルを学習するために要する実時間（ウォールクロックタイム）です。[runs/speedrun.sh](runs/speedrun.sh) スクリプトは、GPT-2相当のモデルを学習して対話するための基準となる方法を常に反映しています。現在のリーダーボードは次のとおりです。

| # | 時間 | val_bpb | CORE | 説明 | 日付 | コミット | 貢献者 |
|---|-------------|---------|------|-------------|------|--------|--------------|
| 0 | 168時間 | - | 0.2565 | オリジナルのOpenAI GPT-2チェックポイント | 2019 | - | OpenAI |
| 1 | 3.04 | 0.74833 | 0.2585 | d24ベースライン、わずかに過学習 | 2026年1月29日 | 348fbb3 | @karpathy |
| 2 | 2.91 | 0.74504 | 0.2578 | d26わずかに学習不足 **+fp8** | 2026年2月2日 | a67eba3 | @karpathy |
| 3 | 2.76 | 0.74645 | 0.2602 | 総バッチサイズを1Mトークンに引き上げ | 2026年2月5日 | 2c062aa | @karpathy |
| 4 | 2.02 | 0.71854 | 0.2571 | データセットをNVIDIA ClimbMixに変更 | 2026年3月4日 | 324e69c | @ddudek @karpathy |
| 5 | 1.80 | 0.71808 | 0.2690 | autoresearch [ラウンド1](https://x.com/karpathy/status/2031135152349524125) | 2026年3月9日 | 6ed7d1d | @karpathy |
| 6 | 1.65 | 0.71800 | 0.2626 | autoresearchラウンド2 | 2026年3月14日 | a825e63 | @karpathy |

私たちが最も重視する指標は「GPT-2到達時間」、すなわち8×H100 GPUノードでGPT-2（1.6B）のCORE指標を上回るために必要な実時間です。GPT-2のCOREスコアは0.256525です。2019年にはGPT-2の学習に約43,000ドルかかっていたので、スタック全体にわたる7年間の数々の進歩のおかげで、いまやはるかに高速に、しかも100ドルを大きく下回るコストで実現できるのは驚くべきことです（たとえば現在の約3ドル/GPU/時で、8×H100ノードは約24ドル/時なので、2時間で約48ドルです）。

リーダーボードの解釈方法や貢献方法に関する詳しいドキュメントは [dev/LEADERBOARD.md](dev/LEADERBOARD.md) を参照してください。

## はじめに

### セットアップ

nanochatは依存関係の管理に [uv](https://docs.astral.sh/uv/) を使用します。インストールするには次のようにします。

```bash
uv sync --extra gpu    # Use for CUDA (A100/H100/etc.)
uv sync --extra cpu    # (or) Use for CPU-only / MPS
source .venv/bin/activate
```

開発用には（pytest、matplotlib、ipykernel、transformersなどを追加します）。

```bash
uv sync --extra gpu --group dev
```

### GPT-2を再現して対話する

最も楽しめるのは、自分自身のGPT-2を学習してそれと対話することです。そのためのパイプライン全体は単一のファイル [runs/speedrun.sh](runs/speedrun.sh) に収められており、8×H100 GPUノードで実行するように設計されています。お好みのプロバイダー（たとえば私は [Lambda](https://lambda.ai/service/gpu-cloud) を使っていて気に入っています）で新しい8×H100 GPUボックスを起動し、学習スクリプトを開始します。

```bash
bash runs/speedrun.sh
```

これは実行に約3時間かかるので、screenセッションの中で行うとよいでしょう。完了したら、ChatGPT風のウェブUIを通じてそれと対話できます。ローカルのuv仮想環境が有効になっていることを再度確認し（`source .venv/bin/activate` を実行）、サーブします。

```bash
python -m scripts.chat_web
```

そして表示されたURLにアクセスします。正しくアクセスするように注意してください。たとえばLambdaでは、自分がいるノードのパブリックIPに続けてポートを指定します。たとえば [http://209.20.xxx.xxx:8000/](http://209.20.xxx.xxx:8000/) のようにします。そうしたら、いつもChatGPTと話すように自分のLLMと話しましょう！物語や詩を書かせてみてください。あなたが誰なのかを尋ねて、幻覚（ハルシネーション）を見てみましょう。空はなぜ青いのか尋ねてみてください。あるいはなぜ緑なのか、と。このスピードランは4e19 FLOPs相当の能力のモデルなので、幼稚園児と話しているようなものです :)。

---

<img width="2672" height="1520" alt="image" src="https://github.com/user-attachments/assets/ed39ddf8-2370-437a-bedc-0f39781e76b5" />

---

いくつか補足です。

- このコードはAmpere世代の8×A100 GPUノードでも問題なく動作しますが、少し遅くなります。
- すべてのコードは `torchrun` を省略することで単一GPUでも問題なく動作し、ほぼ同一の結果を生成します（コードは自動的に勾配累積に切り替わります）が、8倍長く待つ必要があります。
- GPUのVRAMが80GB未満の場合、ハイパーパラメータの一部を調整しないとOOM（VRAM不足）になります。スクリプト内の `--device-batch-size` を探し、収まるまで小さくしてください。たとえば32（デフォルト）から16、8、4、2、あるいは1にまで下げます。それより小さくする場合は、もう少し中身を理解して工夫する必要があります。
- コードの大半はかなり素直なPyTorchなので、それをサポートするもの（xpu、mpsなど）であれば何でも動作するはずですが、私自身がこれらすべてのコードパスを試したわけではないので、未整備な部分があるかもしれません。

## 研究

あなたが研究者でnanochatの改善に協力したい場合、注目すべき2つのスクリプトは [runs/scaling_laws.sh](runs/scaling_laws.sh) と [runs/miniseries.sh](runs/miniseries.sh) です。関連するドキュメントは [Jan 7 miniseries v1](https://github.com/karpathy/nanochat/discussions/420) を参照してください。手早く実験するには（約5分の事前学習）、私のお気に入りのスケールは12層モデル（GPT-1サイズ）の学習です。たとえば次のようにします。

```
OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- \
    --depth=12 \
    --run="d12" \
    --model-tag="d12" \
    --core-metric-every=999999 \
    --sample-every=-1 \
    --save-every=-1 \
```

これはwandb（実行名 "d12"）を使用し、CORE指標を最終ステップでのみ実行し、中間チェックポイントのサンプリングと保存を行いません。私はコードの何かを変更し、d12（あるいはd16など）を再実行して、それが役立ったかどうかを反復ループで確認するのが好きです。ある実行が役立つかどうかを見るために、私は次のwandbのプロットを監視するのが好きです。

1. `val_bpb`（語彙サイズに依存しない単位であるbits per byte（バイトあたりのビット数）で表した検証損失）を、`step`、`total_training_time`、`total_training_flops` の関数として。
2. `core_metric`（DCLM COREスコア）
3. VRAM使用率、`train/mfu`（Model FLOPS utilization：モデルFLOPS利用率）、`train/tok_per_sec`（学習スループット）

例は [こちら](https://github.com/karpathy/nanochat/pull/498#issuecomment-3850720044) を参照してください。

重要なのは、nanochatが「複雑さのダイヤル」たった1つ、すなわちトランスフォーマーの深さを中心に書かれ、構成されているということです。この1つの整数が、その他のすべてのハイパーパラメータ（トランスフォーマーの幅、ヘッド数、学習率の調整、学習ホライズン、重み減衰など）を自動的に決定するので、学習されたモデルは計算最適な形で出来上がります。その狙いは、ユーザーがこれらについて考えたり設定したりする必要がないようにすることです。ユーザーは単に `--depth` を使ってより小さい、あるいはより大きいモデルを求めるだけで、すべてが「ただ動く」のです。深さをスイープすることで、さまざまなサイズの計算最適モデルからなるnanochatミニシリーズが得られます。GPT-2相当の能力のモデル（現時点で最も関心が高いもの）は、現在のコードではちょうどd24〜d26の範囲のどこかにあります。ただし、リポジトリへの変更候補は、すべての深さの設定で機能するほど原理的に妥当でなければなりません。

## CPU / MPSでの実行

スクリプト [runs/runcpu.sh](runs/runcpu.sh) は、CPUまたはApple Silicon上で実行する非常に簡単な例を示しています。学習されるLLMを大幅に縮小し、数十分程度の妥当な時間内に収まるようにします。この方法では強力な結果は得られません。

## 精度 / データ型

nanochatは `torch.amp.autocast` を使用しません。代わりに、精度は単一のグローバルな `COMPUTE_DTYPE`（`nanochat/common.py` で定義）を通じて明示的に管理されます。デフォルトでは、これはお使いのハードウェアに基づいて自動検出されます。

| ハードウェア | デフォルトのデータ型 | 理由 |
|----------|--------------|-----|
| CUDA SM 80+ (A100, H100, ...) | `bfloat16` | ネイティブのbf16テンソルコア |
| CUDA SM < 80 (V100, T4, ...) | `float32` | bf16なし。fp16は `NANOCHAT_DTYPE=float16` で利用可能（GradScalerを使用） |
| CPU / MPS | `float32` | 低精度テンソルコアなし |

`NANOCHAT_DTYPE` 環境変数でデフォルトを上書きできます。

```bash
NANOCHAT_DTYPE=float32 python -m scripts.chat_cli -p "hello"   # force fp32
NANOCHAT_DTYPE=bfloat16 torchrun --nproc_per_node=8 -m scripts.base_train  # force bf16
```

仕組み：モデルの重みは（オプティマイザの精度のために）fp32で保存されますが、私たちのカスタム `Linear` レイヤーがフォワードパス中にそれらを `COMPUTE_DTYPE` にキャストします。埋め込みはメモリを節約するために直接 `COMPUTE_DTYPE` で保存されます。これにより、autocastと同じ混合精度の利点を得つつ、どの精度で何を実行するかを完全に明示的に制御できます。

注意：`float16` での学習は、勾配のアンダーフローを防ぐために `base_train.py` で `GradScaler` を自動的に有効にします。SFTもこれをサポートしていますが、RLは現在サポートしていません。fp16での推論はどこでも問題なく動作します。

## ガイド

役立つ情報が含まれているかもしれないガイドをいくつか公開しています。新しいものから古いものの順です。

- [Feb 1 2026: Beating GPT-2 for <<$100: the nanochat journey](https://github.com/karpathy/nanochat/discussions/481)
- [Jan 7 miniseries v1](https://github.com/karpathy/nanochat/discussions/420) は最初のnanochatミニシリーズのモデルについて説明しています。
- nanochatに新しい能力を追加するには、[Guide: counting r in strawberry (and how to add abilities generally)](https://github.com/karpathy/nanochat/discussions/164) を参照してください。
- nanochatをカスタマイズするには、Discussionsの [Guide: infusing identity to your nanochat](https://github.com/karpathy/nanochat/discussions/139) を参照してください。これは、合成データの生成とそのデータをSFT段階に混ぜ込むことを通じて、nanochatのパーソナリティをどのように調整できるかを説明しています。
- [Oct 13 2025: original nanochat post](https://github.com/karpathy/nanochat/discussions/1) はnanochatを紹介していますが、現在では一部の情報が古くなっており、モデルも現在のmasterより（結果が悪い）かなり古いものになっています。

## ファイル構成

```
.
├── LICENSE
├── README.md
├── dev
│   ├── gen_synthetic_data.py       # アイデンティティ用の合成データの例
│   ├── generate_logo.html
│   ├── nanochat.png
│   └── repackage_data_reference.py # 事前学習データのシャード生成
├── nanochat
│   ├── __init__.py                 # 空
│   ├── checkpoint_manager.py       # モデルチェックポイントの保存／読み込み
│   ├── common.py                   # 各種の小さなユーティリティ、利便性向上
│   ├── core_eval.py                # ベースモデルのCOREスコアを評価（DCLM論文）
│   ├── dataloader.py               # トークナイズする分散データローダー
│   ├── dataset.py                  # 事前学習データのダウンロード／読み込みユーティリティ
│   ├── engine.py                   # KVキャッシュによる効率的なモデル推論
│   ├── execution.py                # LLMがツールとしてPythonコードを実行できるようにする
│   ├── gpt.py                      # GPT nn.Moduleトランスフォーマー
│   ├── logo.svg
│   ├── loss_eval.py                # （損失の代わりに）bits per byteを評価
│   ├── optim.py                    # AdamW + Muonオプティマイザ、1GPUおよび分散
│   ├── report.py                   # nanochatレポートを書くためのユーティリティ
│   ├── tokenizer.py                # GPT-4スタイルのBPEトークナイザーラッパー
│   └── ui.html                     # nanochatフロントエンド用のHTML/CSS/JS
├── pyproject.toml
├── runs
│   ├── miniseries.sh               # ミニシリーズ学習スクリプト
│   ├── runcpu.sh                   # CPU/MPSでの実行方法の小さな例
│   ├── scaling_laws.sh             # スケーリング則の実験
│   └── speedrun.sh                 # 約100ドルのnanochat d20を学習
├── scripts
│   ├── base_eval.py                # ベースモデル：COREスコア、bits per byte、サンプル
│   ├── base_train.py               # ベースモデル：学習
│   ├── chat_cli.py                 # チャットモデル：CLI経由で対話
│   ├── chat_eval.py                # チャットモデル：評価タスク
│   ├── chat_rl.py                  # チャットモデル：強化学習
│   ├── chat_sft.py                 # チャットモデル：SFTの学習
│   ├── chat_web.py                 # チャットモデル：WebUI経由で対話
│   ├── tok_eval.py                 # トークナイザー：圧縮率を評価
│   └── tok_train.py                # トークナイザー：学習する
├── tasks
│   ├── arc.py                      # 多肢選択式の科学問題
│   ├── common.py                   # TaskMixture | TaskSequence
│   ├── customjson.py               # 任意のjsonl会話からTaskを作成
│   ├── gsm8k.py                    # 8Kの小学校算数問題
│   ├── humaneval.py                # 名称は誤解を招くが、シンプルなPythonコーディングタスク
│   ├── mmlu.py                     # 幅広いトピックの多肢選択式問題
│   ├── smoltalk.py                 # HFのSmolTalkを集約したデータセット
│   └── spellingbee.py              # モデルにスペリング／文字数えを教えるタスク
├── tests
│   └── test_engine.py
└── uv.lock
```

## コントリビューション

nanochatの目標は、1000ドル未満の予算でエンドツーエンドに扱えるマイクロモデルの最先端を向上させることです。アクセシビリティとは、全体のコストだけでなく、認知的な複雑さに関するものでもあります。nanochatは、隅々まで設定可能なLLM「フレームワーク」ではありません。コードベースに巨大な設定オブジェクト、モデルファクトリ、if-then-elseの怪物は存在しません。これは、最初から最後まで実行して、対話できるChatGPTモデルを生成するように設計された、単一の、まとまりのある、最小限で、読みやすく、ハック可能で、最大限にフォークしやすい「強力なベースライン」コードベースです。現在、私個人にとって最も興味深いのは、GPT-2への到達遅延を短縮すること（すなわちCOREスコアを0.256525より上にすること）です。現在これには約3時間かかりますが、事前学習段階を改善することでさらに短縮できます。

現在のAIポリシー：開示。PRを提出する際は、LLMによる実質的な貢献があった部分、および自分で書いていない、あるいは完全には理解していない部分があれば申告してください。

## 謝辞

- 名前（nanochat）は、事前学習のみをカバーしていた私の以前のプロジェクト [nanoGPT](https://github.com/karpathy/nanoGPT) に由来します。
- nanochatはまた、明確な指標とリーダーボードでnanoGPTリポジトリをゲーム化した [modded-nanoGPT](https://github.com/KellerJordan/modded-nanogpt) にも着想を得ており、その多くのアイデアと事前学習向けの一部の実装を借用しています。
- finewebとsmoltalkを提供してくれた [HuggingFace](https://huggingface.co/) に感謝します。
- このプロジェクトの開発に使用した計算資源を提供してくれた [Lambda](https://lambda.ai/service/gpu-cloud) に感謝します。
- 助言と指導をくれた、LLMの達人 🧙‍♂️ Alec Radfordに感謝します。
- nanochatのissue、プルリクエスト、ディスカッションの管理を手伝ってくれたリポジトリの長 Sofie [@svlandeg](https://github.com/svlandeg) に感謝します。

## 引用

nanochatが研究に役立った場合は、単に次のように引用してください。

```bibtex
@misc{nanochat,
  author = {Andrej Karpathy},
  title = {nanochat: The best ChatGPT that \$100 can buy},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/karpathy/nanochat}
}
```

## ライセンス

MIT
