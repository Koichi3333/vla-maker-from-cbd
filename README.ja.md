<div align="center">

# vla-maker-from-cbd

**人の動きのデータ（CBD）から、ヒューマノイドを動かす AI（VLA）を作る。**

**手元に GPU マシンは要りません。** 通しテストは CPU で動き、3B のモデルの学習と評価は、
ターミナル（ブラウザで開いた Codespace で十分）から操作する Colab の A100 で動きます。
[3つのコマンドで始める →](#gpu-マシンが無くても動かせる--ターミナルから-colab-へ)

[![smoke-test](https://github.com/Koichi3333/vla-maker-from-cbd/actions/workflows/smoke-test.yml/badge.svg)](https://github.com/Koichi3333/vla-maker-from-cbd/actions/workflows/smoke-test.yml)
[![No GPU machine needed](https://img.shields.io/badge/GPU-Colab%2C%20from%20your%20terminal-F9AB00?logo=googlecolab&logoColor=white)](#gpu-マシンが無くても動かせる--ターミナルから-colab-へ)

[English](README.md) · **[GPU 無しで動かす](#gpu-マシンが無くても動かせる--ターミナルから-colab-へ)** · [結果（詳細）](docs/results.ja.md) · [参加の仕方](CONTRIBUTING.ja.md) · [Common Behavior Data](https://github.com/Koichi3333/common-behavior-data)

<img src="docs/media/hero_video_to_vla.gif" width="544" alt="左: 椅子に座った人がテーブルのグラスに手を伸ばして飲む動画に、捉えた骨格を重ねたもの。右: VLA が動かすシミュレーションの人型が、マゼンタのグラスに手を伸ばして口元へ運ぶ">

*左: ふつうの動画を、体の動きのデータ（CBD）にしたところ。<br>
右: CBD で学習した VLA に「座ってテーブルのグラスを取り、飲んで、戻す」と指示したところ。グラス（マゼンタ）に手を伸ばし、口元まで運ぶ。*

<sub>左は [Common Behavior Data](https://github.com/Koichi3333/common-behavior-data) のサンプルで、この人物は学習データに入っていない。
右は MuJoCo の運動学のシミュレーション（姿勢を並べて再生するだけで、力は計算していない）。指は無く、手が届くとグラスが手に付く。
グラスに届くまでは外から手の通り道を示しているが（誘導）、口元へ運ぶ動きはモデル自身が出したもの。
この場面の 12 回の試行のうちの 1 回で、残りの 11 回はグラスがあごの高さより下で止まった。
動きの細かいカクつきは [`vla/smooth_motion.py`](vla/smooth_motion.py) で後から均している。</sub>

</div>

---

**VLA**（Vision-Language-Action）は、カメラの画像と指示文を受け取り、体の動きを出す AI のモデルです。
このリポジトリは、その学習データを **Common Behavior Data（CBD）** から作ります。CBD は、人の動作を骨の回転として記録する
オープンな形式で、人・ロボット・アバターといった特定の体に依存しません。

全体は 3 段の流れです。

1. **人の動画や mocap を CBD にする**（[common-behavior-data](https://github.com/Koichi3333/common-behavior-data) の生成器）
2. **CBD を学習データにして、NVIDIA GR00T N1.7 を追加学習する**（このリポジトリ）
3. **モデルが出した動きを CBD に戻し、ロボットやアバターに載せ替える**（CBD のアダプタ）

モデルが出す動きは、ロボットの関節の角度ではなく、**CBD の骨の回転そのもの**です（19 本の骨と腰の位置で、1 フレーム 117 個の数）。
そのため、MuJoCo の人型・Unitree G1・VRM のアバターのどれに載せるときも、**体ごとに学習し直す必要がありません**。

<a href="https://github.com/Koichi3333/common-behavior-data/blob/main/docs/media/CBD_Technical_Concept_Deck.pdf"><img src="docs/media/cbd_concept_deck.png" width="640" alt="Common Behavior Data technical concept: Motion + Gap, adapting to different bodies. CBD holds behavior on a shared timeline; each adapter fits a new body and records the differences that remain."></a>

*CBD の考え方を 1 枚にまとめたもの（[PDF](https://github.com/Koichi3333/common-behavior-data/blob/main/docs/media/CBD_Technical_Concept_Deck.pdf)、英語）。*

> **状態: 研究段階のプレビュー。一緒に進める人を探しています。** 最初から最後まで一通り動き、下の数字はすべて実測です。
> 難しい問題がいくつか残っていて、[下に](#手伝ってほしいこと)あえてそのまま並べています。

## 手伝ってほしいこと

今のところ 1 人で進めているプロジェクトです。次のどれかを引き受けてもらえると、大きく前に進みます。
どれも単独で取りかかれる大きさです。Issue にコメントするか、新しく立てて宣言してください。
進め方は [CONTRIBUTING.ja.md](CONTRIBUTING.ja.md) にあります。

| | 課題 | なぜ大事か | GPU |
| --- | --- | --- | --- |
| 🔴 | [#1](https://github.com/Koichi3333/vla-maker-from-cbd/issues/1) **誘導ありとなしの差を縮める。** 動かすときに外から手の通り道を示す（推論時の誘導）と、物まで届く割合は 0.93。モデル単体でも物のある方へ手を向けることはできるが、届く割合は 0.51 と約半分。学習の改善でも、誘導の改善でも、両方でも歓迎 | 誘導が良くなれば今の「使える形」がより確実になる。助けが少なくて済むモデルなら、もっと簡単な計画器でも動く | 学習: 要る（A100、1 回 約 30 CU）。誘導: 評価 1 回 約 1.4 CU |
| 🔴 | [#2](https://github.com/Koichi3333/vla-maker-from-cbd/issues/2) **物を扱う場面を撮影して、CBD として提供する。** 固定カメラで、座って・立って物を扱う様子を撮り、CBD の動画生成器で変換する | 一番足りないのはデータ。自分が権利を持つデータだけが、商用にも使えるモデルにつながる | 要らない |
| 🟠 | [#3](https://github.com/Koichi3333/vla-maker-from-cbd/issues/3) **動画の動きの予測で「今の姿勢を保つだけ」に勝つ（H-3）。** 動画から作った clip の続きを予測させると、今の最良は誤差 5.53° で、何もせず今の姿勢を保った場合の 5.05° にまだ負けている | 人の動きを本当に予測できているかの、ごまかしの利かない試験 | 要る（約 1 CU） |
| 🟠 | [#4](https://github.com/Koichi3333/vla-maker-from-cbd/issues/4) **Colab 以外の GPU で動かす。** `colab/vm_*.sh` を、手元の GPU・RunPod・Lambda・Modal などへ移す | 今は毎回、Google Drive をつなぐためにブラウザでの同意が要る | 各自 |
| 🟡 | [#5](https://github.com/Koichi3333/vla-maker-from-cbd/issues/5) **物理シミュレーションで確かめる。** 生成した G1 の動きを、接触や重力を計算するシミュレータ（Isaac、接触ありの MuJoCo）で再生し、何が崩れるかを報告する | ここまではすべて運動学（姿勢を並べるだけで、力は計算していない） | どちらでも |
| 🟡 | [#6](https://github.com/Koichi3333/vla-maker-from-cbd/issues/6) **指を足す。** CBD にはまだ指の骨が無く、「持つ」は手が物に近いかどうかの判定 | 本当に掴むには指が要る | 要らない |
| 🟢 | [#7](https://github.com/Koichi3333/vla-maker-from-cbd/issues/7) **ログを英訳する。** コードのコメントは英語にしたが、画面に出すメッセージやコマンドのヘルプの多くがまだ日本語 | ほかの人が入りやすくなる | 要らない |

初めての方は、まず [CPU の通しテスト](#1-cpu-の通しテストgpu-も重みも要らない) を回し、🟢 から選んでください。

## 全体のつながり

```
 自分の動画 ─┐                           （common-behavior-data）
 mocap ──────┼──► CBD の clip ───────────────────────────────────────────┐
             │    ボーン回転 19 本・腰・物・キャプション                  │
             │                                                           ▼
             │    vla/cbd_to_lerobot.py・vla/video_to_lerobot.py     CBD のアダプタ
             │      117 次元の state / action（6D の回転）＋ 指示文   MuJoCo・Isaac G1・VRM
             │    vla/humanml3d_to_video.py・render_with_objects.py        ▲
             │      体（と物の代理形状）を MuJoCo で 256px に描く          │
             ▼                                                           │
      LeRobot データ ──► GR00T N1.7 の追加学習（action head）──► 117 次元の行動
                                     ▲                                   │
              目標 ─► 計画器 ─► 推論時の誘導（vla/groot_guidance.py）      vla/state_to_cbd.py
              ▲
   VLM が同じ画面で物を指す（vla/vlm_target.py・vla/vlm_goal_depth.py）
```

- **モデルが出すのはロボットの動きではなく、CBD の骨格の動き。** ロボットへの載せ替えは、モデルの後ろで CBD のアダプタが行う。
  ロボットを替えても、データの集め直しも学習のし直しも要らない。
- **モデルが見るのは元の動画ではなく、描き直した画面。** 同じ姿勢をとらせた MuJoCo の無個性な体と、物の簡単な代理形状（円柱や箱）を描いたもの。
  人の顔や部屋は学習データに入らない。
- **物を選ぶのは VLM、体を動かすのは VLA。** VLM（画像を読める言語モデル。ここでは Gemini Robotics-ER）が、画面の中で指示された物を指す。
  その点を 3D の目標にして計画器が手の通り道を引き、VLA が動きを作る途中で腕をその通り道へ寄せる（推論時の誘導）。
  何を取るかは VLM、手の行き先は計画器、それを囲む体の動きは VLA という分担で、目標を変えるのに学習のし直しは要らない。
  この組み合わせを、このリポジトリでは「使える形」と呼んでいる。

## いまできること

**ひとことで: 誘導と組み合わせれば、物をどこに置いても、目標が VLM の選んだ点でも、9 割前後で手が物まで届く。誘導なし（モデル単体）では、物の方へ手を向けることはできるが、届くのは約半分。今は、その「方向」を「届く」に変えているのが誘導。**

学習に使っていない 7 場面で、物の位置を 3 通り（元の位置 / 25 cm ずらす / 体の反対側）に変え、それぞれ 4 回ずつ動かした結果です。
MuJoCo の運動学のシミュレーションで測りました。

| | 誘導あり・目標は正解の位置 | 誘導あり・目標は VLM が選んだ位置 | 誘導なし（モデル単体） | 合格の基準 |
| --- | ---: | ---: | ---: | ---: |
| 手が物から 10 cm 以内に来た割合: 元 / ずらし / 反対側 | 1.00 / 1.00 / 0.89 | **1.00 / 1.00 / 0.89** | 0.86 / 0.86 / 0.61 | |
| 手が、描いた物の方へ近づいた割合: ずらし / 反対側 | 1.00 / 1.00 | 1.00 / 1.00 | 0.96 / 0.71 | ≥ 0.7 |
| 手が物に届いた割合（「持てた」） | 0.94 | 0.93 | 0.51 | |
| 物を動かすと、手の行き先も付いていくか（H-4 の傾き。1 に近いほど物にぴったり付いていく） | +0.613 | – | +0.577 | ≥ 0.5 |
| 元の動き（HumanML3D）の予測の誤差。動画を混ぜても悪くならないか（H-1。小さいほど良い） | 9.55° | 同じ重み | 9.32° | ≤ 9.65° |

<sub>「誘導あり」は、`checkpoint-47000` に arm H の action head を載せ、誘導の強さ fk 0.3 で動かしたもの。このリポジトリではこれを「使える形」と呼んでいる。
「誘導なし」は arm J（30,000 ステップ学習した action head）を誘導なしで動かしたもの。</sub>

- VLM は **378 問すべて**で、指示された物を正しく選んだ（よく似た別の物を置いた場面も含む）。
- 動画から作った CBD を学習データの約半分まで混ぜても、元の動きの予測は**悪くならなかった**（H-1）。
- 生成した歩く動きは、CBD のアダプタでそのまま Unitree G1 に載った。向きのずれ（中央値）は、お手本にした動きより小さい（0.96° 対 1.54°）。

**まだ言えないこと:**

- 物理シミュレーションや実機で成功すること（ここまではすべて運動学）
- 指で掴むこと（「持てた」は、手が届く距離に来たら物を手に付ける判定）
- 誘導なしの VLA 単体で、物まで正確に届くこと
- 動画の続きの予測で、「今の姿勢を保つだけ」に勝つこと（H-3）

数字の全部は [docs/results.ja.md](docs/results.ja.md)（英語の要約は [docs/results.md](docs/results.md)）にあります。

<img src="docs/media/reach_three_positions.gif" width="720" alt="同じ場面でマゼンタのグラスの位置だけを 3 通り（元・25 cm ずらし・反対側）に変えると、そのたびに手がグラスへ向かい、届いた後はグラスが手と一緒に動く">

*指示も最初の姿勢も同じまま、グラス（マゼンタ）の位置だけを 3 通りに変えた。手はそのたびにグラスのある方へ向かい、届いた後はグラスが手と一緒に動く。*

<sub>MuJoCo の運動学のシミュレーション。手を伸ばす目標は VLM が画像から選んだ点（図には描いていない）で、誘導ありで動かしている。
冒頭と同じく [`vla/smooth_motion.py`](vla/smooth_motion.py) で後から均している。</sub>

<img src="docs/media/g1_walk.gif" width="360" alt="生成した a person walks forward を Unitree G1 に載せたもの"> <img src="docs/media/gen_crawl.gif" width="360" alt="生成した a person crawls on the floor">

*左: 「a person walks forward」（前へ歩く）と指示して生成した動きを、G1 に載せたもの（運動学）。右: 「a person crawls on the floor」（床を這う）。<br>
右の文は学習データに無く、這う動きの clip も学習データに 16 本しかない。*

## GPU マシンが無くても動かせる —— ターミナルから Colab へ

**このリポジトリを動かすのに、自分の GPU も CUDA のインストールもクラウドのプロジェクトも要りません。**
要るのは Google アカウントとターミナルだけで、ターミナルはブラウザで開いた GitHub Codespace で十分です。
GR00T N1.7 の学習と評価は Google Colab の A100 で動き、その VM の起動・実行・停止をターミナルから公式の
[Colab CLI](https://github.com/googlecolab/google-colab-cli) で行います。終わったら VM は返します。

```text
手元のターミナル（Codespace・ノート PC・SSH）          Google Colab の VM
  colab-cli/setup.sh        最初に1回
  colab-cli/auth.sh         最初に1回  ──────────►  Google アカウントでログイン
  colab/start.sh infer x               ──────────►  A100 を確保し、コードを送り、GR00T の環境を作る
  （ブラウザで Drive に同意）           ──────────►  重みは Hugging Face、データは Drive から読む
  colab/go.sh infer x                  ──────────►  評価（または学習）を切り離して実行
  colab download                       ◄──────────  結果をファイルで受け取る
  colab stop                           ──────────►  VM を解放
```

| 工程 | 動かす場所 | GPU と費用 |
| --- | --- | --- |
| [CPU の通しテスト](#1-cpu-の通しテストgpu-も重みも要らない) | ノート PC・Codespace・GitHub Actions | 不要・無料 |
| [`colab-cli/smoke_test.sh`](colab-cli/)（CLI の疎通） | Colab の CPU | 不要・無料枠で可 |
| 推論と評価 | Colab の A100（CLI から） | 目標ファイル 1 本で約 20 分・約 1.4 CU |
| 続きの学習 | Colab の A100（CLI から） | 5,000 ステップで約 1.5 時間・約 9 CU |

A100 には有料の Colab プランが要ります（約 5.3 CU/時）。無料枠の T4 では GR00T N1.7 を学習できません（flash-attn 2 が Ampere 以降を要求する）。

### まずはここから: [`colab-cli/`](colab-cli/)

[Common Behavior Data](https://github.com/Koichi3333/common-behavior-data) と同じ構成・同じコマンドです。
CBD の生成器を動かした環境なら、そのままこちらも動かせます。リポジトリのルートで:

```bash
colab-cli/setup.sh        # uv と google-colab-cli 0.7.5 を入れる（何度流してもよい）
colab-cli/auth.sh         # ログイン。マシンごとに1回。ブラウザでページが開く
colab-cli/smoke_test.sh   # CPU の VM を起動 → 実行 → ファイル回収 → 停止（約1分）
```

続きは [使える形を Colab で動かす](#2-使える形を-colab-で動かす) と [続きの学習](#3-続きの学習) です。

| 次に知りたいこと | 読むところ |
| --- | --- |
| 何に何が要り、いくらかかるか | [何に何が要るか](colab-cli/README.ja.md#何に何が要るか) |
| Codespace と自分のマシンで何が違うか（ログイン・`HF_TOKEN`・Rebuild で消えるもの） | [クラウドとローカルで違うところ](colab-cli/README.ja.md#クラウドとローカルで違うところ) |
| 落とし穴を避けたい（VM の止め忘れ、60 分のトークン、約 25 分で消える割り当て） | [守ること](colab-cli/README.ja.md#守ること) · [docs/colab.md](docs/colab.md) |
| Claude Code に操作させたい | [`colab-cli/CLAUDE.md`](colab-cli/CLAUDE.md)。[`.claude/settings.json`](.claude/settings.json) のフックが、止め忘れたセッションを警告します |

実際にこの方法で動かしたもの: Codespace 上の `google-colab-cli` 0.7.5 で、A100 での 500 ステップの学習と評価 2 本を
最後まで（2026-11-05）。道具を `colab-cli/` にまとめた後も、`smoke_test.sh` と A100 での評価 1 本が通りました（2026-11-09。数字は「いまできること」の表と同じ）。
重みを Drive ではなく Hugging Face から取る形（`WEIGHTS=hf`、既定）でも、A100 での評価 1 本が同じ数字で通りました（2026-11-19）。
詳細: [`colab-cli/README.ja.md`](colab-cli/README.ja.md#状態--何を動かし何をまだ動かしていないか)

## はじめかた

### 1. CPU の通しテスト（GPU も重みも要らない）

本物のモデルの代わりに「今の姿勢を保つだけ」の偽物を差し込み、誘導・評価・物を手に付ける処理・動画の書き出しが一通り動くかを確かめます。
ノート PC で数分です。

描画には OSMesa（ソフトウェアの OpenGL）を使うので、先に入れておきます（Debian / Ubuntu なら `sudo apt-get install libosmesa6`）。

```bash
pip install -r requirements.txt
MUJOCO_GL=osmesa python3 tests/smoke_test.py head          # 誘導で手が計画の経路に乗る（17.8 cm → 0）
MUJOCO_GL=osmesa python3 tests/smoke_test.py rollout       # 2 場面 × 60 フレーム。mp4 と軌跡を work/smoke/ へ
MUJOCO_GL=osmesa python3 tests/smoke_test.py rollout vlm   # 目標を VLM の点にして同じことをする
```

### 2. 使える形を Colab で動かす

要るものは次の 4 つです。

- A100 が使える Colab の契約
- `colab-cli/setup.sh` と `colab-cli/auth.sh` で入れてログインした Colab CLI（[上](#gpu-マシンが無くても動かせる--ターミナルから-colab-へ)）
- `nvidia/GR00T-N1.7-3B` と[この重み](#重み)の利用条件に同意したアカウントの Hugging Face のトークン（`HF_TOKEN`。Codespaces の Secret か、使い捨てなら `python3 colab-cli/tools/colab_secrets.py --set HF_TOKEN`。`colab/start.sh` が VM へ渡す。[詳細](colab-cli/README.ja.md#hf_token-を使い捨てにする)）
- Google Drive に置いた `data/b3_dataset.tar`（HumanML3D の描画済みデータ）。AMASS 由来のデータは再配布できないので、
  各自が AMASS から `colab/go.sh data` で作る（[docs/data.ja.md](docs/data.ja.md)）

```bash
bash colab/start.sh infer myrun        # A100 のセッションを作り、コードを送り、Drive の同意 URL で止まる
# /tmp/dm_url.txt の URL を開いて同意
bash colab/go.sh infer myrun           # 目標ファイル 1 本で約 20 分・約 1.4 CU
colab download -s myrun /content/run/results.tgz work/myrun/results.tgz
colab stop -s myrun                    # 必ず止める
```

Colab の落とし穴は [docs/colab.md](docs/colab.md) にまとめました。主なものは 3 つです。トークンは 60 分で切れる、通信が無いと約 25 分で
GPU の割り当てが消える、Drive へのコピーはアップロードの完了を待たずに終わったことになる。スクリプトはどれにも対処してあり、文書にはその理由を書いています。

### 3. 続きの学習

arm H（使える形の action head）を作ったときの手順です。`checkpoint-47000` から始め、HumanML3D（mocap の動きのデータ）に物つきの CBD を
混ぜて（`DUP=40` でフレームの約 50%）、action head（動きを出す部分）を学習します。

```bash
bash colab/start.sh train t1                           # 自分の clip を使うなら VIDEO_DATA=<LeRobot データ>
STEPS=5000 DUP=40 RUN=t1 bash colab/go.sh train t1     # 約 1.5 時間・約 9 CU。重みは Drive の runs/t1/ に
ACTION_HEAD=runs/t1/action_head.safetensors bash colab/go.sh infer ...   # 学習した head を使える形で評価
```

### 4. 自分の CBD を持ち込む

1. clip を撮り、[common-behavior-data](https://github.com/Koichi3333/common-behavior-data) の human-capture ノートブック（`examples/human-capture`）を回す。キャプションを付けるには Colab の秘密 `GEMINI_API_KEY` を設定する。設定しない場合は手順 3 で自分で書く。
2. ノートブックが出す zip を 1 本ずつ別のフォルダへ展開する。フォルダ名が clip の名前になる: `unzip cbd_dataset.zip -d work/my_clips/IMG_0001`（`04_behavior_dataset/` は直下でも `output/` の下でも変換側が見つける）
3. `python3 vla/video_to_lerobot.py --cbd-dir work/my_clips --out work/my_video` を実行する。117 次元の LeRobot データが書かれ、外した clip とその理由が表示される。理由は、キャプションが無い（`--caption "IMG_0001=a person waves."` で足す）か、骨格を捉えられたフレームが 90% 未満（`--min-pose-coverage`）のどちらか。
4. `VIDEO_DATA=work/my_video bash colab/start.sh train ...` で学習する。

物の状態は、ノートブックが主たる物に書く持ち手（`held_by`）から作ります。それより前に作った zip では、フレームごとの phase とどちらの手か（hand）から作ります。Grasp / Carry（トスでは Hold / Toss / Catch）なら主たる物をその手に持たせ、Flight なら物を隠します。物は簡単な形（ボール・カップ・ボトル・ボウル・本・スマホ）で描き、それ以外の種類の物は描きません。一度も持たない clip には物が付きません。展開した `source/` には元の動画が入っています。変換では読まないので、誤ってコミットや共有をしないでください。

mocap など、ほかの出所の CBD も同じように `vla/cbd_to_lerobot.py` を通せます。

## ファイルの配置

| 場所 | 中身 |
| --- | --- |
| `vla/` | 動くものすべて。CBD ↔ LeRobot の変換、描画、GR00T の modality config、評価、誘導、VLM の目標 |
| `colab-cli/` | Colab CLI の導入・ログイン・疎通確認（`setup.sh` / `auth.sh` / `smoke_test.sh`）と補助（Secret・pty の包み・セッションの付け直し・CU 残高）。CBD と同じ構成 |
| `colab/` | `start.sh` / `go.sh`（Codespace 側）、`vm_train.sh` / `vm_infer.sh` / `vm_data.sh`（VM 側）、`watch.sh`、`autostop.sh` |
| `data/video_reach/` | 物つきのデータ。実写 24 本（作者の動画。学習 13 本、評価用に取り分けた 11 本）＋ 誘導して作った合成 647 本、計 671 本。画像は含まない |
| `data/eval/` | 評価の仕様。評価用の 7 場面・学習側の 7 場面・VLM が選んだ目標 |
| `data/stats/` | `checkpoint-47000` の正規化の統計（誘導と通しテストが使う） |
| `tools/` | Hugging Face のメタデータ・README の GIF |
| `tests/smoke_test.py` | 上の CPU の通しテスト |
| `hf/README.md` | Hugging Face のリポジトリのモデルカード |
| `hf_dataset/README.md` | Hugging Face のデータセット（合成 647 本。`tools/make_hf_dataset.py` で作る）のカード |
| `docs/` | 結果・学習データと規約（`data.ja.md`）・Colab の運用・メディア |

## 重み

使える形は 2 つの重みでできています。どちらも GR00T N1.7（3B パラメータ）を元にしたものです。

- `checkpoint-47000`: 追加学習したチェックポイント全体。optimizer の状態を除いて約 12 GB。
- `action_head_bf16_v12e_armH.safetensors`: arm H の action head。3.2 GB。

Hugging Face の **[Koichi3333/vla-maker-from-cbd](https://huggingface.co/Koichi3333/vla-maker-from-cbd)** で公開しています。
取るには、Hugging Face にログインして、下の利用条件（非商用の研究・評価に限る）に同意する必要があります（gated）。

Colab のスクリプトは、`HF_TOKEN` を使ってここから 2 つとも取ります（`colab/vm_fetch_base.py`）。Drive に写しは要りません。
約 15 GB を落とす前に、`colab/go.sh` が小さなファイル 1 つで読めるかを確かめます。`WEIGHTS=drive` にすると、従来どおり
Drive の `MyDrive/VLA/VLA_1_0/` から読みます（`ckpt/checkpoint-47000/`、`v12e/…armH.safetensors`。置き場所は `DRIVE=` で変えられる）。
自分で学習した action head（`ACTION_HEAD=runs/<run>/action_head.safetensors`）と `data/b3_dataset.tar` は、常に Drive から読みます。

- Drive から Hugging Face へ上げ直す: `colab/hf_upload.sh`（モデルカードは `hf/README.md`）
- 学習用の描画データ `b3_dataset.tar` を作り直す: `colab/go.sh data`。元になる HumanML3D は、各自が AMASS から作る（[docs/data.ja.md](docs/data.ja.md)）

## ライセンス

**ひとことで: コードは自由に使えます（Apache-2.0）。重みと学習データは非商用（研究・評価）に限ります。**

- **このリポジトリのコード**: Apache License 2.0（[LICENSE](LICENSE)）。
- **`docs/media/hero_video_to_vla.gif` の左半分**: Common Behavior Data のサンプル動画に由来し、このリポジトリのライセンスの対象外。
  条件は同リポジトリの [THIRD_PARTY_NOTICES.md](https://github.com/Koichi3333/common-behavior-data/blob/main/THIRD_PARTY_NOTICES.md) に従う。
- **GR00T N1.7 とそれを元にした重み**: GR00T N1.7 は、モデルカードでは **NVIDIA Open Model License** だが、同梱の `LICENSE` は
  非商用の **NVIDIA License** になっている。重みは両方を満たすよう、非商用（研究・評価）に限って配布する。条件はモデルのリポジトリの `NOTICE`
  （元は [`hf/NOTICE`](hf/NOTICE)）。**Built on NVIDIA Cosmos**: 画像と言語を読む部分（backbone）は Cosmos-Reason2-2B。
- **学習データ**: HumanML3D / AMASS と SMPL（動画の胴の当てはめに使用）は**非商用の研究用**。これらで学習した重みと
  `data/video_reach/` も同じ扱い。非商用の研究のための学習は認められているが、AMASS 由来の動きのデータは再配布できないので、
  各自が AMASS から直接入手する。商用に使うには、自分が権利を持つデータが要る。提供してもらう CBD の clip が大事なのはこのため。
  詳しくは [docs/data.ja.md](docs/data.ja.md) と [data/README.md](data/README.md)。

## 引用

この成果を使うときは、土台にした **AMASS**・**SMPL**・**HumanML3D**・**HumanAct12**・**GR00T N1** も引用してください。
AMASS と SMPL は、使った出版物で論文を引用することを規約で求めています。BibTeX は [docs/data.md](docs/data.md#citations)。

## 謝辞

NVIDIA Isaac GR00T（Built on NVIDIA Cosmos）・HumanML3D・AMASS・SMPL・MuJoCo・LeRobot・SAM 2・MediaPipe・ROMP・Gemini Robotics-ER。
