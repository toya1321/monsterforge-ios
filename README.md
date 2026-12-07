# MonsterForge iOS

iPhone上でモンスターを生成・プレビュー・書き出しするアプリ(SwiftUI + SceneKit、外部ライブラリなし)。

## インストール(SideStore)
1. [Releases](https://github.com/toya1321/monsterforge-ios/releases) から最新の `MonsterForge-unsigned.ipa` をiPhoneに保存
2. SideStore で IPA を選んでインストール(SideStoreが再署名)

## できること
- 体型5種(軟体・二足・四足・ドラゴン・昆虫)を、パラメータ41項目またはテキスト(キーワード辞書)から生成
- プレビュー: 回転・拡大、正面/側面/背面、ワイヤー、ボーン、セル陰影、ライト角度、三角形数、19モーション再生
- 派生: 色違い(最後はレア色)、進化2/3段階、ライブラリ内の個体との配合
- 書き出し: GLB(スキン・19アニメ・パレットテクスチャ・spec埋め込み)、LOD付き。
  保存先は「ファイル」App > このiPhone内 > MonsterForge > export。共有ボタンからPCへ送れる
- ライブラリ: 生成した設定(JSON)を自動保存。タップで再生成

## 構成
- `Sources/MonsterCore/` 生成エンジン(SDF造形 → Surface Nets → QEM間引き → 自動ウェイト → IK付き手続きアニメ → GLB)
- `Sources/CLI/` 同じエンジンのmacOSコマンド版(CI検証用)
- `App/` iPhoneアプリ画面
- `.github/workflows/core.yml` macOS上で13体を実生成し、独立検証ツールでGLBを検査。結果は `ci-output` ブランチに置く
- `.github/workflows/ios.yml` 署名なしIPAをビルドしてReleaseに公開

## 検証状況
- CI(macOS)上で生成エンジンを実行。GLB 39ファイルの構造検証はエラー0
- GLBから仕様どおりに再スキニングして姿勢と形状を描画し、Python版と同等であることを確認
- IPAの構造(arm64、署名なし、Info.plist)を確認済み
- **実機(iPhone)での動作は未確認**。特に次の点は要確認:
  - SceneKitのセル陰影シェーダ
  - 操作感
  - 「ファイル」Appでの表示
