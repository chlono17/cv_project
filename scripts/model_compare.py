"""六種模型 × 預訓練 / 不預訓練的比較（2026-10-29 登記，見 STATUS.md「模型比較：六種模型 × 預訓練」）。

讀 $ASLCV_OUT/ablation3d/<vocab>_a2d<後綴>.csv（ablation3d.py）與 $ASLCV_OUT/final/rfsvm.csv、svm_nested.csv；
巢狀選模、官方切分、配對比較與措辭都與 final_compare.py 相同（5/5 折同向 =「穩定較好」、4/5 =「多數折較好」、其餘 =「沒有一致的差異」）。
RF / SVM 沒有預訓練版（不是神經網路，沒有可搬的權重）。
輸出 $ASLCV_OUT/final/model_compare_table.csv、model_compare_paired.csv。
用法：ASLCV_OUT=outputs/model_compare_20261029 python scripts/model_compare.py
"""
import final_compare as fc
import pandas as pd

DEEP = {"BiGRU": "a2d", "BiLSTM": "a2d_lstm", "1D-CNN": "a2d_cnn", "Transformer": "a2d_tf"}
PAIRS = ([(f"{m} 預訓練", f"{m} 不預訓練") for m in DEEP]
         + [(f"{m} 預訓練", "BiGRU 預訓練") for m in ["BiLSTM", "1D-CNN", "Transformer"]]
         + [(f"{m} 不預訓練", "BiGRU 不預訓練") for m in ["BiLSTM", "1D-CNN", "Transformer"]]
         + [("BiGRU 不預訓練", "RF"), ("RF", "SVM")])


def main():
    fc.MODELS = {f"{m} {k}": lab + s for m, lab in DEEP.items() for k, s in [("預訓練", ""), ("不預訓練", "_nopt")]}
    fc.PAIRS = PAIRS
    out = fc.OUTROOT / "final"
    for name in ["compare_table.csv", "compare_paired.csv"]:  # final_compare 寫固定檔名，跑完改名
        (out / name).unlink(missing_ok=True)
    fc.main()
    for name in ["compare_table.csv", "compare_paired.csv"]:
        (out / name).rename(out / f"model_{name}")
    tab = pd.read_csv(out / "model_compare_table.csv")
    print("\n== 摘要（% ；top1 ± 3 seed 標準差）")
    for vocab in ["demo30", "all100"]:
        t = tab[tab.vocab == vocab]
        print(vocab)
        for r in t.itertuples():
            print(f"  {r.model:18s} top1 {r.top1:5.1f} ± {r.top1_sd:3.1f}  top3 {r.top3:5.1f}  官方 {r.official_top1:5.1f}  每折秒數 {r.fit_s_per_fold}")


if __name__ == "__main__":
    main()
