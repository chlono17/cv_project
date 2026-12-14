"""S3 核對 G1／G1b／G1idle（伺服器）：完整性、時間、幀數一致；遠距離（掌長）與換手（MediaPipe 左右 slot、pose 哪隻手腕舉起、手在兩肩中點哪一側）。
不跑任何手勢判斷。用法：python scripts/gesture_s3_check.py
G1L 錄完後核對（STATUS.md「G1L 慢速手勢補錄 + S4 重跑：事先登記」）：python scripts/gesture_s3_check.py --g1l
"""
import csv, numpy as np, cv2, sys
from pathlib import Path
R = Path('/home/chuyi/cv_project/data')
def palm(h, W, H):  # h (21,3) -> 手腕到中指根，像素
    return float(np.hypot((h[0,0]-h[9,0])*W, (h[0,1]-h[9,1])*H))
def seg_stats(npz):
    d = np.load(npz); hs = d['hands']; W, H = d['size']
    det = ~np.isnan(hs[:, :, 0, 0])            # (T,2)
    pl = [palm(hs[t, s], W, H) for t in range(len(hs)) for s in (0, 1) if det[t, s]]
    return dict(T=len(hs), det=det.any(1).mean(), n0=int(det[:,0].sum()), n1=int(det[:,1].sum()),
                both=int(det.all(1).sum()), palm=np.median(pl) if pl else np.nan)
def check(sess):
    log = list(csv.DictReader(open(R/f'webcam/chuyi/session{sess}/log.csv')))
    rows = {}
    for r in log: rows[r['file']] = r   # 後面的列覆蓋前面
    bad = []
    out = []
    for f, r in rows.items():
        mp4 = R/f'webcam/chuyi/session{sess}/{f}.mp4'
        n_mp4 = int(cv2.VideoCapture(str(mp4)).get(cv2.CAP_PROP_FRAME_COUNT))
        n_ts = len(np.load(R/f'webcam/chuyi/session{sess}/{f}_ts.npy'))
        st = seg_stats(R/f'webcam_laptop/chuyi/session{sess}/{f}.npz')
        if not (int(r['frames']) == n_mp4 == n_ts == st['T']): bad.append((f, r['frames'], n_mp4, n_ts, st['T']))
        out.append(dict(file=f, gloss=r['gloss'], rep=int(r['rep']), time=r['time'], camera=r['camera'],
                        fps=r['fps'], sec=float(r['seconds']), rec_det=float(r['hand_detect']), **st))
    print(f'== {sess}: log 列數 {len(log)}，去重 {len(rows)} 段；幀數不一致 {bad}')
    print('  時間', min(o['time'] for o in out), '～', max(o['time'] for o in out),
          '；camera', {o['camera'] for o in out}, '；fps', {o['fps'] for o in out})
    print('  秒數 %.2f～%.2f（中位數 %.2f）；錄製偵測率最低 %.3f（中位數 %.3f）；全無手的段 %d' % (
        min(o['sec'] for o in out), max(o['sec'] for o in out), np.median([o['sec'] for o in out]),
        min(o['rec_det'] for o in out), np.median([o['rec_det'] for o in out]), sum(o['det']==0 for o in out)))
    return out
def side(o):  # 單手片段主要用哪個 slot
    return 0 if o['n0'] > o['n1'] else 1
def longest_run_sec(sess, f):  # 手（任一隻）連續出現的最長時間，秒；用每幀時間戳
    d = np.load(R/f'webcam_laptop/chuyi/session{sess}/{f}.npz'); det = (~np.isnan(d['hands'][:, :, 0, 0])).any(1)
    ts = np.load(R/f'webcam/chuyi/session{sess}/{f}_ts.npy'); dt = float(np.median(np.diff(ts))) if len(ts) > 1 else 0.0
    best, start = 0.0, None
    for t, x in enumerate(list(det) + [False]):
        if x and start is None: start = t
        if not x and start is not None:
            best = max(best, float(ts[t-1] - ts[start]) + dt); start = None
    return best

def g1l():  # STATUS.md「G1L 慢速手勢補錄 + S4 重跑：事先登記」的「錄完後核對」；不跑手勢判斷
    REG = '2026-12-14 16:03:39'   # 登記 commit 27b35aa 的時間
    G = ['one', 'two', 'three', 'thumb', 'wave', 'prayer', 'fist']
    L = check('G1L')
    print('\n== G1L 完整性')
    reps = {g: sorted(o['rep'] for o in L if o['gloss'] == g) for g in G}
    print('  段數 70：', len(L) == 70, f'（{len(L)}）；每種 rep 1~10 各一次：',
          all(reps[g] == list(range(1, 11)) for g in G), {g: reps[g] for g in G if reps[g] != list(range(1, 11))})
    print('  全部晚於登記', REG, '：', min(o['time'] for o in L) > REG, '；camera 全為 1：', {o['camera'] for o in L} == {'1'})
    for o in L: o['run'] = longest_run_sec('G1L', o['file'])
    print('\n== 時間條件：手連續出現的最長時間，每種中位數 ≥ 2.0 秒（wave ≥ 3.0）')
    for g in G:
        r = [o['run'] for o in L if o['gloss'] == g]; need = 3.0 if g == 'wave' else 2.0
        print(f'  {g:6s} 中位數 {np.median(r):.2f} 秒（範圍 {min(r):.2f}～{max(r):.2f}；段落長度中位數 '
              f'{np.median([o["sec"] for o in L if o["gloss"] == g]):.2f}）門檻 {need} → {"達到" if np.median(r) >= need else "未達到"}')
    print('\n== 遠距離：round 8~10 掌長中位數要比 round 1~7 小')
    for name, S in [('全部 7 種', L), ('單手（不含 prayer）', [o for o in L if o['gloss'] != 'prayer'])]:
        a = np.nanmedian([o['palm'] for o in S if o['rep'] <= 7]); b = np.nanmedian([o['palm'] for o in S if o['rep'] >= 8])
        print(f'  {name}：round 1~7 {a:.1f} → round 8~10 {b:.1f} 像素（{(b/a-1)*100:+.0f}%）→ {"較小" if b < a else "看不出來"}')
    for g in G:
        a = np.nanmedian([o['palm'] for o in L if o['gloss'] == g and o['rep'] <= 7]); b = np.nanmedian([o['palm'] for o in L if o['gloss'] == g and o['rep'] >= 8])
        print(f'    {g:6s} {a:6.1f} → {b:6.1f}（{(b/a-1)*100:+.0f}%）')
    print('\n== 合掌追加檢查：手出現的幀中，兩隻手都偵測到的比例（每段中位數 < 50% → 合掌多半只抓到一隻手）')
    P = sorted([o for o in L if o['gloss'] == 'prayer'], key=lambda o: o['rep'])
    ratio = []
    for o in P:
        any_ = round(o['det'] * o['T']); x = o['both'] / any_ if any_ else 0.0; ratio.append(x)
        print(f'  r{o["rep"]:2d} 兩手 {o["both"]:3d} / 有手 {any_:3d} 幀 = {x:.0%}')
    print(f'  中位數 {np.median(ratio):.0%} →', '合掌多半只抓到一隻手' if np.median(ratio) < 0.5 else '未達「多半只抓到一隻手」')

if '--g1l' in sys.argv:
    g1l(); sys.exit()

g1, g1b, idle = check('G1'), check('G1b'), check('G1idle')
for o in idle: pass
print('\n== 條件核對（單手手勢 = prayer 以外；掌長 = 每段偵測到的手的掌長中位數，像素）')
def summ(name, segs):
    p = [o['palm'] for o in segs]; s = [side(o) for o in segs]
    print(f'  {name:28s} 段數 {len(segs):3d}  掌長中位數 {np.median(p):6.1f}  範圍 {min(p):6.1f}～{max(p):6.1f}  slot0 {s.count(0):2d} / slot1 {s.count(1):2d}')
one = lambda L: [o for o in L if o['gloss'] != 'prayer']
summ('G1 全部（平常）', one(g1))
summ('G1b round 1~4（應遠距離）', [o for o in one(g1b) if o['rep'] <= 4])
summ('G1b round 5~8（應換手）', [o for o in one(g1b) if o['rep'] >= 5])
print('\n  G1b 每輪（單手）：')
for k in range(1, 9):
    L = [o for o in one(g1b) if o['rep'] == k]
    print(f'    round {k}: 掌長中位數 {np.median([o["palm"] for o in L]):6.1f}  slot0 {sum(side(o)==0 for o in L)} / slot1 {sum(side(o)==1 for o in L)}  兩手同框幀 {sum(o["both"] for o in L)}')
print('\n  G1b 逐段（單手）：')
for o in sorted(one(g1b), key=lambda o: (o['rep'], o['gloss'])):
    print(f'    r{o["rep"]} {o["gloss"]:6s} 掌長 {o["palm"]:6.1f} slot0幀 {o["n0"]:3d} slot1幀 {o["n1"]:3d} 偵測率 {o["det"]:.2f}')
print('\n  prayer（雙手）：')
for o in sorted([o for o in g1b if o['gloss']=='prayer'], key=lambda o:o['rep']):
    print(f'    r{o["rep"]} 掌長 {o["palm"]:6.1f} 兩手同框幀 {o["both"]}')
print('\n  每手勢 G1 vs G1b r1~4 掌長中位數：')
for g in ['one','two','three','thumb','wave','prayer','fist']:
    a = np.median([o['palm'] for o in g1 if o['gloss']==g]); b = np.median([o['palm'] for o in g1b if o['gloss']==g and o['rep']<=4])
    print(f'    {g:6s} {a:6.1f} → {b:6.1f}  ({(b/a-1)*100:+.0f}%)')
print('\n  G1idle 逐段：')
for o in sorted(idle, key=lambda o:o['rep']):
    print(f'    idle {o["rep"]:2d} {o["time"]} {o["sec"]:.1f}s 偵測率 {o["det"]:.2f}')

print('\n== 換手交叉核對（pose 手腕 15／16、手相對兩肩中點的 x）')
def arm(sess, f):
    d = np.load(R/f'webcam_laptop/chuyi/session{sess}/{f}.npz'); P = d['pose']; hs = d['hands']
    det = ~np.isnan(hs[:, :, 0, 0]).all(1)
    ok = det & ~np.isnan(P[:, 15, 1]) & ~np.isnan(P[:, 16, 1])
    if ok.sum() == 0: return np.nan, np.nan
    up15 = np.mean(P[ok, 15, 1] < P[ok, 16, 1])          # pose 15 手腕比 16 高的幀比例
    mid = (P[ok, 11, 0] + P[ok, 12, 0]) / 2
    hx = np.nanmean(hs[ok, :, 0, 0], axis=1)              # 偵測到的手的手腕 x
    return up15, float(np.nanmedian(hx - mid))
for sess, sel in [('G1', lambda r: True), ('G1b', lambda r: int(r['rep']) <= 4), ('G1b', lambda r: int(r['rep']) >= 5)]:
    rows = {r['file']: r for r in csv.DictReader(open(R/f'webcam/chuyi/session{sess}/log.csv'))}
    v = [(f, *arm(sess, f)) for f, r in rows.items() if sel(r) and r['gloss'] != 'prayer']
    u = np.array([x[1] for x in v]); dx = np.array([x[2] for x in v])
    print(f'{sess} {"r1~4" if sess=="G1b" and int(rows[v[0][0]]["rep"])<=4 else ("r5~8" if sess=="G1b" else "全部")}: 段數 {len(v)}；'
          f'pose 手腕15較高的段（>50%幀）{int((u>0.5).sum())}，16 較高 {int((u<=0.5).sum())}；手相對兩肩中點 x 中位數 {np.median(dx):+.3f}（>0 的段 {int((dx>0).sum())}）')
