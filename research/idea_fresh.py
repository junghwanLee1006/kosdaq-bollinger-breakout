"""weak_screen.py에서 통과한 나머지 두 가지를 계좌로 본다.
  1) 보유 종목의 점수를 5일 평균만 본다. 오늘 점수가 5일 평균보다 많이 높은 종목은 점수가 같아도 20거래일에 0.5%(코스피 0.3%) 더 벌었다. -> 둘 중 높은 쪽, 또는 둘의 평균을 쓴다
  2) 주가가 높은 신호(그해 상위 20%)는 1.9%(코스피 0.9%) 덜 벌었다. -> 얼마 이상은 사지 않는다
  (비교) 교체 점수 차이를 키워 매매를 줄이면: 한 해 83번 매매에 비용이 연 4~5%p 든다
채택 기준은 idea_weak.py와 같다. 실행: python compare.py idea_fresh all | python compare.py idea_fresh
결과(2026-12-30): 1)은 +0.2/+0.1/+1.4%p로 기준 미달. 2)는 idea_price.py에서 더 본 뒤 탈락. 교체 차이는 20점이 여전히 알맞다(10점과 30점 모두 나빠지는 기간이 있다)."""
from functools import partial

import numpy as np

from build_cache import CACHE

_R = {}
def today(D, t, j):
    if "R" not in _R: _R["R"] = np.load(next(CACHE.glob("compare_base*_0.npy")), mmap_mode="r")
    x = _R["R"][t, j]; return x if x == x else .5


def high(D, t, j, p, h): return max(h, today(D, t, j))
def half(D, t, j, p, h): return (h + today(D, t, j)) / 2
def low(D, t, j, p, h): return min(h, today(D, t, j))
def cheap(x, D, t, j, r): return D.rawclose[t, j] <= x


IDEAS = {"둘 중 높은 점수": dict(mark=high), "둘의 평균": dict(mark=half), "거꾸로(낮은 점수)": dict(mark=low), "점수 하루치": dict(smooth=1), "점수 3일": dict(smooth=3)} | {f"주가 {x // 10000}만원 이하": dict(keep=partial(cheap, x)) for x in (20000, 30000, 50000)} | {f"교체 차이 {x}점": dict(swap=x / 100) for x in (10, 25, 30, 40)}
