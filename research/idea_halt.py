"""닷새 규칙에서 거래정지 때문에 점수가 없는 날을 세지 않으면 어떤지 본다.
점수는 거래가 말랐을 때뿐 아니라 최근 20거래일 안에 거래정지가 있어도 없다. 2013년 이후 닷새 규칙으로 판 178건 가운데 7건이 이 경우이고, 가장 크게 번 시지메드텍도 여기에 든다.
기준(미리 정함): 신호를 모두 보는 계좌에서 세 기간 가운데 둘 이상에서 연 0.5%p 넘게 낫고 나빠지는 기간이 없으면 바꾼다. 아니면 단순한 지금 규칙을 둔다.
결과(계좌 60개): -0.1/-0.9/-0.8%p로 나아지지 않아 지금 규칙을 둔다. 시지메드텍의 몫이 크지 않다는 뜻이기도 하다."""
import numpy as np

import final_strategy3 as F


def days(D, why):
    """점수가 없는 날이 며칠째인지. why가 참이면 거래대금이나 주가 때문인 날만 센다."""
    if not hasattr(D, "none_" + str(why)):
        no = F.absent(D) > 0; no = no & ((D.val20 < 3e8) | (D.rawclose < F.FLOOR)) if why else no; n = np.zeros(no.shape, np.int16)
        for t in range(len(n)): n[t] = np.where(no[t], n[t - 1] + 1, 0)
        setattr(D, "none_" + str(why), n)
    return getattr(D, "none_" + str(why))


def every(D, t, j, p): return days(D, False)[t, j] >= 5 and np.isfinite(D.aopen[t, j])
def dried(D, t, j, p): return days(D, True)[t, j] >= 5 and np.isfinite(D.aopen[t, j])


IDEAS = {"닷새(5일로 고정)": dict(dry=5), "닷새(같은 규칙을 따로 짬)": dict(dry=None, leave=every), "거래정지 때문이면 세지 않음": dict(dry=None, leave=dried)}
