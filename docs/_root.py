"""docs의 코드가 맨 위 폴더의 코드를 부르고, 맨 위 폴더를 기준으로 파일을 읽고 쓰게 한다."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT)); os.chdir(ROOT)
