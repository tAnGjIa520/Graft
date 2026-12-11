"""Pinned upstream RLPR rule scorer, isolated process for bounded grading time."""
import json,sys,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'deps/rlpr-score'))
from prime_math_train import compute_score
x=json.load(sys.stdin)
tags=re.findall(r'<answer>(.*?)</answer>',x['answer'],re.S)
exact=bool(tags and x['reference'].strip() and tags[-1].strip()==x['reference'].strip())
if exact:correct,extracted=True,tags[-1].strip()
else:correct,extracted=compute_score(x['answer'],x['reference'])
print(json.dumps({'correct':bool(correct),'extracted':extracted,'scorer':'exact-final-answer-or-official-rlpr-prime-math-train'}))
