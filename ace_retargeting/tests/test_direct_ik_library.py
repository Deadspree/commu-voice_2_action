import numpy as np
import pytest
from ace_retargeting.direct_ik_library import KINDS, select_windows, window_scores


def test_activity_distinguishes_moving_left_from_static_right():
    t=np.arange(301)/30
    left=np.stack([np.sin(t),np.cos(t),np.zeros_like(t)],-1)
    targets=dict(left=left,right=np.zeros_like(left),head=np.tile([0,0,1.],(301,1)),torso=np.tile(np.eye(3).reshape(1,9),(301,1)))
    scores=window_scores(targets,0)
    assert scores['leftActivity']>.9
    assert scores['rightActivity']==0
    assert scores['left']>0 and scores['right']<0
    assert scores['both']==0 and scores['head']==0 and scores['torso']==0


def test_selection_excludes_existing_and_selected_sections():
    candidates=[]
    for start in range(0,101,5):
        candidates.append(dict(source='subject',startSeconds=start,scores={metric:100-start for _,metric,_ in KINDS}))
    selected=select_windows(candidates,[('subject',0,10)])
    assert len(selected)==6
    assert [s['label'] for s in selected]==[label for label,_,_ in KINDS]
    starts=[s['startSeconds'] for s in selected]
    assert min(starts)>=10
    assert all(abs(a-b)>=10 for i,a in enumerate(starts) for b in starts[i+1:])


def test_selection_reports_insufficient_source_material():
    with pytest.raises(ValueError,match='Not enough'):
        select_windows([],[])
