import pytest
import ai.caption as mod

CASES = [
    ("cpt_audio_clock", (1,)),
    ("cpt_segment_order", (1,)),
    ("cpt_pause_dedup", (1,)),
    ("cpt_user_lock", (1,)),
    ("cpt_window_evict", (1,)),
    ("cpt_incremental_render", (1,)),
    ("load_caption", (1,)),
    ("build_caption", (1,)),
    ("render_caption", (1,)),
    ("validate_caption", (1,)),
    ("metrics_caption", (1,)),
    ("audit_caption", (1,)),
    ("fallback_caption", (1,)),
    ("determinism_caption", (1,)),
    ("replay_caption", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
