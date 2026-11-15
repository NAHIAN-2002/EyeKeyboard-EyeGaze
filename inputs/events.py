from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class ClickEvent:
    t: float                          # when the click was recognised
    kind: str = "select"              # 'select' | 'next' (step scanning)
    source: str = "switch"            # 'switch' | 'blink'
    t_start: Optional[float] = None   # blink: when the eyes closed (= the moment the user meant)
