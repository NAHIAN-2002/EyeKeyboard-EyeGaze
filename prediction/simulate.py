"""Simulated typing: how many selections are needed with suggestions? (Also used for evaluation later.)"""
from config import UIConfig
from ui.state import KeyboardState


def simulate_typing(suggester, sentences, learn=True, now=None):
    """Type each sentence with the greedy 'use a suggestion whenever it helps' strategy.

    Returns {'keystrokes', 'chars', 'saved_ratio'} where a keystroke is one key press or suggestion pick.
    """
    ui = UIConfig()
    keys = chars = 0
    for target in sentences:
        state = KeyboardState(suggester, ui)
        goal = target.strip()
        chars += len(goal)
        for _ in range(len(goal) + 5):
            cur = state.text.rstrip()
            if cur.lower() == goal.lower() or not goal.lower().startswith(cur.lower()):
                break
            pick = None
            for i in range(len(state.suggestions)):
                new = state._accept_text(i).rstrip()
                if len(new) > len(cur) and goal.lower().startswith(new.lower()):
                    pick = i
                    break
            keys += 1
            if pick is not None:
                state.accept_suggestion(pick)
                continue
            i = len(cur)
            if i < len(goal) and goal[i] == " " and state.text.endswith(" "):
                i += 1
            ch = goal[i]
            state.space() if ch == " " else state.type_char(ch.lower())
        if learn:
            suggester.learn(goal, now=now)
    return {"keystrokes": keys, "chars": chars, "saved_ratio": 1 - keys / max(chars, 1)}
