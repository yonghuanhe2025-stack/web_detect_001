from __future__ import annotations
from collections import deque
from typing import Dict, Deque, List

class StreamAssembler:
    def __init__(self, ap_list: List[str], window_n: int=10, missing_rssi: int=-100):
        self.ap_list = list(ap_list)
        self.window_n = int(window_n)
        self.missing = int(missing_rssi)
        self.buffers: Dict[str, Deque[int]] = {ap: deque(maxlen=self.window_n) for ap in self.ap_list}

    def push_snapshot(self, rssi_map: Dict[str, int]):
        # push one scan snapshot; if missing, push missing value to keep alignment
        for ap in self.ap_list:
            v = rssi_map.get(ap, self.missing)
            try:
                v = int(v)
            except:
                v = self.missing
            self.buffers[ap].append(v)

    def ready(self) -> bool:
        return all(len(d) >= self.window_n for d in self.buffers.values())

    def window_map(self) -> Dict[str, List[int]]:
        return {ap: list(d) for ap, d in self.buffers.items()}
