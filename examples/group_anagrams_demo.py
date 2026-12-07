"""Example comparing counting vs sorting Group Anagrams using bigometer."""

from collections import defaultdict
from typing import List

import bigometer
from bigometer import format_comparison


class SolutionCount:
    def groupAnagrams(self, strs: List[str]) -> List[List[str]]:
        res = defaultdict(list)
        for s in strs:
            count = [0] * 26
            for c in s:
                count[ord(c) - ord("a")] += 1
            res[tuple(count)].append(s)
        return list(res.values())


class SolutionSorted:
    def groupAnagrams(self, strs: List[str]) -> List[List[str]]:
        res = defaultdict(list)
        for s in strs:
            res["".join(sorted(s))].append(s)
        return list(res.values())


if __name__ == "__main__":
    reports = bigometer.compare(
        [SolutionCount().groupAnagrams, SolutionSorted().groupAnagrams],
        generator=bigometer.generators.word_list,
        sizes=[100, 500, 1000, 2500, 5000],
        repeats=3,
    )
    for r in reports:
        print(r)
        print()
    print(format_comparison(reports))
