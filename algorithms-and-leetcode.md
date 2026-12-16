# Algorithms and LeetCode (Python, C++)

## Coding Interview Process

1. communication (clarify problems, data type/range, constraints)
2. explain solution and thoughts during writing codes
3. ask questions

## Real Problems

### find local maxima with a decreasing window.

**Question.** Given integer array `rawData` and integer `localArea`, return the sorted 0-based indices `i` for which values decrease **strictly** as one moves away from `rawData[i]` up to `localArea` positions to the left and right. At an array boundary, use the available positions only.

**Answer.** Precompute the consecutive decreasing-run length in each direction. An index qualifies if both runs cover the required number of available neighbors. O(n) time and O(n) space.

```python
def solution(rawData, localArea):
    n = len(rawData)
    if n == 0:
        return []

    left = [0] * n
    right = [0] * n

    # Number of strictly decreasing steps while moving left from i.
    for i in range(1, n):
        if rawData[i] > rawData[i - 1]:
            left[i] = left[i - 1] + 1

    # Number of strictly decreasing steps while moving right from i.
    for i in range(n - 2, -1, -1):
        if rawData[i] > rawData[i + 1]:
            right[i] = right[i + 1] + 1

    answer = []
    for i in range(n):
        required_left = min(localArea, i)
        required_right = min(localArea, n - 1 - i)
        if left[i] >= required_left and right[i] >= required_right:
            answer.append(i)
    return answer


if __name__ == "__main__":
    print(solution([2, 10, 6, 3, 1, 2, 4, 6, 9, 5, 2], 2))
    # [1, 8]
```

**Edge cases.** Equal adjacent values break strict decrease. At index 0 or `n−1`, the missing side is vacuously satisfied, so an endpoint may qualify if its existing side decreases. If `localArea == 0`, every index qualifies.

### add parentheses to minimize an arithmetic expression.

**Question.** Given a string such as `"112+422"` consisting of two positive integers with no zero digits, insert exactly one pair of parentheses. The `+` must be inside, with at least one digit of each operand inside. Adjacent numeric factors multiply. Return the smallest possible integer value.

**Answer.** Enumerate where the opening parenthesis falls in the left operand and where the closing parenthesis falls in the right operand. Any prefix/suffix outside parentheses is a multiplicative factor; absent factors count as 1. Precompute the numeric values of all relevant substrings, then evaluate O(L×R) candidate expressions; overall O(n²) time for a length-n string (under the usual arithmetic-operation model).

```python
def solution(expr):
    left, right = expr.split("+")
    best = float("inf")

    left_outside = [int(left[:i]) if i else 1 for i in range(len(left))]
    left_inside = [int(left[i:]) for i in range(len(left))]
    right_inside = [int(right[:j]) for j in range(1, len(right) + 1)]
    right_outside = [
        int(right[j:]) if j < len(right) else 1
        for j in range(1, len(right) + 1)
    ]

    for i in range(len(left)):
        for j in range(len(right)):
            value = (
                left_outside[i] *
                (left_inside[i] + right_inside[j]) *
                right_outside[j]
            )
            best = min(best, value)

    return int(best)


if __name__ == "__main__":
    assert solution("112+422") == 108
    assert solution("55+55") == 110
    print(solution("112+422"), solution("55+55"))
```

**Correct minimal placement for `112+422`:** `1(12+42)2 = 108`. The assertion is for that placement. The screenshot also gives `"55+55" → 110` via `(55+55)`.

### find the N largest files under a root directory.

**Question.** Given a `Storage` object, a root directory and an integer `N`, return the full paths of the `N` largest files anywhere under the root.

- `storage.list(path)` returns the full paths of the directory's immediate children. If the API returns names, join each name to its parent first.
- `storage.size(path)` returns `-1` for a directory and a nonnegative byte count for a file. Assume a directory tree with no cycles.

**Output.** Return paths by decreasing size, breaking ties by descending path order. Return an empty list for `N <= 0` and all files if fewer than `N` exist.

**Example.** Suppose `/data` contains `a.txt` (4 bytes), `b.txt` (9 bytes) and a directory `logs` containing `c.txt` (7 bytes). For `N = 2`, return `["/data/b.txt", "/data/logs/c.txt"]`.

**Answer.** Traverse the tree with an explicit DFS stack. Keep a min-heap of at most `N` pairs `(size, path)`. When a new file brings the count to `N + 1`, discard the smallest pair. This preserves the best `N` files seen so far. Pop the remaining pairs and reverse the result to put the largest first.

```python
from heapq import heappop, heappush


def largest_files(storage, root, n):
    if n <= 0:
        return []

    stack = [root]
    heap = []
    while stack:
        path = stack.pop()
        size = storage.size(path)
        if size == -1:
            stack.extend(storage.list(path))
        else:
            heappush(heap, (size, path))
            if len(heap) > n:
                heappop(heap)

    paths = [heappop(heap)[1] for _ in range(len(heap))]
    paths.reverse()
    return paths
```

```cpp
#include <algorithm>
#include <functional>
#include <queue>
#include <string>
#include <utility>
#include <vector>
using namespace std;

template <class Storage>
vector<string> largestFiles(Storage& storage, const string& root, int n) {
    if (n <= 0) return {};

    using File = pair<long long, string>;
    priority_queue<File, vector<File>, greater<File>> heap;
    vector<string> stack{root};
    while (!stack.empty()) {
        string path = std::move(stack.back());
        stack.pop_back();
        long long size = storage.size(path);
        if (size == -1) {
            for (const auto& child : storage.list(path))
                stack.push_back(child);
        } else {
            heap.emplace(size, std::move(path));
            if (heap.size() > static_cast<size_t>(n)) heap.pop();
        }
    }

    vector<string> paths;
    while (!heap.empty()) {
        paths.push_back(heap.top().second);
        heap.pop();
    }
    reverse(paths.begin(), paths.end());
    return paths;
}
```

**Complexity.** Let `D` be the directory count, `F` the file count and `K = min(N, F)` for positive `N`. Counting each path operation as O(1), the time is O(D + F log(K + 1)), including ordered output. There are `D` list calls and `D + F` size calls. Auxiliary space is O(K + W), where `W` is the peak number of paths in the stack and current listing. A single wide directory can make `W` linear in the number of entries.

### maximize the subarray sum with equal endpoints.

**Question.** Given an integer array `nums`, return 0-based indices `(i, j)` with `i <= j` and `nums[i] == nums[j]` that maximize the **inclusive** sum from `i` through `j`. Negative values are allowed. On a tie, choose the smallest `i`, then the smallest `j`. Return `(-1, -1)` for empty input.

**Example.** For `[4, -10, 4, 3, 4]`, return `(2, 4)` with sum `11`. Starting at the first `4` gives only `5`. For `[-8, -2, -5]`, return `(1, 1)` with sum `-2`.

**Answer.** Let `P[t]` be the sum of the first `t` elements, with `P[0] = 0`. For a fixed right endpoint `j`, the sum is `P[j + 1] - P[i]`. Among all matching starts `i <= j`, choose the one with the **smallest prefix sum** `P[i]`. In the example, `P[2] = -6` beats `P[0] = 0`, so the best sum ending at index 4 is `5 - (-6) = 11`.

Store `value -> (minimum prefix, start index)` in a hash map. A larger prefix for the same value can never win at a future right endpoint. Update the map with `P[j]` **before** evaluating the candidate so that `i == j` is eligible. Keep the earlier index when prefixes tie.

```python
def max_equal_ends(nums):
    starts = {}
    prefix = 0
    best = float("-inf")
    answer = (-1, -1)

    for j, x in enumerate(nums):
        if x not in starts or prefix < starts[x][0]:
            starts[x] = (prefix, j)
        before, i = starts[x]
        prefix += x
        total = prefix - before
        if total > best or (total == best and (i, j) < answer):
            best, answer = total, (i, j)
    return answer


assert max_equal_ends([4, -10, 4, 3, 4]) == (2, 4)
assert max_equal_ends([-8, -2, -5]) == (1, 1)
assert max_equal_ends([0, 0]) == (0, 0)
assert max_equal_ends([]) == (-1, -1)
```

```cpp
#include <climits>
#include <unordered_map>
#include <utility>
#include <vector>
using namespace std;

struct EqualEnds {
    unordered_map<int, pair<long long, long long>> starts;
    long long prefix = 0, j = 0, best = LLONG_MIN;
    pair<long long, long long> answer{-1, -1};

    void add(int x) {
        auto [it, inserted] = starts.try_emplace(x, prefix, j);
        auto& [before, i] = it->second;
        if (!inserted && prefix < before) {
            before = prefix;
            i = j;
        }
        prefix += x;
        long long total = prefix - before;
        auto candidate = make_pair(i, j);
        if (total > best || (total == best && candidate < answer)) {
            best = total;
            answer = candidate;
        }
        ++j;
    }
};

pair<long long, long long> maxEqualEnds(const vector<int>& nums) {
    EqualEnds state;
    for (int x : nums) state.add(x);
    return state.answer;
}
```

**Complexity.** For `n` elements and `u` distinct values, one pass takes O(n) expected time and O(u) auxiliary space, up to O(n). The C++17 code assumes indices, prefix sums and interval sums fit in signed 64-bit integers.

#### Follow-up 1. What if the array does not fit in memory?

Read at most `B` elements at a time from the source. Carry the global index, running prefix, map, best sum and answer across blocks. For example, with blocks `[4, -10, 4]` and `[3, 4]`, resetting the map would lose the winning start at index 2.

- **Python.** Pass a lazy iterator to `max_equal_ends(x for block in blocks for x in block)`.
- **C++.** Create one `EqualEnds state` before reading. For every block, run `for (int x : block) state.add(x);`. Return `state.answer` after the last block.

This takes O(n) expected time and O(B + u) memory. Reducing the block size only shrinks the input buffer. The map can still grow to `n` entries.

**If the map also exceeds RAM**, emit `(value, index, prefix_before)` records to disk and externally sort by `(value, index)`. Scan each value group in index order, keeping only its minimum prefix and index. For each record, update that minimum first, then score `prefix_before + value - minimum`. Keep the global winner across groups. External merge sort takes O(n log n) comparisons and O(n) disk space, with a fixed RAM budget for buffers.

#### Follow-up 2. How can we use O(1) auxiliary space?

Fix each start `i` and extend `j` from `i` to the end. Add every element to the running sum, but score an interval only when the endpoints match. The loops visit pairs in lexicographic order, so a strict improvement keeps the required tie order.

```python
def max_equal_ends_brute(nums):
    best = float("-inf")
    answer = (-1, -1)
    for i in range(len(nums)):
        total = 0
        for j in range(i, len(nums)):
            total += nums[j]
            if nums[i] == nums[j] and total > best:
                best, answer = total, (i, j)
    return answer
```

```cpp
#include <climits>
#include <utility>
#include <vector>
using namespace std;

pair<long long, long long> maxEqualEndsBrute(const vector<int>& nums) {
    long long best = LLONG_MIN;
    pair<long long, long long> answer{-1, -1};
    const long long n = nums.size();
    for (long long i = 0; i < n; ++i) {
        long long total = 0;
        for (long long j = i; j < n; ++j) {
            total += nums[j];
            if (nums[i] == nums[j] && total > best) {
                best = total;
                answer = {i, j};
            }
        }
    }
    return answer;
}
```

#### Follow-up 3. How do the two approaches compare?

| Approach | Time | Auxiliary space | Input access |
| --- | --- | --- | --- |
| Brute force with a running sum | O(n²) | O(1) | Revisit each suffix |
| Prefix sum + hash map | Expected O(n) | O(u), worst case O(n) | One sequential pass |

Brute force performs `n(n + 1) / 2` additions even when every value is distinct. It works well as a reference for small tests or when memory is tight and the input can be reread. For large inputs, the map avoids repeated scans. If values come from a fixed small domain, the map stays bounded even as `n` grows, giving constant space with respect to `n`.

## High Frequency Problem Type

- Recursion and Backtracking

- Trees

- Binary Search Trees

- Graphs

- Breadth-First Search

- Depth-First Search

- Heap and Priority Queue

## Should Know but usually not appear independently

- Two Pointers

- Binary Search

- Sorting

- Sliding Window

- Stack and Monotonic Stack

- Queue and Deque

- Linked List

- Arrays and Strings

- Hash Maps and Hash Sets

## Rare

- Topological Sort (heard Google like this, but I did not meet, usually hard)

- Dynamic Programming

- Bit Manipulation

- Greedy Algorithms

## After Finishing Coding

- Dry Run (Common Edge Cases)

- Time and Space Complexity

- Practice Problem Tracker
