#include "bmoe/ngram_draft.h"

#include <algorithm>
#include <cstddef>

namespace bmoe {

int ngram_draft(const std::vector<int32_t> & ctx,
                int32_t last,
                int n_max,
                int min_match,
                int max_match,
                std::vector<int32_t> & out) {
    out.clear();

    if (n_max <= 0) return 0;
    if (min_match < 1) min_match = 1;
    if (max_match < min_match) return 0;

    // The corpus is ctx ++ [last], addressed without materialising it: `last` is the final position
    // and belongs to the pattern, because the token just confirmed is the strongest evidence there
    // is about what comes next.
    const size_t L = ctx.size() + 1;
    const auto at = [&](size_t i) -> int32_t { return i < ctx.size() ? ctx[i] : last; };

    // A match needs min_match tokens ending strictly before the corpus end.
    if (L < (size_t) min_match + 1) return 0;

    const size_t end = L - 1;                    // the pattern's last position
    const size_t j_min = (size_t) min_match - 1; // below this a candidate cannot reach min_match

    int best_m = 0;
    size_t best_j = 0;

    // Scan backwards from the most recent candidate.
    for (size_t j = end - 1;; --j) {
        if (at(j) == at(end)) {
            const int lim = std::min(max_match, (int) (j + 1));
            int m = 1;
            while (m < lim && at(j - m) == at(end - m)) {
                ++m;
            }
            if (m > best_m) {
                best_m = m;
                best_j = j;
                if (best_m == max_match) break;
            }
        }
        if (j == 0) break;
    }

    if (best_m < 1) return 0;

    // High-confidence match (m >= min_match): draft full n_max tokens.
    // Low-confidence match (1 <= m < min_match): draft 2 tokens as a conservative bet.
    const size_t avail = end - best_j;
    const size_t max_allowed = (best_m >= min_match) ? (size_t) n_max : std::min((size_t) 2, (size_t) n_max);
    const size_t n = std::min(max_allowed, avail);
    out.reserve(n);
    for (size_t i = 0; i < n; ++i) {
        out.push_back(at(best_j + 1 + i));
    }
    return (int) n;
}

} // namespace bmoe
