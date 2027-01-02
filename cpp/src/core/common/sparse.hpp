// SPDX-License-Identifier: CECILL-2.1 OR AGPL-3.0-or-later
#pragma once
#include <cstddef>
#include <vector>

namespace n4m::core::sparse {
using std::size_t;
using Indices = std::vector<size_t>;
using Vector = std::vector<double>;

// Elimination order by approximate minimum degree on a quotient graph
// (Amestoy, Davis and Duff 1996). Symmetric neighbour lists, no diagonal.
Indices minimum_degree(std::vector<Indices> near);

// Supernodal Cholesky factor of a symmetric positive definite matrix given by
// entries of its lower triangle, and the entries of its inverse at the same
// places (Takahashi et al. 1973). Repeated entries add. Bad input throws
// N4M_ERR_INVALID_ARGUMENT, a failed allocation std::bad_alloc.
class Factor {
public:
    // The `last` rows stay at the end, in their order, and form a full block.
    void analyse(size_t n, const Indices& rows, const Indices& columns, size_t last = 0);
    // False when a pivot is not positive. `values` follow the analysed entries.
    bool factor(const Vector& values);
    // Least share of a diagonal entry that the elimination left in its pivot.
    double remains() const {
        return remains_;
    }
    // Entries of the inverse, in the order of the analysed entries.
    Vector inverse() const;
    // Entries of the inverse at every place of the factor, and one of them by
    // its row and column, null when it was not stored.
    Vector selected() const;
    const double* find(const Vector& selected, size_t i, size_t j) const;
    // B <- A^-1 B, n by q, contiguous rows.
    void solve(double* b, size_t q) const;
    // L^-1 b for a sparse b, in the order of elimination. `work` holds n zeros
    // and is zero again at the end. The dot product of two results is b'A^-1 c.
    struct Entry {
        size_t index;
        double value;
    };
    std::vector<Entry> half(const std::vector<Entry>& b, Vector& work) const;
    // Square roots of the pivots in the order of elimination.
    Vector pivots() const;
    // Lower triangle of the trailing block of the factor, q by q.
    Vector tail(size_t q) const;
    size_t size() const {
        return n;
    }
    // Doubles in the factor and at most in use by factor() and inverse().
    size_t stored() const {
        return stored_;
    }
    size_t workspace() const {
        return workspace_;
    }
    template<class IO, class Self>
    static void transfer(IO& io, Self& f) {
        io(f.n, f.order, f.first, f.offset, f.row_start, f.rows, f.values);
    }
    // After a transfer from a file. False when the state is inconsistent.
    bool restore();

private:
    struct Node {
        size_t first, width, height;  // columns, and rows including them
        const size_t* rows;
        const double* block;  // height by width, row-major
    };
    Node node(size_t s) const;
    void link();
    size_t n = 0, stored_ = 0, workspace_ = 0;
    double remains_ = 1;
    Indices order, position;           // elimination order and its inverse
    Indices first, offset, row_start;  // per supernode, one more at the end
    Indices rows;                      // rows of each supernode, its columns first
    Indices owner, parent, relative;   // supernode of a column, parent, place in the parent
    Indices place;                     // of each analysed entry in the values
    Vector values;
};
}  // namespace n4m::core::sparse
