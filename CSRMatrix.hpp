#ifndef CSR_MATRIX_HPP
#define CSR_MATRIX_HPP

#include <vector>
#include <exception>

namespace sjtu {

class size_mismatch : public std::exception {
public:
    const char *what() const noexcept override { return "Size mismatch"; }
};

class invalid_index : public std::exception {
public:
    const char *what() const noexcept override { return "Index out of range"; }
};

// CSR Matrix implementation using only std::vector

template <typename T>
class CSRMatrix {
private:
    size_t n_rows{};
    size_t n_cols{};
    std::vector<size_t> indptr_;
    std::vector<size_t> indices_;
    std::vector<T> data_;

    std::pair<bool, size_t> find_in_row(size_t i, size_t j) const {
        size_t l = indptr_[i];
        size_t r = indptr_[i + 1];
        size_t lo = l, hi = r;
        while (lo < hi) {
            size_t mid = lo + (hi - lo) / 2;
            if (indices_[mid] < j) lo = mid + 1; else hi = mid;
        }
        if (lo < r && indices_[lo] == j) return {true, lo};
        return {false, lo};
    }

public:
    CSRMatrix &operator=(const CSRMatrix &other) = delete;
    CSRMatrix &operator=(CSRMatrix &&other) = delete;

    // Empty matrix
    CSRMatrix(size_t n, size_t m) : n_rows(n), n_cols(m), indptr_(n + 1, 0) {}

    // From CSR components
    CSRMatrix(size_t n, size_t m, size_t count,
              const std::vector<size_t> &indptr,
              const std::vector<size_t> &indices,
              const std::vector<T> &data)
        : n_rows(n), n_cols(m), indptr_(indptr), indices_(indices), data_(data) {
        if (indptr_.size() != n_rows + 1) throw size_mismatch();
        if (indices_.size() != count || data_.size() != count) throw size_mismatch();
        if (indptr_.empty() || indptr_.back() != count) throw size_mismatch();
        for (size_t i = 0; i + 1 < indptr_.size(); ++i) {
            if (indptr_[i] > indptr_[i + 1]) throw size_mismatch();
        }
        for (size_t p = 0; p < indices_.size(); ++p) {
            if (indices_[p] >= n_cols) throw invalid_index();
        }
    }

    // From dense matrix
    CSRMatrix(size_t n, size_t m, const std::vector<std::vector<T>> &mat)
        : n_rows(n), n_cols(m), indptr_(n + 1, 0) {
        indices_.clear();
        data_.clear();
        size_t nnz = 0;
        for (size_t i = 0; i < n_rows; ++i) {
            indptr_[i] = nnz;
            const auto &row = mat[i];
            for (size_t j = 0; j < n_cols; ++j) {
                T v = row[j];
                if (!(v == T())) {
                    indices_.push_back(j);
                    data_.push_back(v);
                    ++nnz;
                }
            }
        }
        indptr_[n_rows] = nnz;
    }

    ~CSRMatrix() = default;

    size_t getRowSize() const { return n_rows; }
    size_t getColSize() const { return n_cols; }
    size_t getNonZeroCount() const { return data_.size(); }

    T get(size_t i, size_t j) const {
        if (i >= n_rows || j >= n_cols) throw invalid_index();
        auto pr = find_in_row(i, j);
        if (pr.first) return data_[pr.second];
        return T();
    }

    void set(size_t i, size_t j, const T &value) {
        if (i >= n_rows || j >= n_cols) throw invalid_index();
        auto pr = find_in_row(i, j);
        if (pr.first) { data_[pr.second] = value; return; }
        indices_.insert(indices_.begin() + pr.second, j);
        data_.insert(data_.begin() + pr.second, value);
        for (size_t r = i + 1; r < indptr_.size(); ++r) ++indptr_[r];
    }

    const std::vector<size_t> &getIndptr() const { return indptr_; }
    const std::vector<size_t> &getIndices() const { return indices_; }
    const std::vector<T> &getData() const { return data_; }

    std::vector<std::vector<T>> getMatrix() const {
        std::vector<std::vector<T>> mat(n_rows, std::vector<T>(n_cols, T()));
        for (size_t i = 0; i < n_rows; ++i) {
            for (size_t p = indptr_[i]; p < indptr_[i + 1]; ++p) {
                mat[i][indices_[p]] = data_[p];
            }
        }
        return mat;
    }

    std::vector<T> operator*(const std::vector<T> &vec) const {
        if (vec.size() != n_cols) throw size_mismatch();
        std::vector<T> res(n_rows, T());
        for (size_t i = 0; i < n_rows; ++i) {
            T acc = T();
            for (size_t p = indptr_[i]; p < indptr_[i + 1]; ++p) {
                acc = acc + data_[p] * vec[indices_[p]];
            }
            res[i] = acc;
        }
        return res;
    }

    CSRMatrix getRowSlice(size_t l, size_t r) const {
        if (l > r || r > n_rows) throw invalid_index();
        CSRMatrix sub(r - l, n_cols);
        size_t nnz = 0;
        sub.indptr_[0] = 0;
        for (size_t i = l, si = 0; i < r; ++i, ++si) {
            for (size_t p = indptr_[i]; p < indptr_[i + 1]; ++p) {
                sub.indices_.push_back(indices_[p]);
                sub.data_.push_back(data_[p]);
                ++nnz;
            }
            sub.indptr_[si + 1] = nnz;
        }
        return sub;
    }
};

} // namespace sjtu

#endif // CSR_MATRIX_HPP
