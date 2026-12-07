#include <RcppParallel.h>
// [[Rcpp::depends(RcppArmadillo)]]

#include <limits>
#include <algorithm>
#include <cmath>
#include <RcppArmadillo.h>
#include <array>
#include <string>
#include <vector>
#include <sstream>
#include <numeric>
#include <mutex>
#include <memory>
#include <random>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>

using namespace Rcpp;
using namespace RcppParallel;

namespace {

struct ScratchBuffers {
    double* temp;
    double* u;
    double* F_p2;
    double* F_p1;
    double* childF;
    double* prev_childF;
    double* F_v;
    double* s_full;
    double* max_t;
    // Per-locus power-of-two exponents for the scaled-linear representation
    // (see the scaling note on NNICache::F). exp_base carries the summed
    // input exponents into a renormalisation; exp_extra carries the rare
    // underflow-rescue correction out of form_triple_product. Also used as
    // the scale slots matching the F_p2/F_p1/childF/prev_childF/F_v
    // staging buffers above, which hold linear values and therefore each
    // need an accompanying exponent vector.
    int* exp_base;
    int* exp_extra;
    int* S_p2;
    int* S_p1;
    int* S_childF;
    int* S_prev_childF;
    int* S_F_v;
};

struct ThreadScratchBuffers {
    std::vector<double> temp;
    std::vector<double> u;
    std::vector<double> F_p2;
    std::vector<double> F_p1;
    std::vector<double> childF;
    std::vector<double> prev_childF;
    std::vector<double> F_v;
    std::vector<double> s_full;
    std::vector<double> max_t;
    std::vector<int> exp_base;
    std::vector<int> exp_extra;
    std::vector<int> S_p2;
    std::vector<int> S_p1;
    std::vector<int> S_childF;
    std::vector<int> S_prev_childF;
    std::vector<int> S_F_v;

    void ensure(std::size_t CL, int L) {
        auto ensure_vec = [](std::vector<double>& vec, std::size_t target) {
            if (vec.size() < target) vec.resize(target);
        };
        auto ensure_ivec = [](std::vector<int>& vec, std::size_t target) {
            if (vec.size() < target) vec.resize(target);
        };
        ensure_vec(temp, CL);
        ensure_vec(u, CL);
        ensure_vec(F_p2, CL);
        ensure_vec(F_p1, CL);
        ensure_vec(childF, CL);
        ensure_vec(prev_childF, CL);
        ensure_vec(F_v, CL);
        ensure_vec(s_full, CL);
        ensure_vec(max_t, static_cast<std::size_t>(L));
        const std::size_t Lz = static_cast<std::size_t>(L);
        ensure_ivec(exp_base, Lz);
        ensure_ivec(exp_extra, Lz);
        ensure_ivec(S_p2, Lz);
        ensure_ivec(S_p1, Lz);
        ensure_ivec(S_childF, Lz);
        ensure_ivec(S_prev_childF, Lz);
        ensure_ivec(S_F_v, Lz);
    }

    ScratchBuffers view() {
        return ScratchBuffers{
            temp.data(), u.data(), F_p2.data(), F_p1.data(),
            childF.data(), prev_childF.data(), F_v.data(), s_full.data(), max_t.data(),
            exp_base.data(), exp_extra.data(), S_p2.data(), S_p1.data(),
            S_childF.data(), S_prev_childF.data(), S_F_v.data()
        };
    }
};

inline ThreadScratchBuffers& thread_scratch_buffers() {
    thread_local ThreadScratchBuffers scratch;
    return scratch;
}

inline bool mitodrift_profile_enabled() {
    static bool enabled = []() {
        const char* env = std::getenv("MITODRIFT_PROFILE");
        if (!env) return false;
        if (env[0] == '\0') return false;
        return !(env[0] == '0' && env[1] == '\0');
    }();
    return enabled;
}

struct OptionalTimer {
    std::chrono::steady_clock::time_point start;
    long long* accum;

    explicit OptionalTimer(long long* target) : accum(target) {
        if (accum) start = std::chrono::steady_clock::now();
    }

    ~OptionalTimer() {
        if (!accum) return;
        const auto end = std::chrono::steady_clock::now();
        const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(end - start).count();
        *accum += static_cast<long long>(ns);
    }
};

} // namespace

/////////////////////////////////////// NNI ////////////////////////////////////////

// Inline helper performing the recursive postorder traversal.
// Parameters:
//   node, nTips: as before.
//   e1_ptr and e2_ptr: raw pointers to the parent's and child's arrays.
//   neworder: vector (of length nEdges) that will be filled with the new row ordering (stored 1-indexed).
//   L_ptr, xi_ptr, xj_ptr: auxiliary arrays computed for the internal nodes.
//   iii: current index to fill in neworder (initialized to nEdges-1).
inline void bar_reorderRcpp_inline(int node, int nTips,
    const int* e1_ptr, const int* e2_ptr,
    std::vector<int>& neworder,
    const int* L_ptr, const int* xi_ptr, const int* xj_ptr,
    int &iii) {
    
    int i = node - nTips - 1;
    // Output the current node's block (edges for this internal node) in reverse order.
    for (int j = xj_ptr[i] - 1; j >= 0; j--) {
        neworder[iii--] = L_ptr[xi_ptr[i] + j] + 1; // +1 converts to R's 1-indexing
    }
    // Recursively process each child.
    for (int j = 0; j < xj_ptr[i]; j++) {
        int k = e2_ptr[ L_ptr[xi_ptr[i] + j] ];
        if (k > nTips)
            bar_reorderRcpp_inline(k, nTips, e1_ptr, e2_ptr, neworder, L_ptr, xi_ptr, xj_ptr, iii);
    }
}

// Helper function to reorder the rows of a column-major edge matrix.
// E is a one-dimensional arma::Col<int> where the first nEdges entries are the parent column
// and the next nEdges entries are the child column.
// 'order' is a vector of 1-indexed row numbers in the desired order.
// The function returns a new arma::Col<int> with rows rearranged (still column-major).
arma::Col<int> reorder_rows(const arma::Col<int>& E, const std::vector<int>& order) {
    int nEdges = E.n_elem / 2;
    arma::Col<int> newE(E.n_elem);
    for (int i = 0; i < nEdges; i++) {
        int orig = order[i] - 1; // convert from 1-indexed to 0-indexed row number
        newE[i] = E[orig];             // parent's value (first column)
        newE[nEdges + i] = E[nEdges + orig];  // child's value (second column)
    }
    return newE;
}

// E is a one-dimensional vector representing an edge matrix in column-major order.
// [[Rcpp::export]]
arma::Col<int> reorderRcpp(const arma::Col<int>& E) {
    int nEdges = E.n_elem / 2;
    int nTips = nEdges / 2 + 1;
    int root = nTips + 1;
    
    arma::Col<int> parent = E.rows(0, nEdges - 1);
    arma::Col<int> child = E.rows(nEdges, E.n_elem - 1);
    
    // The maximum parent label tells us the total number of nodes.
    int m_val = parent.max();
    int nnode = m_val - nTips; // number of internal nodes

    // Allocate working arrays.
    std::vector<int> L(nEdges);            // Will store edge indices for each internal node.
    std::vector<int> neworder(nEdges);       // The final reordering (stored as 1-indexed row numbers).
    std::vector<int> pos(nnode, 0);          // Current fill position for each internal node.
    std::vector<int> xi(nnode, 0);           // Starting index for each internal node in L.
    std::vector<int> xj(nnode, 0);           // Count of children per internal node.

    // First pass: count children per internal node using parent's values.
    for (int i = 0; i < nEdges; i++) {
        int idx = parent[i] - nTips - 1;
        xj[idx]++;
    }
    
    // Compute starting positions xi as cumulative sums.
    for (int i = 1; i < nnode; i++) {
        xi[i] = xi[i - 1] + xj[i - 1];
    }
    
    // Fill L: For each edge, assign its row index to the appropriate block.
    for (int i = 0; i < nEdges; i++) {
        int k = parent[i] - nTips - 1;
        int j = pos[k];
        L[xi[k] + j] = i;
        pos[k]++;
    }
    
    // Reset the new order index.
    int iii = nEdges - 1;
    
    // Get raw pointers for fast access.
    const int* e1_ptr = parent.memptr();
    const int* e2_ptr = child.memptr();
    const int* L_ptr   = L.data();
    const int* xi_ptr  = xi.data();
    const int* xj_ptr  = xj.data();
    
    // Run the recursive postorder traversal.
    bar_reorderRcpp_inline(root, nTips, e1_ptr, e2_ptr, neworder, L_ptr, xi_ptr, xj_ptr, iii);
    
    // Use the computed new order to reorder the rows of E.
    arma::Col<int> newE = reorder_rows(E, neworder);
    
    return newE;
}

// [[Rcpp::export]]
std::vector<arma::Col<int>> nnin_cpp(const arma::Col<int>& E, const int n) {

    const int numEdges = E.n_elem / 2;
    const int nTips = numEdges / 2 + 1;
    
    // Create subviews for parent's and child's columns without copying.
    arma::subview_col<int> parent = E.subvec(0, numEdges - 1);
    arma::subview_col<int> child  = E.subvec(numEdges, E.n_elem - 1);
    
    // Find internal edges (child > nTips) using vectorized operations.
    arma::uvec internalEdges = arma::find(child > nTips);
    if (internalEdges.n_elem < (unsigned int)n)
        stop("n is larger than the number of valid internal edges.");
    
    // Select the nth internal edge (0-indexed)
    const int ind = internalEdges(n - 1);
    
    // Retrieve parent's value (p1) and child's value (p2) for the chosen edge.
    const int p1 = parent(ind);
    const int p2 = child(ind);
    
    // Find indices where parent equals p1.
    arma::uvec indices_p1 = arma::find(parent == p1);
    // Choose the index that is not equal to 'ind'
    const int ind1 = (indices_p1(0) == (unsigned int) ind) ? indices_p1(1) : indices_p1(0);
    
    // Find indices where parent equals p2.
    arma::uvec indices_p2 = arma::find(parent == p2);
    const int ind2_0 = indices_p2(0);
    const int ind2_1 = indices_p2(1);
    
    // Retrieve the child values for these swap candidates.
    const int e1_val = child(ind1);
    const int e2_val = child(ind2_0);
    const int e3_val = child(ind2_1);
    
    // Create copies for the two alternative topologies.
    arma::Col<int> E1 = E;  // copy of E
    arma::Col<int> E2 = E;  // another copy
    
    // Topology 1: swap child at ind1 with that at ind2_0.
    E1(numEdges + ind1) = e2_val;
    E1(numEdges + ind2_0) = e1_val;
    
    // Topology 2: swap child at ind1 with that at ind2_1.
    E2(numEdges + ind1) = e3_val;
    E2(numEdges + ind2_1) = e1_val;
    
    // Reorder each topology (e.g., into postorder) using the helper reorderRcpp.    
    std::vector<arma::Col<int>> res(2);
    res[0] = reorderRcpp(E1);
    res[1] = reorderRcpp(E2);
    return res;
}

/////////////////////////////////////// ML Tree Search ////////////////////////////////////////

//' definitions for logSumExp function
// https://github.com/helske/seqHMM/blob/master/src/logSumExp.cpp
#ifdef HAVE_LONG_DOUBLE
#  define LDOUBLE long double
#  define EXPL expl
#else
#  define LDOUBLE double
#  define EXPL exp
#endif

//' logSumExp function for a vector
//'
//' @param x NumericVector
//' @return double logSumExp of x
//' @keywords internal
// [[Rcpp::export]]
double logSumExp(const arma::vec& x) {
    unsigned int maxi = x.index_max();
    LDOUBLE maxv = x(maxi);
    if (!(maxv > -arma::datum::inf)) {
        return -arma::datum::inf;
    }
    LDOUBLE cumsum = 1.0; // Include the max element's contribution (exp(0)=1)
    for (unsigned int i = 0; i < maxi; i++) {
        cumsum += EXPL(x(i) - maxv);
    }
    for (unsigned int i = maxi + 1; i < x.n_elem; i++) {
        cumsum += EXPL(x(i) - maxv);
    }
    return maxv + std::log(cumsum);
}


static inline double logsumexp_array(const double* x, int len) {
	double maxv = -std::numeric_limits<double>::infinity();
	for (int i = 0; i < len; ++i) {
		if (x[i] > maxv) maxv = x[i];
	}
	if (!(maxv > -std::numeric_limits<double>::infinity())) {
		return -std::numeric_limits<double>::infinity();
	}
	double sum = 0.0;
	for (int i = 0; i < len; ++i) {
		sum += std::exp(x[i] - maxv);
	}
	return maxv + std::log(sum);
}

// bp: Belief-propagation function.
// logP is a flattened likelihood matrix (row-major; dimensions: C x n)
// logA is a flattened transition matrix (dimensions: C x C)
// E is a flattened edge list in postorder (each edge: parent, child) stored in column-major order.
// n: number of nodes, C: number of states, m: number of edges, root: index of the root node.
// [[Rcpp::export]]
double score_tree_bp(const arma::Col<int>& E,
                     const std::vector<double>& logP, 
                     const std::vector<double>& logA,
                     const int n, const int C, const int m, const int root) {
    // Allocate memory for messages and temporary state values.
    std::vector<double> log_messages(C * n, 0.0);
    std::vector<double> state_log_values(C);
    std::vector<double> temp(C);
    int idx;

    for (int i = 0; i < m; i++) {
        int par  = E(i);         // parent's value for edge i
        int node = E(m + i);     // child's value for edge i

        // Precompute common expression for each c_child.
        for (int c_child = 0; c_child < C; c_child++) {
            idx = c_child * n + node;
            temp[c_child] = logP[idx] + log_messages[idx];
        }
        
        for (int c = 0; c < C; c++) {
            for (int c_child = 0; c_child < C; c_child++) {
                state_log_values[c_child] = logA[c * C + c_child] + temp[c_child];
            }
            log_messages[c * n + par] += logSumExp(state_log_values);
        }
    }
  
    for (int c = 0; c < C; c++) {
        idx = c * n + root;
        state_log_values[c] = logP[idx] + log_messages[idx];
    }
    return logSumExp(state_log_values);
}

// Core routine for belief propagation with precomputed exp-shifted A and row maxes.
// Messages are stored in node-major layout: msg[node * C + c]
static inline double score_tree_bp2_core(const int* e_ptr, int m, int n, int C, int root,
                                         const double* logP_ptr,
                                         const double* expA_shifted,   // size C*C, row-major
                                         const double* row_maxA,       // size C
                                         double* msg_nm,               // size n*C, node-major
                                         double* temp,                 // size C (scratch)
                                         double* u) {                  // size C (scratch)
	for (int i = 0; i < m; ++i) {
		const int par  = e_ptr[i];
		const int node = e_ptr[m + i];

		// Build temp[c] = logP[c*n + node] + msg_nm[node*C + c], and find its max for stability.
		double max_t = -std::numeric_limits<double>::infinity();
		int offP = node;
		const int base_child = node * C;
		for (int c = 0; c < C; ++c, offP += n) {
			const double v = logP_ptr[offP] + msg_nm[base_child + c];
			temp[c] = v;
			if (v > max_t) max_t = v;
		}
		// u[c] = exp(temp[c] - max_t)  (shared across all rows of A)
		for (int c = 0; c < C; ++c) u[c] = std::exp(temp[c] - max_t);

		// For each parent state c, accumulate log-sum-exp as:
		// row_maxA[c] + max_t + log( dot( expA_shifted_row_c , u ) )
		const int base_par = par * C;
		const double* rowA = expA_shifted;
		for (int c = 0; c < C; ++c, rowA += C) {
			double s = 0.0;
			// dot product between rowA (length C) and u (length C)
			for (int j = 0; j < C; ++j) s += rowA[j] * u[j];
			msg_nm[base_par + c] += row_maxA[c] + max_t + std::log(s);
		}
	}

	// Aggregate at root over states: logsumexp_c( logP[c*n + root] + msg_nm[root*C + c] )
	int offP = root;
	const int base_root = root * C;
	for (int c = 0; c < C; ++c, offP += n) {
		temp[c] = logP_ptr[offP] + msg_nm[base_root + c];
	}
	return logsumexp_array(temp, C);
}

// bp: Belief-propagation function.
// bp2: Belief-propagation function.
// logP_list: List of flattened likelihood matrices (each in row-major order)
// logA: Flattened transition matrix (row-major order)
// Core scorer over L per-locus row-major C x n logP blocks given as raw
// pointers (no copy of the n*C*L data).
double score_tree_bp_ptrs(arma::Col<int> E,
                          const std::vector<const double*>& logP_ptrs,
                          std::size_t logP_len,
                          const std::vector<double>& logA) {
	const int L = static_cast<int>(logP_ptrs.size());
	const int C = static_cast<int>(std::sqrt(logA.size()));
	const int n = static_cast<int>(logP_len / C);
	const int m = static_cast<int>(E.n_elem / 2);

	// 1-indexed (R) -> 0-indexed (C++)
	E -= 1;
	const int root = E(m - 1);
	const int* e_ptr = E.memptr();

	// Precompute exp-shifted rows of A and per-row max once (shared across loci).
	std::vector<double> row_maxA(C);
	std::vector<double> expA_shifted(static_cast<size_t>(C) * C);
	for (int r = 0; r < C; ++r) {
		const double* Arow = logA.data() + static_cast<size_t>(r) * C;
		double mr = Arow[0];
		for (int j = 1; j < C; ++j) if (Arow[j] > mr) mr = Arow[j];
		row_maxA[r] = mr;
		double* out = expA_shifted.data() + static_cast<size_t>(r) * C;
		for (int j = 0; j < C; ++j) out[j] = std::exp(Arow[j] - mr);
	}

	// Reusable buffers
	std::vector<double> msg_nm(static_cast<size_t>(n) * C);
	std::vector<double> temp(C);
	std::vector<double> u(C);

	double logZ = 0.0;
	for (int l = 0; l < L; ++l) {
		std::fill(msg_nm.begin(), msg_nm.end(), 0.0);
		logZ += score_tree_bp2_core(e_ptr, m, n, C, root,
		                            logP_ptrs[static_cast<std::size_t>(l)],
		                            expA_shifted.data(), row_maxA.data(),
		                            msg_nm.data(), temp.data(), u.data());
	}
	return logZ;
}

// std::vector front end, for C++ callers that already hold copied data.
double score_tree_bp_vec(const arma::Col<int>& E,
                         const std::vector< std::vector<double> >& logP_list,
                         const std::vector<double>& logA) {
	if (logP_list.empty()) stop("logP must contain at least one locus");
	std::vector<const double*> ptrs;
	ptrs.reserve(logP_list.size());
	for (const auto& x : logP_list) ptrs.push_back(x.data());
	return score_tree_bp_ptrs(E, ptrs, logP_list[0].size(), logA);
}

// R front end: reads the list elements in place instead of letting Rcpp copy
// the whole n*C*L logP list into a std::vector<std::vector<double>>.
// [[Rcpp::export]]
double score_tree_bp_wrapper2(arma::Col<int> E,
                              const Rcpp::List& logP_list,
                              const std::vector<double>& logA) {
	const R_xlen_t nl = logP_list.size();
	if (nl == 0) stop("logP must contain at least one locus");
	std::vector<Rcpp::NumericVector> keep;
	std::vector<const double*> ptrs;
	ptrs.reserve(static_cast<std::size_t>(nl));
	std::size_t len = 0;
	for (R_xlen_t l = 0; l < nl; ++l) {
		SEXP el = logP_list[l];
		if (TYPEOF(el) != REALSXP) {
			keep.emplace_back(Rcpp::as<Rcpp::NumericVector>(el));
			el = keep.back();
		}
		const std::size_t el_len = static_cast<std::size_t>(Rf_xlength(el));
		if (l == 0) len = el_len;
		else if (el_len != len) stop("All logP elements must have the same length");
		ptrs.push_back(REAL(el));
	}
	return score_tree_bp_ptrs(E, ptrs, len, logA);
}


/* ===========================
 * Message-caching NNI engine
 * ===========================
 *
 * We cache, for every locus ℓ and node v, the length‑C vector F_ℓ[v,·] which is the
 * child→parent contribution added to the parent's message (i.e., the quantity we
 * accumulate into msg_nm[parent,·] inside score_tree_bp2_core). For a parent p with two
 * children a and b, msg_nm[p,·] = F[a,·] + F[b,·]. An NNI around edge (p1→p2) only changes
 * the sets of children of p1 and p2, so we can recompute F at p2, then p1, and then walk
 * upward to the root, updating F along that single path. This yields O(height × C × L)
 * updates per proposal instead of O(n × C × L).
 */

// ---------------------------------------------------------------------------
// Scaled-linear block arithmetic shared by NNIData and NNICache. Blocks are
// C x L, laid out [c][l] -> c*L + l. These are free functions (not NNICache
// members) only so the immutable per-dataset precompute in NNIData runs the
// exact same instructions as the per-tree cache; see NNICache's scaling note.
// ---------------------------------------------------------------------------

// Form temp[c][l] = A_lin[c][l] * B_lin[c][l] * D_lin[c][l] for the three
// scaled-linear inputs, returning in extra_exp[l] any additional
// power-of-two correction needed for that locus.
//
// All three inputs are normalised so max_c is in [0.5,1), so the product
// is at most 1 -- but its max over c can still underflow to zero if the
// three distributions concentrate on nearly disjoint states (the product
// of three values each around 1e-103 or smaller). That is astronomically
// unlikely for this model, whose emission probabilities carry an error/
// contamination floor, but it would be a silent wrong answer rather than a
// crash, so it is detected and handled exactly rather than assumed away:
// the affected locus is recomputed through logs, which cannot underflow.
inline void md_form_triple_product(
    const int C, const int L,
    const double* A_lin, const double* B_lin, const double* D_lin,
    double* temp, int* extra_exp
) {
    for (int c = 0; c < C; ++c) {
        const double* a_ptr = A_lin + static_cast<std::size_t>(c) * L;
        const double* b_ptr = B_lin + static_cast<std::size_t>(c) * L;
        const double* d_ptr = D_lin + static_cast<std::size_t>(c) * L;
        double* t_ptr = temp + static_cast<std::size_t>(c) * L;
        for (int l = 0; l < L; ++l) t_ptr[l] = a_ptr[l] * b_ptr[l] * d_ptr[l];
    }
    for (int l = 0; l < L; ++l) {
        extra_exp[l] = 0;
        double mx = 0.0;
        for (int c = 0; c < C; ++c) {
            const double v = temp[static_cast<std::size_t>(c) * L + l];
            if (v > mx) mx = v;
        }
        if (mx > 0.0) continue;              // ordinary case, nothing to fix
        // Either genuinely all-zero (impossible data at this locus, which
        // must stay zero and become -Inf at the root) or an underflowed
        // product. Distinguish, and rescue only the latter.
        bool any_input_zero_everywhere = true;
        for (int c = 0; c < C && any_input_zero_everywhere; ++c) {
            const std::size_t idx = static_cast<std::size_t>(c) * L + l;
            if (A_lin[idx] > 0.0 && B_lin[idx] > 0.0 && D_lin[idx] > 0.0) {
                any_input_zero_everywhere = false;
            }
        }
        if (any_input_zero_everywhere) continue;   // genuine zero
        const double neg_inf = -std::numeric_limits<double>::infinity();
        double max_lg = neg_inf;
        for (int c = 0; c < C; ++c) {
            const std::size_t idx = static_cast<std::size_t>(c) * L + l;
            const double lg = std::log(A_lin[idx]) + std::log(B_lin[idx]) + std::log(D_lin[idx]);
            temp[idx] = lg;                        // stash the log briefly
            if (lg > max_lg) max_lg = lg;
        }
        const int e = static_cast<int>(std::ceil(max_lg / M_LN2));
        const double shift = e * M_LN2;
        for (int c = 0; c < C; ++c) {
            const std::size_t idx = static_cast<std::size_t>(c) * L + l;
            temp[idx] = std::exp(temp[idx] - shift);
        }
        extra_exp[l] = e;
    }
}

// Renormalise a C x L linear block per locus into [0.5,1) using exact
// power-of-two scaling (frexp/ldexp introduce no rounding), accumulating
// the exponent into outS.
inline void md_normalize_block(
    const int C, const int L,
    const double* in, double* out, int* outS, const int* base_exp
) {
    for (int l = 0; l < L; ++l) {
        double mx = 0.0;
        for (int c = 0; c < C; ++c) {
            const double v = in[static_cast<std::size_t>(c) * L + l];
            if (v > mx) mx = v;
        }
        if (mx > 0.0 && std::isfinite(mx)) {
            int e = 0;
            std::frexp(mx, &e);
            const double inv = std::ldexp(1.0, -e);
            for (int c = 0; c < C; ++c) {
                const std::size_t idx = static_cast<std::size_t>(c) * L + l;
                out[idx] = in[idx] * inv;
            }
            outS[l] = base_exp[l] + e;
        } else {
            for (int c = 0; c < C; ++c) out[static_cast<std::size_t>(c) * L + l] = 0.0;
            outS[l] = 0;
        }
    }
}

// Read-only view of a logP list: L pointers, each to a row-major C x n
// block (P_l[c * n + node]). Lets the samplers read R's own list elements
// in place instead of Rcpp copying the whole n*C*L list into a
// std::vector<std::vector<double>> on every call.
struct LogPView {
    std::vector<const double*> ptr;
    std::size_t len = 0;   // C * n, identical for every locus

    LogPView() = default;

    explicit LogPView(const std::vector<std::vector<double>>& v) {
        if (v.empty()) stop("logP must contain at least one locus");
        len = v[0].size();
        ptr.reserve(v.size());
        for (const auto& x : v) {
            if (x.size() != len) stop("All logP elements must have the same length");
            ptr.push_back(x.data());
        }
    }

    // Elements that are not already double vectors are coerced; `keep`
    // holds those coerced copies alive for the view's lifetime.
    LogPView(const Rcpp::List& v, std::vector<Rcpp::NumericVector>& keep) {
        const R_xlen_t nl = v.size();
        if (nl == 0) stop("logP must contain at least one locus");
        ptr.reserve(static_cast<std::size_t>(nl));
        for (R_xlen_t l = 0; l < nl; ++l) {
            SEXP el = v[l];
            if (TYPEOF(el) != REALSXP) {
                keep.emplace_back(Rcpp::as<Rcpp::NumericVector>(el));
                el = keep.back();
            }
            const std::size_t el_len = static_cast<std::size_t>(Rf_xlength(el));
            if (l == 0) len = el_len;
            else if (el_len != len) stop("All logP elements must have the same length");
            ptr.push_back(REAL(el));
        }
    }

    std::size_t size() const { return ptr.size(); }
};

// Immutable, tree-independent precompute shared by every NNICache built for
// the same (logP, logA): all chains of a run, and every temperature of an
// MC3 ensemble. Holds
//   * the scaled-linear emission blocks P for every node. Tip blocks are
//     stored once each; internal-node blocks are deduplicated, since the
//     model gives every internal node the same uninformative emission (the
//     root differs), so normally only two internal blocks are stored. An
//     internal node whose input column differs bitwise from both reference
//     columns gets its own block, so arbitrary inputs remain exact.
//   * the tip messages F[tip]. A tip's upward message depends only on its
//     own emission and A, never on topology (NNI never changes a tip's
//     subtree), so it is identical in every cache and never rewritten.
//   * the transition matrices.
// Node numbering follows NNICache: tips are 0..nTips-1, internal nodes
// nTips..n-1. Per-tree caches then store F/G for internal nodes only.
struct NNIData {
    int n = 0, C = 0, L = 0, nTips = 0;
    std::size_t CL = 0;

    std::vector<double> row_maxA;          // size C
    arma::Mat<double> expA_shifted_t;      // exp(A) rows as columns (C x C)
    arma::Mat<double> expA_plain;          // (parent row, child col)
    arma::Mat<double> expA_plain_t;        // (child row, parent col)

    std::vector<double> P_tip;             // nTips * CL
    std::vector<int> P_tip_scale;          // nTips * L
    std::vector<double> P_int_pool;        // n_slots * CL
    std::vector<int> P_int_pool_scale;     // n_slots * L
    std::vector<std::size_t> P_int_slot;   // (n - nTips): internal node -> pool slot

    std::vector<double> F_tip;             // nTips * CL
    std::vector<int> F_tip_scale;          // nTips * L

    inline const double* P_at(int v) const {
        return v < nTips
            ? P_tip.data() + static_cast<std::size_t>(v) * CL
            : P_int_pool.data() + P_int_slot[static_cast<std::size_t>(v - nTips)] * CL;
    }
    inline const int* PS_at(int v) const {
        return v < nTips
            ? P_tip_scale.data() + static_cast<std::size_t>(v) * L
            : P_int_pool_scale.data() + P_int_slot[static_cast<std::size_t>(v - nTips)] * L;
    }
    std::size_t n_internal_slots() const { return P_int_slot.empty() ? 0 : P_int_pool.size() / CL; }

    // Transpose node `node` of logP into the scaled-linear representation:
    // per locus, normalise so max_c lies in [0.5,1) and keep the discarded
    // power of two in `scale`.
    void fill_P_block(const LogPView& logP, int node, double* out, int* scale, double* col) const {
        for (int l = 0; l < L; ++l) {
            const double* P_l = logP.ptr[static_cast<std::size_t>(l)];
            double mx = -std::numeric_limits<double>::infinity();
            for (int c = 0; c < C; ++c) {
                const double v = P_l[static_cast<std::size_t>(c) * n + node];
                col[c] = v;
                if (v > mx) mx = v;
            }
            if (!std::isfinite(mx)) {
                // every state impossible at this locus: keep exact zeros
                for (int c = 0; c < C; ++c) out[static_cast<std::size_t>(c) * L + l] = 0.0;
                scale[l] = 0;
                continue;
            }
            // Split mx into an integer power of two plus a residual so the
            // stored values land in [0.5,1) without any rounding beyond the
            // single exp() per entry.
            const int e = static_cast<int>(std::ceil(mx / M_LN2));
            const double shift = e * M_LN2;
            for (int c = 0; c < C; ++c) {
                out[static_cast<std::size_t>(c) * L + l] = std::exp(col[c] - shift);
            }
            scale[l] = e;
        }
    }

    // Bitwise equality of two nodes' input columns across all loci.
    bool same_input_column(const LogPView& logP, int a, int b) const {
        for (int l = 0; l < L; ++l) {
            const double* P_l = logP.ptr[static_cast<std::size_t>(l)];
            for (int c = 0; c < C; ++c) {
                const double x = P_l[static_cast<std::size_t>(c) * n + a];
                const double y = P_l[static_cast<std::size_t>(c) * n + b];
                if (std::memcmp(&x, &y, sizeof(double)) != 0) return false;
            }
        }
        return true;
    }

    NNIData(const LogPView& logP, const std::vector<double>& logA, int nTips_in);
};

struct NNIDataPWorker : public Worker {
    const NNIData& d;
    const LogPView& logP;
    double* out;
    int* out_scale;
    const std::vector<int>& nodes;   // node to fill for each output slot
    NNIDataPWorker(const NNIData& d, const LogPView& logP, double* out, int* out_scale,
                   const std::vector<int>& nodes)
        : d(d), logP(logP), out(out), out_scale(out_scale), nodes(nodes) {}
    void operator()(std::size_t begin, std::size_t end) {
        std::vector<double> col(static_cast<std::size_t>(d.C));
        for (std::size_t i = begin; i < end; ++i) {
            d.fill_P_block(logP, nodes[i], out + i * d.CL,
                           out_scale + i * static_cast<std::size_t>(d.L), col.data());
        }
    }
};

struct NNIDataMatchWorker : public Worker {
    const NNIData& d;
    const LogPView& logP;
    int ref0, ref1;
    std::vector<int>& match;         // per internal node: 0, 1, or -1
    NNIDataMatchWorker(const NNIData& d, const LogPView& logP, int ref0, int ref1,
                       std::vector<int>& match)
        : d(d), logP(logP), ref0(ref0), ref1(ref1), match(match) {}
    void operator()(std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            const int v = d.nTips + static_cast<int>(i);
            if (v == ref0 || d.same_input_column(logP, v, ref0)) match[i] = 0;
            else if (ref1 >= 0 && (v == ref1 || d.same_input_column(logP, v, ref1))) match[i] = 1;
            else match[i] = -1;
        }
    }
};

struct NNIDataFTipWorker : public Worker {
    NNIData& d;
    NNIDataFTipWorker(NNIData& d) : d(d) {}
    void operator()(std::size_t begin, std::size_t end) {
        // Mirrors NNICache's construction-time F[tip] computation exactly:
        // a tip's child-message accumulator is the all-ones identity with
        // exponent 0, so F[tip][r] = sum_j A[r][j] * P[tip][j] * 1 * 1.
        const std::size_t CL = d.CL;
        const int L = d.L, C = d.C;
        std::vector<double> temp(CL), s_full(CL), ones(CL, 1.0);
        std::vector<int> extra(static_cast<std::size_t>(L)), base(static_cast<std::size_t>(L));
        for (std::size_t v = begin; v < end; ++v) {
            const double* P_ptr = d.P_tip.data() + v * CL;
            const int* P_sc = d.P_tip_scale.data() + v * static_cast<std::size_t>(L);
            md_form_triple_product(C, L, P_ptr, ones.data(), ones.data(), temp.data(), extra.data());
            for (int l = 0; l < L; ++l) base[l] = P_sc[l] + 0 + extra[l];
            arma::Mat<double> T(temp.data(), L, C, false, true);
            arma::Mat<double> S(s_full.data(), L, C, false, true);
            S = T * d.expA_plain_t;
            md_normalize_block(C, L, s_full.data(),
                               d.F_tip.data() + v * CL,
                               d.F_tip_scale.data() + v * static_cast<std::size_t>(L),
                               base.data());
        }
    }
};

inline NNIData::NNIData(const LogPView& logP, const std::vector<double>& logA, int nTips_in) {
    L = static_cast<int>(logP.size());
    C = static_cast<int>(std::sqrt(logA.size()));
    if (C < 1 || static_cast<std::size_t>(C) * C != logA.size()) stop("logA must be a flattened square matrix");
    if (logP.len % static_cast<std::size_t>(C) != 0) stop("logP element length must be a multiple of C");
    n = static_cast<int>(logP.len / C);
    nTips = nTips_in;
    if (nTips < 2 || n != 2 * nTips - 1) stop("logP node count does not match the tree's tip count");
    CL = static_cast<std::size_t>(C) * static_cast<std::size_t>(L);

    row_maxA.resize(C);
    expA_shifted_t.set_size(C, C);
    for (int r = 0; r < C; ++r) {
        const double* Arow = logA.data() + static_cast<size_t>(r) * C;
        double mr = Arow[0];
        for (int j = 1; j < C; ++j) if (Arow[j] > mr) mr = Arow[j];
        row_maxA[r] = mr;
        for (int j = 0; j < C; ++j) expA_shifted_t(j, r) = std::exp(Arow[j] - mr);
    }
    // Raw (unshifted) transition probabilities: expA_plain(u, k) = A[u][k]
    // = P(child state k | parent state u); entries are in [0,1] so no shift.
    expA_plain.set_size(C, C);
    for (int u = 0; u < C; ++u) {
        const double* Arow = logA.data() + static_cast<size_t>(u) * C;
        for (int k = 0; k < C; ++k) expA_plain(u, k) = std::exp(Arow[k]);
    }
    // Same probabilities contracted along the child index, precomputed once.
    expA_plain_t.set_size(C, C);
    for (int r = 0; r < C; ++r)
        for (int j = 0; j < C; ++j) expA_plain_t(j, r) = expA_plain(r, j);

    // Tip emission blocks.
    P_tip.resize(static_cast<std::size_t>(nTips) * CL);
    P_tip_scale.assign(static_cast<std::size_t>(nTips) * L, 0);
    {
        std::vector<int> tips(static_cast<std::size_t>(nTips));
        std::iota(tips.begin(), tips.end(), 0);
        NNIDataPWorker w(*this, logP, P_tip.data(), P_tip_scale.data(), tips);
        parallelFor(0, tips.size(), w);
    }

    // Internal emission blocks, deduplicated against the first two internal
    // nodes' input columns (one of which is normally the root).
    const int n_int = n - nTips;
    const int ref0 = nTips;
    const int ref1 = n_int > 1 ? nTips + 1 : -1;
    std::vector<int> match(static_cast<std::size_t>(n_int), -1);
    {
        NNIDataMatchWorker w(*this, logP, ref0, ref1, match);
        parallelFor(0, match.size(), w);
    }
    P_int_slot.assign(static_cast<std::size_t>(n_int), 0);
    std::vector<int> slot_nodes;
    slot_nodes.push_back(ref0);
    bool ref1_distinct = false;
    if (ref1 >= 0 && match[1] == 1) { slot_nodes.push_back(ref1); ref1_distinct = true; }
    for (int i = 0; i < n_int; ++i) {
        if (match[i] == 0) {
            P_int_slot[i] = 0;
        } else if (match[i] == 1 && ref1_distinct) {
            P_int_slot[i] = 1;
        } else {
            P_int_slot[i] = slot_nodes.size();
            slot_nodes.push_back(nTips + i);
        }
    }
    P_int_pool.resize(slot_nodes.size() * CL);
    P_int_pool_scale.assign(slot_nodes.size() * static_cast<std::size_t>(L), 0);
    {
        NNIDataPWorker w(*this, logP, P_int_pool.data(), P_int_pool_scale.data(), slot_nodes);
        parallelFor(0, slot_nodes.size(), w);
    }

    // Tip messages.
    F_tip.assign(static_cast<std::size_t>(nTips) * CL, 0.0);
    F_tip_scale.assign(static_cast<std::size_t>(nTips) * L, 0);
    {
        NNIDataFTipWorker w(*this);
        parallelFor(0, static_cast<std::size_t>(nTips), w);
    }
}

inline std::shared_ptr<const NNIData> make_nni_data(
    const LogPView& logP, const std::vector<double>& logA, const arma::Col<int>& E) {
    const int m = static_cast<int>(E.n_elem / 2);
    return std::make_shared<const NNIData>(logP, logA, m / 2 + 1);
}

struct NNICache {
	// static tree info
	int n;					// #nodes
	int m;					// #edges
    int C;				// #states
    int L;				// #loci
    std::size_t CL;			// states × loci per node
    int nTips;			// #tips
	int root;				// root node id (0-indexed)
	arma::Col<int> E;		// edge list, 0-indexed, postorder (parent col [0..m-1], child col [m..2m-1])


	// topology helpers
	std::vector<int> parent_of;					// size n
	std::vector< std::array<int,2> > children_of;		// for internal nodes: exactly two children
    std::vector<int> internal_edge_indices;       // internal-edge ordinal -> position in E
	// transition precompute
	std::vector<double> row_maxA;				// size C
    arma::Mat<double> expA_shifted_t;    // stores exp(A) rows as columns (C x C)
    arma::Mat<double> expA_plain;         // raw exp(A), (parent row, child col) — for outside/down messages
    arma::Mat<double> expA_plain_t;       // expA_plain transposed: (child row, parent col) — for inside/up messages

	// Immutable per-dataset precompute (emission blocks P, tip messages
	// F[tip], transition matrices), shared by every cache built from the
	// same logP/logA. See NNIData.
	std::shared_ptr<const NNIData> data;

	// SCALED LINEAR representation (not log space). F/G/P below hold ordinary
	// probabilities, each normalised per (node, locus) so that
	// max_c value[node][c][l] lies in [0.5, 1), with the discarded factor kept
	// as an exact power of two in the matching *_scale array:
	//
	//     true_value[node][c][l] = value[node][c][l] * 2^scale[node*L + l]
	//
	// Why: in log space every node evaluation costs C*L exp() calls to leave
	// log space plus C*L log() calls to return to it, around a matmul that is
	// only ~3% of the work -- profiled at 33% and 53% of
	// compute_F_vectorized respectively (GitHub issue #7). Keeping values
	// linear makes the recursion a plain multiply -> matmul -> rescale with no
	// transcendental per node; the only log() left in a proposal evaluation is
	// L of them at the root. This is the standard Felsenstein scaling used by
	// RAxML/IQ-TREE/BEAST, not an approximation: frexp/ldexp scaling is exact
	// in binary floating point, so the sole rounding is in the multiplies,
	// exactly as the log-space version rounds in its adds. Validated to ~1e-16
	// relative against the log-space implementation and against the
	// independent score_tree_bp_wrapper2 oracle.
	//
	// A locus whose values are all zero (impossible data, formerly -Inf)
	// propagates as zeros and yields -Inf at the root naturally, with no
	// special-casing: its scale entry is meaningless but never consulted.

	// per-locus cached child→parent contributions F and root logZ
    // F layout: [internal node][c][l] -> (node - nTips) * (C*L) + c*L + l.
    // Only internal nodes are stored here: a tip's F never changes and is
    // identical across caches, so it lives in the shared NNIData (F_tip).
    // Always address F through F_at()/F_mut(), never by raw index.
	std::vector<double> F;		// (n - nTips) * C * L, linear
	std::vector<int> F_scale;	// (n - nTips) * L, power-of-two exponent for F
	// per-locus cached "outside" messages G (everything except node's own
	// subtree, expressed in node's own state space). Same layout as F, and
	// likewise internal nodes only: G is only ever read at a node that has
	// children (as a parent's outside message, or at the internal node p1 of
	// a proposal), so G[tip] would never be read. Address via G_at()/G_mut().
	// G[root] is identically 1 (scale 0) — the root has no outside context.
	std::vector<double> G;		// (n - nTips) * C * L, linear
	std::vector<int> G_scale;	// (n - nTips) * L, power-of-two exponent for G

	// Lazy validity tracking for G, two layers:
	//
	// (1) g_content_version[v]: bumped every time G[v]'s cached array is
	//     actually rewritten (at repair time, via ensure_g_valid). A node's
	//     cached value is stale relative to its parent whenever
	//     g_parent_content_snapshot[v] != g_content_version[parent_of[v]] --
	//     this catches staleness that cascades through untouched
	//     intermediate nodes (v's own g_dirty flag stays false when only an
	//     ancestor changed; the comparison against the parent's CURRENT,
	//     post-repair content version is what makes that visible). This
	//     comparison is only trustworthy once the parent itself has been
	//     recursively confirmed/repaired first -- ensure_g_valid always
	//     does that before checking or repairing v itself.
	// (2) g_verified_epoch[v]: an O(1) fast-path cache on top of (1). Once
	//     ensure_g_valid(v) completes within a given g_epoch (unchanged
	//     since the last mark_g_dirty call anywhere in the cache), nothing
	//     about the tree's true G values can have changed since -- only a
	//     commit (mark_g_dirty, which bumps g_epoch) invalidates that. So a
	//     later query for the same v, or for a different node whose walk
	//     reaches v, can skip straight past v once g_verified_epoch[v]
	//     matches the current g_epoch, without re-checking (1) at all.
	//
	// g_dirty[v] remains the explicit "v itself was directly invalidated"
	// flag set by mark_g_dirty (for the O(depth)+4 nodes an accept
	// actually touches), independent of what descendants later discover
	// via (1). See NNI_CACHE_BIDIRECTIONAL_NOTES.md.
	std::vector<long long> g_content_version;          // n; bumped when G[v] is actually rewritten
	std::vector<long long> g_parent_content_snapshot;  // n; g_content_version[parent_of[v]] as of that rewrite
	std::vector<long long> g_verified_epoch;           // n; g_epoch as of last full confirmation
	std::vector<char> g_dirty;                         // n; explicitly known-stale regardless of version
	long long g_content_clock = 0;  // monotonic, bumped once per actual G[v] rewrite
	long long g_epoch = 0;          // monotonic, bumped once per mark_g_dirty call

	// Mirror-image lazy tracking for F (the "inside" cache), same scheme as
	// G but recursing through CHILDREN instead of the parent, since F[v]
	// depends on F[children_of[v]] rather than on a parent/sibling pair.
	// Unlike G, F's staleness cascades correctly through a plain
	// content-version check with NO extra explicit marking beyond the two
	// directly-touched nodes (p1, p2): an ancestor's check compares against
	// its CHILDREN's current content versions, and p1/p2 are always exactly
	// those children for whichever ancestor sits just above them, so the
	// mismatch is visible the moment it matters. G needed explicit
	// ancestor-sibling marking specifically because its dependency (parent
	// + SIBLING's F) doesn't line up with the parent-of recursion the same
	// way. See ensure_f_valid.
	std::vector<long long> f_content_version;           // n; bumped when F[v] is actually rewritten
	std::vector<long long> f_child_content_snapshot0;   // n; f_content_version[children_of[v][0]] as of that rewrite
	std::vector<long long> f_child_content_snapshot1;   // n; f_content_version[children_of[v][1]] as of that rewrite
	std::vector<long long> f_verified_epoch;            // n; f_epoch as of last full confirmation
	std::vector<char> f_dirty;                          // n; explicitly known-stale regardless of version
	long long f_content_clock = 0;
	long long f_epoch = 0;

	// Fast-path commit staging, separate from the original staged_* fields
	// (which belong to compute_new_loglik/commit_staged_nni and stay
	// untouched so that path keeps working independently). Populated by
	// compute_new_loglik_fast, applied by commit_fast.
	mutable int fast_staged_p1 = -1, fast_staged_p2 = -1;
	mutable int fast_staged_c1 = -1, fast_staged_cX = -1, fast_staged_cStay = -1;
	mutable std::vector<double> fast_staged_F_p2;  // CL, linear
	mutable std::vector<double> fast_staged_F_p1;  // CL, linear
	mutable std::vector<int> fast_staged_S_p2;     // L, scale for fast_staged_F_p2
	mutable std::vector<int> fast_staged_S_p1;     // L, scale for fast_staged_F_p1
	mutable bool fast_staged_ready = false;

	std::vector<double> logZ;	// L
    // Emission blocks P (scaled-linear, see the scaling note above) live in
    // the shared NNIData; address them via P_at()/PS_at().
    // All-ones block, the multiplicative identity, so a two-factor product can
    // reuse the guarded three-factor form_triple_product path.
    std::vector<double> ones_CL;      // C * L
    double current_total_loglik_val;

    // Scratch space for calculations to avoid reallocations
    // Size C * L
    mutable std::vector<double> scratch_temp;
    mutable std::vector<double> scratch_u;
    mutable std::vector<double> scratch_F_p2;
    mutable std::vector<double> scratch_F_p1;
    mutable std::vector<double> scratch_childF;
    mutable std::vector<double> scratch_prev_childF;
    mutable std::vector<double> scratch_F_v;
    mutable std::vector<double> scratch_s_full;

    // Size L
    mutable std::vector<double> scratch_max_t;
    mutable std::vector<int> scratch_exp_base;
    mutable std::vector<int> scratch_exp_extra;
    mutable std::vector<int> scratch_S_p2;
    mutable std::vector<int> scratch_S_p1;
    mutable std::vector<int> scratch_S_childF;
    mutable std::vector<int> scratch_S_prev_childF;
    mutable std::vector<int> scratch_S_F_v;
    mutable std::mutex scratch_mutex;

    inline ScratchBuffers shared_scratch() const {
        return ScratchBuffers{
            scratch_temp.data(),
            scratch_u.data(),
            scratch_F_p2.data(),
            scratch_F_p1.data(),
            scratch_childF.data(),
            scratch_prev_childF.data(),
            scratch_F_v.data(),
            scratch_s_full.data(),
            scratch_max_t.data(),
            scratch_exp_base.data(),
            scratch_exp_extra.data(),
            scratch_S_p2.data(),
            scratch_S_p1.data(),
            scratch_S_childF.data(),
            scratch_S_prev_childF.data(),
            scratch_S_F_v.data()
        };
    }

    inline ScratchBuffers acquire_scratch(bool stage_mode) const {
        if (stage_mode) {
            return shared_scratch();
        }
        auto& local = thread_scratch_buffers();
        local.ensure(CL, L);
        return local.view();
    }

    mutable std::vector<int> staged_nodes;
    mutable std::vector<double> staged_F;
    mutable std::vector<int> staged_S;   // L entries per staged node, matching staged_F
    mutable bool staged_ready = false;
    mutable int staged_edge_n = -1;
    mutable int staged_edge_index = -1;
    mutable int staged_which = -1;
    mutable int staged_p1 = -1;
    mutable int staged_p2 = -1;
    mutable int staged_c1 = -1;
    mutable int staged_cX = -1;
    mutable int staged_cStay = -1;
    mutable double staged_total_loglik = -std::numeric_limits<double>::infinity();

    inline void reset_staged_state_unlocked() const {
        staged_ready = false;
        staged_nodes.clear();
        staged_F.clear();
        staged_S.clear();
        staged_edge_n = -1;
        staged_edge_index = -1;
        staged_which = -1;
        staged_p1 = staged_p2 = staged_c1 = staged_cX = staged_cStay = -1;
        staged_total_loglik = -std::numeric_limits<double>::infinity();
    }

    inline void stage_node_F(int node_id, const double* src, const int* src_scale) const {
        staged_nodes.push_back(node_id);
        staged_F.insert(staged_F.end(), src, src + CL);
        staged_S.insert(staged_S.end(), src_scale, src_scale + L);
    }

	// Legacy convenience constructor: builds a private NNIData. Callers that
	// build several caches for the same data (multi-chain MCMC, MC3) should
	// build one NNIData and use the shared-data constructor below instead.
	NNICache(arma::Col<int> E_in,
		const std::vector< std::vector<double> >& logP_in,
		const std::vector<double>& logA_in,
        bool reorder = true)
        : NNICache(E_in, make_nni_data(LogPView(logP_in), logA_in, E_in), reorder) {}

	NNICache(arma::Col<int> E_in,
		std::shared_ptr<const NNIData> data_in,
        bool reorder = true) : data(std::move(data_in)) {

        L = data->L;
        C = data->C;
        n = data->n;
        CL = data->CL;

        // Initialize scratch space
        scratch_temp.resize(CL);
        scratch_u.resize(CL);
        scratch_F_p2.resize(CL);
        scratch_F_p1.resize(CL);
        scratch_childF.resize(CL);
        scratch_prev_childF.resize(CL);
        scratch_F_v.resize(CL);
        scratch_s_full.resize(CL);

        scratch_max_t.resize(L);
        scratch_exp_base.resize(L);
        scratch_exp_extra.resize(L);
        scratch_S_p2.resize(L);
        scratch_S_p1.resize(L);
        scratch_S_childF.resize(L);
        scratch_S_prev_childF.resize(L);
        scratch_S_F_v.resize(L);
        ones_CL.assign(CL, 1.0);
        fast_staged_S_p2.assign(L, 0);
        fast_staged_S_p1.assign(L, 0);
        reset_staged_state_unlocked();

		// Bring E to postorder and 0-indexed
        if (reorder) {
		    E_in = reorderRcpp(E_in);
        }
		E = E_in - 1;

		m = static_cast<int>(E.n_elem / 2);
		nTips = m / 2 + 1;
		root = E(m - 1);

		// parent/children
		parent_of.assign(n, -1);
		children_of.assign(n, std::array<int,2>{-1,-1});
		for (int i = 0; i < m; ++i) {
			const int p = E[i];
			const int c = E[m + i];
			parent_of[c] = p;
			// fill two slots
			if (children_of[p][0] == -1) children_of[p][0] = c;
			else children_of[p][1] = c;
		}
        rebuild_internal_edge_indices();
        if (nTips != data->nTips || n != 2 * nTips - 1) {
            stop("NNICache: tree does not match the shared data's tip count");
        }

		// Transition precompute is tiny (C x C); copy it from the shared data.
        row_maxA = data->row_maxA;
        expA_shifted_t = data->expA_shifted_t;
        expA_plain = data->expA_plain;
        expA_plain_t = data->expA_plain_t;

		// allocate caches (linear values plus per-locus power-of-two
		// exponents), internal nodes only. G is first used as the
		// multiplicative accumulator of children's messages (starting at 1,
		// the linear identity, exponent 0) for each internal node while F is
		// built bottom-up; it is overwritten with the real outside messages
		// by recompute_G_subtree below, so no separate n*C*L accumulator is
		// needed.
        const std::size_t n_int = static_cast<std::size_t>(n - nTips);
		F.assign(n_int * CL, 0.0);
		F_scale.assign(n_int * L, 0);
		G.assign(n_int * CL, 1.0);
		G_scale.assign(n_int * L, 0);
		logZ.assign(L, 0.0);

        // Scratch buffers for initialization
        std::vector<double> init_temp(CL);
        std::vector<double> init_s_full(CL);
        std::vector<int> init_extra(L);
        std::vector<int> init_base(L);

        for (int i = 0; i < m; ++i) {
            const int par  = E[i];
            const int node = E[m + i];

            // F[node][r] = sum_j A[r][j] * P[node][j] * msg[node][j].
            // msg[node] is already complete: E is in postorder, so both of
            // node's children have been folded in before this edge is seen.
            // A tip's F is precomputed in the shared data (same arithmetic
            // with msg = 1), so only internal nodes are computed here.
            if (node >= nTips) {
                const double* P_ptr = P_at(node);
                const int* P_sc = PS_at(node);
                const double* msg_ptr = G_at(node);
                const int* msg_sc = GS_at(node);

                form_triple_product(P_ptr, msg_ptr, ones_CL.data(), init_temp.data(), init_extra.data());
                for (int l = 0; l < L; ++l) init_base[l] = P_sc[l] + msg_sc[l] + init_extra[l];

                arma::Mat<double> init_T(init_temp.data(), L, C, false, true);
                arma::Mat<double> init_S(init_s_full.data(), L, C, false, true);
                init_S = init_T * expA_plain_t;

                normalize_block(init_s_full.data(), F_mut(node), FS_mut(node), init_base.data());
            }

            // Fold F[node] into the parent's accumulator, then renormalise it
            // so the running product cannot drift toward underflow.
            double* mp = G_mut(par);
            const double* fp = F_at(node);
            for (std::size_t idx = 0; idx < CL; ++idx) mp[idx] *= fp[idx];
            int* mps = GS_mut(par);
            const int* fs = FS_at(node);
            for (int l = 0; l < L; ++l) mps[l] += fs[l];
            normalize_block(mp, mp, mps, mps);
        }

        // Root marginal
        {
            const double* P_root = P_at(root);
            const int* P_root_sc = PS_at(root);
            const double* msg_root = G_at(root);
            const int* msg_root_sc = GS_at(root);

            form_triple_product(P_root, msg_root, ones_CL.data(), init_temp.data(), init_extra.data());

            current_total_loglik_val = 0.0;
            for (int l = 0; l < L; ++l) {
                double sum_c = 0.0;
                for (int c = 0; c < C; ++c) sum_c += init_temp[static_cast<std::size_t>(c) * L + l];
                if (sum_c > 0.0) {
                    const double exponent =
                        static_cast<double>(P_root_sc[l] + msg_root_sc[l] + init_extra[l]);
                    logZ[l] = std::log(sum_c) + exponent * M_LN2;
                } else {
                    logZ[l] = -std::numeric_limits<double>::infinity();
                }
                current_total_loglik_val += logZ[l];
            }
        }

		// G[root] is identically 1 with exponent 0 (linear), the
		// multiplicative identity -- the log-space version's 0 meant the
		// same thing. Reset it from its accumulator role above.
        std::fill(G_mut(root), G_mut(root) + CL, 1.0);
        std::fill(GS_mut(root), GS_mut(root) + L, 0);

        // Build the outside cache G for the whole tree. F[] above is already
        // complete, so this full top-down pass from the root only needs to
        // happen once, here, at construction time. Accepted NNIs later only
        // mark the affected region dirty (see mark_g_dirty); repair happens
        // lazily in ensure_g_valid, on demand.
        recompute_G_subtree(root, shared_scratch());

        // Every node starts valid: content version and its parent snapshot
        // both begin at 0 uniformly (root's own version is never read), and
        // g_verified_epoch starts equal to g_epoch (both 0) so nothing
        // needs a walk before the first mark_g_dirty call.
        g_content_version.assign(n, 0);
        g_parent_content_snapshot.assign(n, 0);
        g_verified_epoch.assign(n, 0);
        g_dirty.assign(n, 0);
        g_content_clock = 0;
        g_epoch = 0;

        // F was built eagerly above, so it starts fully valid too -- same
        // all-zero consistent state.
        f_content_version.assign(n, 0);
        f_child_content_snapshot0.assign(n, 0);
        f_child_content_snapshot1.assign(n, 0);
        f_verified_epoch.assign(n, 0);
        f_dirty.assign(n, 0);
        f_content_clock = 0;
        f_epoch = 0;
        fast_staged_F_p2.assign(CL, 0.0);
        fast_staged_F_p1.assign(CL, 0.0);
	}

    // ---- Block accessors: the only way F/G/P are addressed. ----
    // Tips (v < nTips) read F from the shared data; F/G storage here is
    // internal nodes only. G_at/G_mut/F_mut must only be called with an
    // internal node.
    inline const double* P_at(int v) const { return data->P_at(v); }
    inline const int* PS_at(int v) const { return data->PS_at(v); }
    inline const double* F_at(int v) const {
        return v < nTips
            ? data->F_tip.data() + static_cast<std::size_t>(v) * CL
            : F.data() + static_cast<std::size_t>(v - nTips) * CL;
    }
    inline const int* FS_at(int v) const {
        return v < nTips
            ? data->F_tip_scale.data() + static_cast<std::size_t>(v) * L
            : F_scale.data() + static_cast<std::size_t>(v - nTips) * L;
    }
    inline double* F_mut(int v) { return F.data() + static_cast<std::size_t>(v - nTips) * CL; }
    inline int* FS_mut(int v) { return F_scale.data() + static_cast<std::size_t>(v - nTips) * L; }
    inline const double* G_at(int v) const { return G.data() + static_cast<std::size_t>(v - nTips) * CL; }
    inline const int* GS_at(int v) const { return G_scale.data() + static_cast<std::size_t>(v - nTips) * L; }
    inline double* G_mut(int v) { return G.data() + static_cast<std::size_t>(v - nTips) * CL; }
    inline int* GS_mut(int v) { return G_scale.data() + static_cast<std::size_t>(v - nTips) * L; }

	inline int other_child(int parent, int child) const {
		const auto &ch = children_of[parent];
		return (ch[0] == child) ? ch[1] : ch[0];
	}

    inline void rebuild_internal_edge_indices() {
        internal_edge_indices.clear();
        internal_edge_indices.reserve(static_cast<std::size_t>(nTips - 2));
        for (int i = 0; i < m; ++i) {
            if (E[m + i] >= nTips) internal_edge_indices.push_back(i);
        }
    }

    inline int locate_internal_edge_index(int edge_n) const {
        if (edge_n < 1 || static_cast<std::size_t>(edge_n) > internal_edge_indices.size()) return -1;
        return internal_edge_indices[static_cast<std::size_t>(edge_n - 1)];
    }

    // Thin wrappers around the shared free functions (see md_form_triple_product
    // and md_normalize_block above NNIData).
    inline void form_triple_product(
        const double* A_lin, const double* B_lin, const double* D_lin,
        double* temp, int* extra_exp
    ) const {
        md_form_triple_product(C, L, A_lin, B_lin, D_lin, temp, extra_exp);
    }

    inline void normalize_block(
        const double* in, double* out, int* outS, const int* base_exp
    ) const {
        md_normalize_block(C, L, in, out, outS, base_exp);
    }

    // out[r][l] = sum_j A[r][j] * (P[j][l] * F_c1[j][l] * F_c2[j][l]), in
    // scaled-linear space: no exp() and no log() anywhere on this path.
    inline void compute_F_vectorized(
        const double* F_c1, const int* S_c1,
        const double* F_c2, const int* S_c2,
        const double* P_base, const int* S_P,
        double* outF, int* outS,
        const ScratchBuffers& scratch
    ) const {
        double* temp = scratch.temp;
        double* s_full = scratch.s_full;
        int* base_exp = scratch.exp_base;
        int* extra_exp = scratch.exp_extra;

        form_triple_product(P_base, F_c1, F_c2, temp, extra_exp);
        for (int l = 0; l < L; ++l) base_exp[l] = S_P[l] + S_c1[l] + S_c2[l] + extra_exp[l];

        // S(l,r) = sum_j Temp(l,j) * expA_plain_t(j,r), i.e. contract the child
        // state index against A[r][j] -- the same contraction the log-space
        // version did via expA_shifted_t, without the row-max shift that only
        // existed to keep exp() in range.
        arma::Mat<double> Temp_view(temp, L, C, false, true);
        arma::Mat<double> S_view(s_full, L, C, false, true);
        S_view = Temp_view * expA_plain_t;

        normalize_block(s_full, outF, outS, base_exp);
    }

    // Total log-likelihood at the root: the only place logs re-enter a
    // proposal evaluation, and only L of them rather than C*L per node.
    inline double compute_root_logZ_vectorized(
        const double* F_c1, const int* S_c1,
        const double* F_c2, const int* S_c2,
        const double* P_base, const int* S_P,
        const ScratchBuffers& scratch
    ) const {
        double* temp = scratch.temp;
        int* extra_exp = scratch.exp_extra;

        form_triple_product(P_base, F_c1, F_c2, temp, extra_exp);

        double total_logZ = 0.0;
        for (int l = 0; l < L; ++l) {
            double sum_c = 0.0;
            for (int c = 0; c < C; ++c) sum_c += temp[static_cast<std::size_t>(c) * L + l];
            if (!(sum_c > 0.0)) return -std::numeric_limits<double>::infinity();
            const double exponent = static_cast<double>(S_P[l] + S_c1[l] + S_c2[l] + extra_exp[l]);
            total_logZ += std::log(sum_c) + exponent * M_LN2;
        }
        if (std::isnan(total_logZ)) return -std::numeric_limits<double>::infinity();
        return total_logZ;
    }

    // Outside ("everything except this node's own subtree") message, mirroring
    // em_helpers.cpp's compute_down_msg_fast / the down_in recursion used by
    // compute_node_edge_stats_bp2 for the EM E-step, vectorized across loci.
    // G_parent, F_sibling, P_parent are all read in the PARENT's state space
    // (size CL); the result outG is in the CHILD's state space (size CL).
    // Unlike compute_F_vectorized (which sums over the child index using
    // expA_shifted_t, parent-indexed rows), this sums over the PARENT index
    // using expA_plain (parent row u, child col k) -- the same transition
    // matrix A, just contracted along the other axis, so no reversed/backward
    // transition matrix is needed.
    inline void compute_G_vectorized(
        const double* G_parent, const int* S_G_parent,
        const double* F_sibling, const int* S_F_sibling,
        const double* P_parent, const int* S_P_parent,
        double* outG, int* outS,
        const ScratchBuffers& scratch
    ) const {
        double* temp = scratch.temp;
        double* s_full = scratch.s_full;
        int* base_exp = scratch.exp_base;
        int* extra_exp = scratch.exp_extra;

        form_triple_product(P_parent, G_parent, F_sibling, temp, extra_exp);
        for (int l = 0; l < L; ++l) {
            base_exp[l] = S_P_parent[l] + S_G_parent[l] + S_F_sibling[l] + extra_exp[l];
        }

        // T(l,k) = sum_u Temp(l,u) * expA_plain(u,k) = sum_u temp_u(l) * A[u][k]
        arma::Mat<double> Temp_view(temp, L, C, false, true);
        arma::Mat<double> T_view(s_full, L, C, false, true);
        T_view = Temp_view * expA_plain;

        normalize_block(s_full, outG, outS, base_exp);
    }

    // Recompute G[] for every node within start_node's subtree (its children
    // and all descendants), assuming G[start_node] itself is already correct.
    // Used both for the one-time full-tree build at construction (start_node
    // = root, G[root] = 0) and for the accept-time scoped update (start_node
    // = p1: an NNI entirely contained within p1's subtree leaves p1's own
    // outside context, and everything outside p1's subtree, unchanged).
    void recompute_G_subtree(int start_node, const ScratchBuffers& scratch) {
        std::vector<int> stack;
        stack.reserve(static_cast<std::size_t>(n));
        stack.push_back(start_node);
        while (!stack.empty()) {
            const int u_node = stack.back();
            stack.pop_back();
            const double* G_u = G_at(u_node);
            const int* G_u_sc = GS_at(u_node);
            const double* P_u = P_at(u_node);
            const int* P_u_sc = PS_at(u_node);
            const auto& ch = children_of[u_node];
            for (int t = 0; t < 2; ++t) {
                const int v = ch[t];
                if (v < 0) continue;
                // G[tip] is never read (G is only consumed at nodes with
                // children), so it is neither stored nor computed.
                if (v < nTips) continue;
                const int sib = ch[1 - t];
                const double* F_sib = F_at(sib);
                const int* F_sib_sc = FS_at(sib);
                double* G_v = G_mut(v);
                int* G_v_sc = GS_mut(v);
                compute_G_vectorized(G_u, G_u_sc, F_sib, F_sib_sc, P_u, P_u_sc, G_v, G_v_sc, scratch);
                stack.push_back(v);
            }
        }
    }

    // Declare G[v] stale. O(1): does not touch v's descendants -- their
    // staleness is discovered lazily, later, by ensure_g_valid's content-
    // version comparison, not by anything done here. Bumping the shared
    // epoch is what makes every node's g_verified_epoch fast-path cache
    // stale as of this call, so the next query anywhere is forced through
    // the real (cheap, non-expensive) check again.
    inline void mark_g_dirty(int v) {
        g_dirty[v] = 1;
        ++g_epoch;
    }

    // Lazily repair G[v] if stale. Two layers, in order:
    //  1. g_verified_epoch fast path: if v was already fully confirmed
    //     since the last mark_g_dirty call anywhere, nothing about the
    //     true G values could have changed since -- O(1), no recursion.
    //  2. Otherwise, recursively ensure the parent first (so its content
    //     version is trustworthy), then decide whether v itself needs an
    //     actual recompute: either it was explicitly marked, or its cached
    //     value was built from a parent content version that the parent no
    //     longer has (catches staleness cascading through an intermediate
    //     node that was never itself marked -- see the class-level comment
    //     above the g_content_version declaration for why this can't be a
    //     single-level stamp comparison).
    // Worst case O(depth) (same as the walk this exists to avoid paying on
    // every evaluation), but only actually recomputes G for nodes between
    // the nearest true change and v -- everything else on the path is a
    // cheap version-mismatch check, not a compute_G_vectorized call.
    // Declare F[v] stale (its children changed). O(1). Unlike G's version,
    // this needs no separate ancestor-marking step -- see the class-level
    // comment above the f_content_version declaration for why the plain
    // content-version cascade already covers ancestors correctly.
    inline void mark_f_dirty(int v) {
        f_dirty[v] = 1;
        ++f_epoch;
    }

    // Lazily repair F[v] if stale, same two-layer scheme as ensure_g_valid
    // but recursing through children_of instead of parent_of, since F[v]
    // depends on F[both children] rather than on a parent/sibling pair. A
    // tip (no children) never needs repair: its F is fixed at construction
    // and never touched by any NNI (only internal topology changes).
    void ensure_f_valid(int v) {
        if (children_of[v][0] < 0) return; // tip
        if (f_verified_epoch[v] == f_epoch) return; // O(1) fast path
        const int c0 = children_of[v][0];
        const int c1 = children_of[v][1];
        ensure_f_valid(c0);
        ensure_f_valid(c1);
        if (f_dirty[v] ||
            f_child_content_snapshot0[v] != f_content_version[c0] ||
            f_child_content_snapshot1[v] != f_content_version[c1]) {
            compute_F_vectorized(
                F_at(c0),
                FS_at(c0),
                F_at(c1),
                FS_at(c1),
                P_at(v),
                PS_at(v),
                F_mut(v),
                FS_mut(v),
                shared_scratch()
            );
            f_content_version[v] = ++f_content_clock;
            f_child_content_snapshot0[v] = f_content_version[c0];
            f_child_content_snapshot1[v] = f_content_version[c1];
            f_dirty[v] = 0;
        }
        f_verified_epoch[v] = f_epoch;
    }

    void ensure_g_valid(int v) {
        if (v == root) return;
        if (g_verified_epoch[v] == g_epoch) return; // O(1) fast path
        const int par = parent_of[v];
        ensure_g_valid(par);
        if (g_dirty[v] || g_parent_content_snapshot[v] != g_content_version[par]) {
            const int sib = other_child(par, v);
            ensure_f_valid(sib);
            compute_G_vectorized(
                G_at(par),
                GS_at(par),
                F_at(sib),
                FS_at(sib),
                P_at(par),
                PS_at(par),
                G_mut(v),
                GS_mut(v),
                shared_scratch()
            );
            g_content_version[v] = ++g_content_clock;
            g_parent_content_snapshot[v] = g_content_version[par];
            g_dirty[v] = 0;
        }
        g_verified_epoch[v] = g_epoch;
    }

    // O(1) amortized, depth-independent evaluation of the total loglik if
    // we perform NNI "which" at the nth internal edge, using the cached
    // outside message G[p1] instead of walking to the root. Repairs G[p1]
    // (and, transitively, F for c1/cX/cStay -- any of which could be stale
    // if F is lazy and one of them served as an ancestor in some earlier
    // accepted move) lazily first. Also stages F_p2_new and F_p1_new (one
    // extra cheap combine beyond what evaluation alone needs) so that, if
    // this proposal is accepted, commit_fast() can apply them directly
    // instead of redoing an O(depth) walk to get the same values -- see
    // NNI_CACHE_BIDIRECTIONAL_NOTES.md for why the first cut of this (which
    // discarded the fast evaluation and re-ran the full O(depth) staged
    // walk on every accept) was a net loss on high-acceptance-rate chains:
    // this cache's own scratch_mutex-guarded staged_* fields
    // (compute_new_loglik / commit_staged_nni) are untouched by this path;
    // fast_staged_* is separate so the two commit routes never collide.
    double compute_new_loglik_fast(int edge_n, int which) {
        const ScratchBuffers scratch = acquire_scratch(false);
        const int ind = locate_internal_edge_index(edge_n);
        if (ind < 0) stop("edge_n out of range in compute_new_loglik_fast");

        const int p1 = E[ind];
        const int p2 = E[m + ind];
        const int c1 = other_child(p1, p2);
        const int c2 = children_of[p2][0];
        const int c3 = children_of[p2][1];

        const int cX    = (which == 0 ? c2 : c3);
        const int cStay = (which == 0 ? c3 : c2);

        ensure_f_valid(c1);
        ensure_f_valid(cStay);
        ensure_f_valid(cX);
        ensure_g_valid(p1);

        // New F[p2]: combine c1 (moving in under p2) and cStay (unchanged).
        // Written directly into the fast-staging buffer (not scratch) so
        // commit_fast can apply it without recomputing.
        double* F_p2_new = fast_staged_F_p2.data();
        int* S_p2_new = fast_staged_S_p2.data();
        compute_F_vectorized(
            F_at(c1), FS_at(c1),
            F_at(cStay), FS_at(cStay),
            P_at(p2), PS_at(p2),
            F_p2_new, S_p2_new,
            scratch
        );

        // New F[p1]: combine the just-computed F_p2_new with cX (moving in
        // under p1) and p1's own leaf likelihood -- this is the extra
        // combine compute_new_loglik_fast didn't need before staging existed.
        double* F_p1_new = fast_staged_F_p1.data();
        int* S_p1_new = fast_staged_S_p1.data();
        const double* P_p1 = P_at(p1);
        const int* P_p1_sc = PS_at(p1);
        compute_F_vectorized(
            F_p2_new, S_p2_new,
            F_at(cX), FS_at(cX),
            P_p1, P_p1_sc,
            F_p1_new, S_p1_new,
            scratch
        );

        fast_staged_p1 = p1; fast_staged_p2 = p2;
        fast_staged_c1 = c1; fast_staged_cX = cX; fast_staged_cStay = cStay;
        fast_staged_ready = true;

        // p1's own leaf likelihood combined with its (unchanged) outside
        // message -- reuse the childF scratch slot as the combine buffer
        // (F_p2/F_p1 scratch slots are free here since we wrote directly
        // into the fast_staged_* buffers above instead). Linear now, so this
        // is a product rather than a sum, with the exponents added.
        double* Pg = scratch.childF;
        int* Pg_sc = scratch.S_childF;
        const double* G_p1 = G_at(p1);
        const int* G_p1_sc = GS_at(p1);
        // Routed through form_triple_product (with the ones identity as the
        // third factor) rather than a bare elementwise multiply, so this
        // product gets the same underflow guard as every other one.
        form_triple_product(P_p1, G_p1, ones_CL.data(), Pg, scratch.exp_extra);
        for (int l = 0; l < L; ++l) Pg_sc[l] = P_p1_sc[l] + G_p1_sc[l] + scratch.exp_extra[l];

        // Same identity compute_root_logZ_vectorized already implements for
        // the root special case: logsumexp_c(P_base[c] + F_a[c] + F_b[c]),
        // summed over loci. Pg stands in for the root's P, F[cX] is the
        // other branch into p1 that this NNI leaves untouched.
        return compute_root_logZ_vectorized(
            F_p2_new, S_p2_new,
            F_at(cX), FS_at(cX),
            Pg, Pg_sc,
            scratch);
    }

    // Apply a proposal previously evaluated (and staged) by
    // compute_new_loglik_fast. Writes F[p1]/F[p2] directly from the
    // already-computed fast_staged buffers (no recompute), updates
    // topology exactly as commit_staged_nni does, and marks the same
    // O(depth)+4 nodes' G dirty -- but derives the ancestor-sibling chain
    // by walking parent_of directly (fast_staged_* carries no path beyond
    // p1/p2, unlike the old staged_nodes) rather than needing F for
    // ancestor2+ to be freshly known at all: F for those nodes is left
    // exactly as it was, to be repaired lazily by ensure_f_valid only if
    // and when something later actually needs it.
    // new_total_loglik is the value compute_new_loglik_fast already
    // returned for this exact staged proposal -- passed in rather than
    // recomputed, since the caller already has it.
    void commit_fast(double new_total_loglik) {
        if (!fast_staged_ready) stop("No staged fast NNI proposal to apply");
        const int p1 = fast_staged_p1;
        const int p2 = fast_staged_p2;
        const int c1 = fast_staged_c1;
        const int cX = fast_staged_cX;
        const int cStay = fast_staged_cStay;
        const std::size_t block = CL;

        // Write the new F values now (doesn't depend on children_of), but
        // defer their content-version/snapshot bookkeeping until after the
        // topology update below -- the snapshot must record each node's
        // NEW children (c1/cX swapped in), not whatever children_of still
        // holds before that update runs.
        std::copy(fast_staged_F_p2.begin(), fast_staged_F_p2.end(), F_mut(p2));
        std::copy(fast_staged_F_p1.begin(), fast_staged_F_p1.end(), F_mut(p1));
        std::copy(fast_staged_S_p2.begin(), fast_staged_S_p2.end(), FS_mut(p2));
        std::copy(fast_staged_S_p1.begin(), fast_staged_S_p1.end(), FS_mut(p1));

        auto &ch1 = children_of[p1];
        if (ch1[0] == c1) ch1[0] = cX; else ch1[1] = cX;
        auto &ch2 = children_of[p2];
        if (ch2[0] == cX) ch2[0] = c1; else ch2[1] = c1;
        parent_of[c1] = p2;
        parent_of[cX] = p1;

        for (int i = 0; i < m; ++i) {
            if (E[i] == p1 && E[m + i] == c1) { E[m + i] = cX; break; }
        }
        for (int i = 0; i < m; ++i) {
            if (E[i] == p2 && E[m + i] == cX) { E[m + i] = c1; break; }
        }

        arma::Col<int> E1 = E + 1;
        E1 = reorderRcpp(E1);
        E = E1 - 1;
        root = E(m - 1);
        rebuild_internal_edge_indices();

        // F actually changed (p1/p2), so every previously-verified node's
        // f_verified_epoch fast path must be invalidated -- otherwise an
        // ancestor checked-and-found-clean before this commit would keep
        // short-circuiting past the content-version check below forever,
        // never noticing its child's version just changed. Mirrors why
        // mark_g_dirty always bumps g_epoch, just without a per-node dirty
        // flag here since p1/p2 are the only nodes needing one (see the
        // class-level comment above f_content_version).
        ++f_epoch;

        f_content_version[p2] = ++f_content_clock;
        f_child_content_snapshot0[p2] = f_content_version[children_of[p2][0]];
        f_child_content_snapshot1[p2] = f_content_version[children_of[p2][1]];
        f_dirty[p2] = 0;
        f_verified_epoch[p2] = f_epoch;

        f_content_version[p1] = ++f_content_clock;
        f_child_content_snapshot0[p1] = f_content_version[children_of[p1][0]];
        f_child_content_snapshot1[p1] = f_content_version[children_of[p1][1]];
        f_dirty[p1] = 0;
        f_verified_epoch[p1] = f_epoch;

        current_total_loglik_val = new_total_loglik;

        mark_g_dirty(cX);
        mark_g_dirty(p2);
        mark_g_dirty(c1);
        mark_g_dirty(cStay);
        {
            int v = p1;
            while (true) {
                const int par = parent_of[v];
                if (par == -1) break; // v is root: no sibling
                const int sib = other_child(par, v);
                mark_g_dirty(sib);
                v = par;
            }
        }

        fast_staged_ready = false;
    }

    double compute_new_loglik_impl(int edge_n, int which, bool stage_results, const ScratchBuffers& scratch) const {
        const int ind = locate_internal_edge_index(edge_n);
        if (ind < 0) stop("edge_n out of range in compute_new_loglik");

        const int p1 = E[ind];
        const int p2 = E[m + ind];
        const int c1 = other_child(p1, p2);
        const int c2 = children_of[p2][0];
        const int c3 = children_of[p2][1];

        const int cX    = (which == 0 ? c2 : c3);
        const int cStay = (which == 0 ? c3 : c2);

        if (stage_results) {
            staged_edge_n = edge_n;
            staged_edge_index = ind;
            staged_which = which;
            staged_p1 = p1;
            staged_p2 = p2;
            staged_c1 = c1;
            staged_cX = cX;
            staged_cStay = cStay;
        }

        double* scratch_F_p2_ptr = scratch.F_p2;
        double* scratch_F_p1_ptr = scratch.F_p1;
        int* scratch_S_p2_ptr = scratch.S_p2;
        int* scratch_S_p1_ptr = scratch.S_p1;

        compute_F_vectorized(
            F_at(c1), FS_at(c1),
            F_at(cStay), FS_at(cStay),
            P_at(p2), PS_at(p2),
            scratch_F_p2_ptr, scratch_S_p2_ptr,
            scratch
        );
        if (stage_results) stage_node_F(p2, scratch_F_p2_ptr, scratch_S_p2_ptr);

        compute_F_vectorized(
            scratch_F_p2_ptr, scratch_S_p2_ptr,
            F_at(cX), FS_at(cX),
            P_at(p1), PS_at(p1),
            scratch_F_p1_ptr, scratch_S_p1_ptr,
            scratch
        );
        if (stage_results) stage_node_F(p1, scratch_F_p1_ptr, scratch_S_p1_ptr);

        if (parent_of[p1] == -1) {
            double new_total = compute_root_logZ_vectorized(
                scratch_F_p2_ptr, scratch_S_p2_ptr,
                F_at(cX), FS_at(cX),
                P_at(p1), PS_at(p1),
                scratch
            );
            if (stage_results) {
                staged_total_loglik = new_total;
                staged_ready = true;
            }
            return new_total;
        }

        int child = p1;
        double* p_childF = scratch.childF;
        double* p_prev_childF = scratch.prev_childF;
        double* p_F_v = scratch.F_v;
        int* p_childS = scratch.S_childF;
        int* p_prev_childS = scratch.S_prev_childF;
        int* p_S_v = scratch.S_F_v;

        std::copy(scratch_F_p1_ptr, scratch_F_p1_ptr + CL, p_childF);
        std::copy(scratch_S_p1_ptr, scratch_S_p1_ptr + L, p_childS);

        int prev_child = -1;

        while (true) {
            const int v = parent_of[child];
            if (v == -1) {
                const int root_node = child;
                const int sib = other_child(root_node, prev_child);
                double new_total = compute_root_logZ_vectorized(
                    p_prev_childF, p_prev_childS,
                    F_at(sib), FS_at(sib),
                    P_at(root_node), PS_at(root_node),
                    scratch
                );
                if (stage_results) {
                    staged_total_loglik = new_total;
                    staged_ready = true;
                }
                return new_total;
            }

            const int sib = other_child(v, child);
            compute_F_vectorized(
                p_childF, p_childS,
                F_at(sib), FS_at(sib),
                P_at(v), PS_at(v),
                p_F_v, p_S_v,
                scratch
            );
            if (stage_results) stage_node_F(v, p_F_v, p_S_v);

            prev_child = child;
            double* temp = p_prev_childF;
            p_prev_childF = p_childF;
            p_childF = p_F_v;
            p_F_v = temp;
            int* temp_s = p_prev_childS;
            p_prev_childS = p_childS;
            p_childS = p_S_v;
            p_S_v = temp_s;
            child = v;
        }
    }

    // Compute new total loglik if we perform the NNI "which" (0 or 1) at the nth internal edge.
    double compute_new_loglik(int edge_n, int which, bool stage_results = false) const {
        if (stage_results) {
            std::lock_guard<std::mutex> guard(scratch_mutex);
            reset_staged_state_unlocked();
            return compute_new_loglik_impl(edge_n, which, true, shared_scratch());
        }
        return compute_new_loglik_impl(edge_n, which, false, acquire_scratch(false));
    }

    // sync_outside_cache: whether to also rebuild the outside-message cache
    // G[] for whatever it touched (p1's own subtree, plus every ancestor's
    // stale sibling subtree up to the root -- see below). Defaults to false:
    // ordinary MCMC/MC3 evaluate via the O(depth) root walk (compute_new_loglik)
    // and never read G[], so paying to keep it in sync on every commit would
    // be pure overhead for them. G[] is correct as of construction regardless
    // (see the NNICache constructor); this flag only matters for a caller that
    // wants compute_new_loglik_fast's O(1) evaluation to stay valid across
    // repeated accepted moves. NOTE: the accept-time cost of keeping G[] in
    // sync is proportional to the SIZE of the sibling subtrees hanging off
    // the path from p1 to the root, not to the path's LENGTH -- on a
    // balanced-ish tree those sibling subtrees are large (observed: two
    // subtrees of 81 and 317 nodes off a 200-tip tree's own root), so this
    // can cost far more than the O(depth) walk it would otherwise replace.
    // It is a clear net win only when the tree is a deep, ladder-like shape
    // (sibling subtrees near a tip-proposal's path stay small) -- see
    // NNI_CACHE_BIDIRECTIONAL_NOTES.md for the full analysis, including why
    // this is currently NOT wired into any of the production MCMC/MC3 loops.
    void commit_staged_nni(bool sync_outside_cache = false) {
        std::lock_guard<std::mutex> guard(scratch_mutex);
        if (!staged_ready) stop("No staged NNI proposal to apply");
        const std::size_t block = CL;
        const double* staged_ptr = staged_F.data();
        const int* staged_s_ptr = staged_S.data();
        for (std::size_t idx = 0; idx < staged_nodes.size(); ++idx) {
            const int node_id = staged_nodes[idx];
            // staged nodes are p2, p1 and p1's ancestors: all internal
            std::copy(staged_ptr, staged_ptr + block, F_mut(node_id));
            staged_ptr += block;
            std::copy(staged_s_ptr, staged_s_ptr + L, FS_mut(node_id));
            staged_s_ptr += L;
        }
        current_total_loglik_val = staged_total_loglik;

        const int p1 = staged_p1;
        const int p2 = staged_p2;
        const int c1 = staged_c1;
        const int cX = staged_cX;
        const int cStay = staged_cStay;

        auto &ch1 = children_of[p1];
        if (ch1[0] == c1) ch1[0] = cX; else ch1[1] = cX;
        auto &ch2 = children_of[p2];
        if (ch2[0] == cX) ch2[0] = c1; else ch2[1] = c1;
        parent_of[c1] = p2;
        parent_of[cX] = p1;

        for (int i = 0; i < m; ++i) {
            if (E[i] == p1 && E[m + i] == c1) { E[m + i] = cX; break; }
        }
        for (int i = 0; i < m; ++i) {
            if (E[i] == p2 && E[m + i] == cX) { E[m + i] = c1; break; }
        }

        arma::Col<int> E1 = E + 1;
        E1 = reorderRcpp(E1);
        E = E1 - 1;
        root = E(m - 1);
        rebuild_internal_edge_indices();

        if (sync_outside_cache) {
            // Mark exactly what's now stale -- O(depth)+4 work (same order
            // as the F-update above, not the O(subtree) eager rebuild this
            // replaced), no descendant touched. ensure_g_valid() repairs
            // lazily, only for whatever a future query actually needs.
            //
            // Two independent sources of staleness:
            //
            // (1) Inside p1's own subtree: G[p1] itself is unaffected (the
            //     NNI is entirely contained within it), but the four nodes
            //     whose sibling identity or parent changed are not --
            //     cX (new parent p1), p2 (same parent p1, new sibling cX),
            //     c1 (new parent p2), cStay (same parent p2, new sibling
            //     c1). Their descendants cascade-invalidate automatically
            //     via the content-version comparison in ensure_g_valid,
            //     without needing to be visited here.
            mark_g_dirty(cX);
            mark_g_dirty(p2);
            mark_g_dirty(c1);
            mark_g_dirty(cStay);

            // (2) Outside p1's subtree: F changed for every ancestor on the
            //     path from p1 up to (not including) the root -- staged_nodes
            //     holds exactly that path, plus p2 at index 0 (already
            //     covered by (1)). Each such ancestor v's SIBLING used the
            //     OLD F[v] as an input to its own outside message, so it is
            //     now stale even though it sits entirely outside p1's
            //     subtree. G[v] itself, and every node on the direct path
            //     to the root, stays valid: their formulas only ever depend
            //     on F of nodes OFF the path (aunts), never on F of a path
            //     node's own ancestor.
            for (std::size_t idx = 1; idx < staged_nodes.size(); ++idx) {
                const int v = staged_nodes[idx];
                const int par = parent_of[v];
                if (par == -1) continue; // v is root (p1 was root): no sibling
                const int sib = other_child(par, v);
                mark_g_dirty(sib);
            }
        }

        reset_staged_state_unlocked();
    }

    void discard_staged_nni() const {
        std::lock_guard<std::mutex> guard(scratch_mutex);
        reset_staged_state_unlocked();
    }

    // Commit the NNI: update topology and cached F/logZ across loci.
    void apply_nni(int edge_n, int which) {
        compute_new_loglik(edge_n, which, true);
        commit_staged_nni();
    }

	double total_loglik() const {
		return current_total_loglik_val;
	}

    // Debug-only: recompute F for every node bottom-up from scratch
    // (ignoring all lazy bookkeeping), ensure_f_valid every node via the
    // lazy path first, and report the first node where the two disagree.
    // Returns -1 if fully consistent.
    int debug_verify_f_consistency(double tol = 1e-6) {
        // First, force the lazy path to repair everything (same as any
        // real caller reaching every node would).
        for (int v = 0; v < n; ++v) ensure_f_valid(v);

        std::vector<double> ground_truth(static_cast<std::size_t>(n) * C * L, 0.0);
        std::vector<int> ground_truth_scale(static_cast<std::size_t>(n) * L, 0);
        // Postorder: process children before parents. Reuse a simple stack-based
        // postorder over the current topology.
        std::vector<int> order;
        order.reserve(n);
        {
            std::vector<int> stack;
            std::vector<char> visited(n, 0);
            stack.push_back(root);
            std::vector<int> tmp_order;
            while (!stack.empty()) {
                int v = stack.back(); stack.pop_back();
                tmp_order.push_back(v);
                if (children_of[v][0] >= 0) stack.push_back(children_of[v][0]);
                if (children_of[v][1] >= 0) stack.push_back(children_of[v][1]);
            }
            for (int i = static_cast<int>(tmp_order.size()) - 1; i >= 0; --i) order.push_back(tmp_order[i]);
        }
        ScratchBuffers scratch = shared_scratch();
        for (int v : order) {
            if (children_of[v][0] < 0) {
                std::copy(F_at(v),
                          F_at(v) + C * L,
                          ground_truth.data() + static_cast<std::size_t>(v) * C * L);
                std::copy(FS_at(v),
                          FS_at(v) + L,
                          ground_truth_scale.data() + static_cast<std::size_t>(v) * L);
                continue;
            }
            const int c0 = children_of[v][0];
            const int c1v = children_of[v][1];
            compute_F_vectorized(
                ground_truth.data() + static_cast<std::size_t>(c0) * C * L,
                ground_truth_scale.data() + static_cast<std::size_t>(c0) * L,
                ground_truth.data() + static_cast<std::size_t>(c1v) * C * L,
                ground_truth_scale.data() + static_cast<std::size_t>(c1v) * L,
                P_at(v),
                PS_at(v),
                ground_truth.data() + static_cast<std::size_t>(v) * C * L,
                ground_truth_scale.data() + static_cast<std::size_t>(v) * L,
                scratch
            );
        }
        // Compare in log space so the tolerance keeps its original meaning
        // (log-likelihood units) now that the cache itself is scaled-linear.
        for (int v = 0; v < n; ++v) {
            if (v == root) continue; // F[root] is intentionally never set/used
            const double* a = F_at(v);
            const double* b = ground_truth.data() + static_cast<std::size_t>(v) * C * L;
            const int* as = FS_at(v);
            const int* bs = ground_truth_scale.data() + static_cast<std::size_t>(v) * L;
            for (int c = 0; c < C; ++c) {
                for (int l = 0; l < L; ++l) {
                    const std::size_t idx = static_cast<std::size_t>(c) * L + l;
                    const double av = a[idx], bv = b[idx];
                    const bool both_zero = !(av > 0.0) && !(bv > 0.0);
                    if (both_zero) continue;
                    if (!(av > 0.0) || !(bv > 0.0)) return v;
                    const double la = std::log(av) + as[l] * M_LN2;
                    const double lb = std::log(bv) + bs[l] * M_LN2;
                    if (std::abs(la - lb) > tol) return v;
                }
            }
        }
        return -1;
    }
};

// Debug-only: replay a fixed sequence of (edge_n, which, accept) via the
// fast path, then run debug_verify_f_consistency(). Returns the first
// inconsistent node id, or -1. Lets a bug be isolated to "already wrong
// after commit N" vs. "only wrong once evaluation N+1 touches it".
// [[Rcpp::export]]
int nni_cache_replay_and_verify_f_cpp(
    arma::Col<int> E,
    const std::vector<std::vector<double>>& logP,
    const std::vector<double>& logA,
    const std::vector<int>& edge_ns,
    const std::vector<int>& whichs,
    const std::vector<int>& accepts) {
    NNICache cache(E, logP, logA);
    for (std::size_t i = 0; i < edge_ns.size(); ++i) {
        double ll = cache.compute_new_loglik_fast(edge_ns[i], whichs[i]);
        if (accepts[i]) cache.commit_fast(ll);
    }
    return cache.debug_verify_f_consistency();
}

// ---- Rcpp exported wrappers around NNICache ----

SEXP nni_cache_create(arma::Col<int> E,
	const std::vector< std::vector<double> >& logP,
	const std::vector<double>& logA) {
	Rcpp::XPtr<NNICache> ptr(new NNICache(E, logP, logA), true);
	return ptr;
}

double nni_cache_loglik(SEXP xp) {
	Rcpp::XPtr<NNICache> ptr(xp);
	return ptr->total_loglik();
}

double nni_cache_delta(SEXP xp, int edge_n, int which) {
	Rcpp::XPtr<NNICache> ptr(xp);
    double new_ll = ptr->compute_new_loglik(edge_n, which);
    double cur_ll = ptr->total_loglik();
    if (cur_ll == -std::numeric_limits<double>::infinity()) {
        if (new_ll > -std::numeric_limits<double>::infinity()) return std::numeric_limits<double>::infinity();
        else return 0.0;
    }
	return new_ll - cur_ll;
}

void nni_cache_apply(SEXP xp, int edge_n, int which) {
	Rcpp::XPtr<NNICache> ptr(xp);
	ptr->apply_nni(edge_n, which);
}

arma::Col<int> nni_cache_current_E(SEXP xp) {
	Rcpp::XPtr<NNICache> ptr(xp);
	return ptr->E + 1; // back to 1-indexed
}

// Test-only hook: compares the O(depth) root-walk evaluation
// (compute_new_loglik) against the O(1) outside-cache evaluation
// (compute_new_loglik_fast) across a caller-supplied sequence of proposals,
// optionally applying (accepting) each one in turn so the comparison also
// exercises the cache after repeated accepted NNIs (and therefore repeated
// scoped G[] rebuilds). Returns both values so R-side tests can assert exact
// agreement.
// [[Rcpp::export]]
Rcpp::DataFrame nni_cache_compare_eval_cpp(
    arma::Col<int> E,
    const std::vector<std::vector<double>>& logP,
    const std::vector<double>& logA,
    const std::vector<int>& edge_ns,
    const std::vector<int>& whichs,
    bool apply_each) {
    if (edge_ns.size() != whichs.size()) {
        Rcpp::stop("edge_ns and whichs must have the same length");
    }
    NNICache cache(E, logP, logA);
    const std::size_t n_props = edge_ns.size();
    Rcpp::NumericVector old_ll(n_props);
    Rcpp::NumericVector fast_ll(n_props);
    for (std::size_t i = 0; i < n_props; ++i) {
        old_ll[i] = cache.compute_new_loglik(edge_ns[i], whichs[i]);
        fast_ll[i] = cache.compute_new_loglik_fast(edge_ns[i], whichs[i]);
        if (apply_each) {
            cache.compute_new_loglik(edge_ns[i], whichs[i], true);
            cache.commit_staged_nni(/*sync_outside_cache=*/true);
        }
    }
    return Rcpp::DataFrame::create(
        Rcpp::Named("edge_n") = edge_ns,
        Rcpp::Named("which") = whichs,
        Rcpp::Named("old_loglik") = old_ll,
        Rcpp::Named("fast_loglik") = fast_ll);
}

// --------------------------------------------------------------------------
// Worker struct that scores multiple trees in parallel.
// Each worker processes a subset of trees from the input list.
struct ScoreTreesWorker : public Worker {
    // Inputs are passed by const reference.
    const std::vector<arma::Col<int>>& trees;
    const std::vector< std::vector<double> >& logP;
    const std::vector<double>& logA;
    
    // Output: scores for each tree
    RVector<double> scores;
    
    // Constructor.
    ScoreTreesWorker(const std::vector<arma::Col<int>>& trees,
                     const std::vector< std::vector<double> >& logP,
                     const std::vector<double>& logA,
                     NumericVector scores)
      : trees(trees), logP(logP), logA(logA), scores(scores) {}
    
    // Operator() for processing tree indices [begin, end)
    void operator()(std::size_t begin, std::size_t end) {
        // Each iteration scores one tree.
        for (std::size_t i = begin; i < end; i++) {
            scores[i] = score_tree_bp_vec(trees[i], logP, logA);
        }
    }
};

// --------------------------------------------------------------------------
// Parallel wrapper: scores multiple trees in parallel.
// Parameters:
//   trees: vector of edge matrices (each arma::Col<int>) in column-major order.
//   logP: list of flattened likelihood matrices (each in row-major order).
//   logA: flattened transition matrix (row-major order).
// Returns a vector of scores (one per tree).
// [[Rcpp::export]]
NumericVector score_trees_parallel(const std::vector<arma::Col<int>>& trees,
                                   const std::vector< std::vector<double> >& logP,
                                   const std::vector<double>& logA) {
    
    int n_trees = trees.size();
    
    // Prepare the output vector to hold scores for all trees.
    NumericVector scores(n_trees);
    
    // Create the worker that will score trees in parallel.
    ScoreTreesWorker worker(trees, logP, logA, scores);
    
    // Launch parallelFor over tree indices [0, n_trees).
    parallelFor(0, n_trees, worker);
    
    return scores;
}


// E: Edge matrix (each row is a (parent, child) pair, 1-indexed from R) provided as an arma::Col<int> in column-major order.
// logP_list: List of flattened likelihood matrices (each in row-major order)
// logA: Flattened transition matrix (row-major order)
// Computes:
//   - L: number of loci (length of logP_list),
//   - C: number of states (inferred from logA),
//   - n: number of nodes (inferred from the first likelihood matrix),
//   - m: number of edges (number of rows in the original edge matrix),
//   - root: parent's value from the last edge.
// [[Rcpp::export]]
double score_tree_bp_wrapper_multi(arma::Col<int> E,
                             const std::vector< std::vector<double> >& logP_list,
                             const std::vector< std::vector<double> >& logA_list) {
    // Compute number of loci.
    int L = logP_list.size();
    // Infer number of states from the transition matrix.
    int C = std::sqrt(logA_list[0].size());
    // Infer number of nodes from the first likelihood matrix.
    int n = logP_list[0].size() / C;
    // Compute m: number of edges.
    int m = E.n_elem / 2;

    // Adjust the edge matrix from 1-indexing (R) to 0-indexing (C++).
    E = E - 1;
    // Find the root
    int root = E(m - 1);

    double logZ = 0.0;
    for (int l = 0; l < L; l++) {
        logZ += score_tree_bp(E, logP_list[l], logA_list[l], n, C, m, root);
    }
    return logZ;
}


struct score_neighbours: public Worker {

    // original tree
    const arma::Col<int> E;
    const std::vector<std::vector<double>> logP;
    const std::vector<double> logA;
    RVector<double> scores;

    // initialize with source and destination
    score_neighbours(const arma::Col<int> E, const std::vector<std::vector<double>> logP, const std::vector<double> logA, NumericVector scores): 
        E(E), logP(logP), logA(logA), scores(scores) {}

    void operator()(std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; i++) {
            std::vector<arma::Col<int>> Ep = nnin_cpp(E, i+1);
            scores[2*i] = score_tree_bp_vec(Ep[0], logP, logA);
            scores[2*i+1] = score_tree_bp_vec(Ep[1], logP, logA);
        }
    }
};

// Cached variant: efficiently scores NNI neighbours using NNICache deltas.
struct score_neighbours_cached: public Worker {
	const NNICache* cache; // read-only cache (shared across threads)
	double base_ll;        // current total log-likelihood
	RVector<double> scores;

	score_neighbours_cached(const NNICache* cache, NumericVector scores)
		: cache(cache), base_ll(cache->total_loglik()), scores(scores) {}

	void operator()(std::size_t begin, std::size_t end) {
		for (std::size_t i = begin; i < end; ++i) {
			const int edge_n = static_cast<int>(i) + 1; // 1-indexed internal-edge id
            
            double ll0 = cache->compute_new_loglik(edge_n, 0);
            double ll1 = cache->compute_new_loglik(edge_n, 1);
            
			scores[2*i]   = ll0;
			scores[2*i+1] = ll1;
		}
	}
};

// [[Rcpp::export]]
NumericVector nni_cpp_parallel_cached(arma::Col<int> E,
	const Rcpp::List& logP,
	const std::vector<double>& logA) {
	// Build a fresh cache for this tree, reading logP in place
	std::vector<Rcpp::NumericVector> logP_keep;
	const LogPView logP_view(logP, logP_keep);
	NNICache cache(E, make_nni_data(logP_view, logA, E));

	// Number of internal edges (same formula as the original function)
	int n = E.n_elem / 4 - 1;
	NumericVector scores(2 * n);

	// Parallel evaluation of all 2*n neighbors using cached deltas
	score_neighbours_cached worker(&cache, scores);
	parallelFor(0, n, worker);
	return scores;
}

struct score_neighbours_multi: public Worker {

    // original tree
    const arma::Col<int> E;
    const std::vector<std::vector<double>> logP;
    const std::vector<std::vector<double>> logA;
    RVector<double> scores;

    // initialize with source and destination
    score_neighbours_multi(const arma::Col<int> E, const std::vector<std::vector<double>> logP, const std::vector<std::vector<double>> logA, NumericVector scores): 
        E(E), logP(logP), logA(logA), scores(scores) {}

    void operator()(std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; i++) {
            std::vector<arma::Col<int>> Ep = nnin_cpp(E, i+1);
            scores[2*i] = score_tree_bp_wrapper_multi(Ep[0], logP, logA);
            scores[2*i+1] = score_tree_bp_wrapper_multi(Ep[1], logP, logA);
        }
    }
};

// [[Rcpp::export]]
NumericVector nni_cpp_parallel_multi(arma::Col<int> E, const std::vector<std::vector<double>> logP, const std::vector<std::vector<double>> logA) {

    E = reorderRcpp(E);

    int n = E.n_elem / 4 - 1;

    NumericVector scores(2*n);

    score_neighbours_multi score_neighbours_multi(E, logP, logA, scores);

    parallelFor(0, n, score_neighbours_multi);

    return scores;

}

/////////////////////////////////////// MCMC ////////////////////////////////////////

// Thread-safe variant: no R objects, no XPtr, safe inside RcppParallel workers.
// [[Rcpp::export]]
std::vector<arma::Col<int>> tree_mcmc_cpp_cached_threadsafe(
	arma::Col<int> E,
	const std::vector< std::vector<double> >& logP,
	const std::vector<double>& logA,
    int max_iter = 100, int seed = -1, bool reorder = true) {

	// Number of internal edges (unchanged by reordering)
	const int n = static_cast<int>(E.n_elem / 4) - 1;

	// Build cache locally (constructor reorders and 0-indexes internally)
	NNICache cache(E, logP, logA, reorder);

    std::vector<arma::Col<int>> tree_list(static_cast<size_t>(max_iter) + 1);

    // Starting log-likelihood and tree
    double l_0 = cache.total_loglik();
    tree_list[0] = cache.E + 1; // back to 1-indexed

	// RNG
	std::mt19937 gen;
	if (seed == -1) {
		std::random_device rd;
		gen.seed(rd());
	} else {
		gen.seed(seed);
	}
	std::uniform_int_distribution<> dis1(1, n);
	std::uniform_int_distribution<> dis2(0, 1);
	std::uniform_real_distribution<> dis3(0.0, 1.0);

    for (int i = 0; i < max_iter; ++i) {
		// propose: pick internal edge and which swap (0/1)
		const int r1 = dis1(gen);
		const int r2 = dis2(gen);

        // local log-likelihood delta using cached messages
        double new_ll = cache.compute_new_loglik(r1, r2, true);
        double dl;
        if (l_0 == -std::numeric_limits<double>::infinity()) {
             if (new_ll > -std::numeric_limits<double>::infinity()) dl = std::numeric_limits<double>::infinity();
             else dl = 0.0;
        } else {
             dl = new_ll - l_0;
        }

		// accept using log form (stable)
        if (std::log(dis3(gen)) < dl) {
            cache.commit_staged_nni();
            l_0 = new_ll;
		} else {
			cache.discard_staged_nni();
		}

        // store current tree (1-indexed)
        tree_list[static_cast<size_t>(i) + 1] = cache.E + 1;
	}

	return tree_list;
}

// Benchmark-only twin of tree_mcmc_cpp_cached_threadsafe using the lazy
// G-cache evaluation path instead of the O(depth) root walk. A rejected
// proposal only needs compute_new_loglik_fast (O(1) amortized, no F
// update) -- the walk baseline always pays is skipped entirely. An
// accepted proposal still needs the real O(depth) walk regardless of how
// it was evaluated, since F must be correctly updated either way; this
// re-stages via compute_new_loglik and commits with sync_outside_cache =
// true (O(depth)+4 cheap dirty marks, not the eager O(subtree) rebuild
// NNI_CACHE_BIDIRECTIONAL_NOTES.md found to be a net loss). Not used by
// any production driver -- exists to measure whether this design is
// actually faster than the baseline before deciding whether to wire it in.
// Thread-safe single-chain sampler on shared, prebuilt data (no R API).
std::vector<arma::Col<int>> tree_mcmc_fast_impl(
	const arma::Col<int>& E,
	const std::shared_ptr<const NNIData>& data,
    int max_iter, int seed, bool reorder) {

	const int n = static_cast<int>(E.n_elem / 4) - 1;
	NNICache cache(E, data, reorder);

    std::vector<arma::Col<int>> tree_list(static_cast<size_t>(max_iter) + 1);
    double l_0 = cache.total_loglik();
    tree_list[0] = cache.E + 1;

	std::mt19937 gen;
	if (seed == -1) {
		std::random_device rd;
		gen.seed(rd());
	} else {
		gen.seed(seed);
	}
	std::uniform_int_distribution<> dis1(1, n);
	std::uniform_int_distribution<> dis2(0, 1);
	std::uniform_real_distribution<> dis3(0.0, 1.0);

    for (int i = 0; i < max_iter; ++i) {
		const int r1 = dis1(gen);
		const int r2 = dis2(gen);

        double new_ll = cache.compute_new_loglik_fast(r1, r2);
        double dl;
        if (l_0 == -std::numeric_limits<double>::infinity()) {
             if (new_ll > -std::numeric_limits<double>::infinity()) dl = std::numeric_limits<double>::infinity();
             else dl = 0.0;
        } else {
             dl = new_ll - l_0;
        }

        if (std::log(dis3(gen)) < dl) {
            cache.commit_fast(new_ll);
            l_0 = new_ll;
		} else {
			// compute_new_loglik_fast's fast_staged_* is simply left
			// unused; nothing needs discarding.
		}

        tree_list[static_cast<size_t>(i) + 1] = cache.E + 1;
	}

	return tree_list;
}

// [[Rcpp::export]]
std::vector<arma::Col<int>> tree_mcmc_cpp_cached_threadsafe_fast(
	arma::Col<int> E,
	const std::vector< std::vector<double> >& logP,
	const std::vector<double>& logA,
    int max_iter = 100, int seed = -1, bool reorder = true) {
	return tree_mcmc_fast_impl(E, make_nni_data(LogPView(logP), logA, E), max_iter, seed, reorder);
}

struct SeededTreeChainWorker : public Worker {
    const std::vector< arma::Col<int> >& start_edges;
    const std::shared_ptr<const NNIData>& data;
    const std::vector<int>& max_iter_vec;
    const std::vector<int>& seeds;
    std::vector< std::vector<arma::Col<int>> >& chain_results;

    SeededTreeChainWorker(const std::vector< arma::Col<int> >& start_edges,
                      const std::shared_ptr<const NNIData>& data,
                      const std::vector<int>& max_iter_vec,
                      const std::vector<int>& seeds,
                      std::vector< std::vector<arma::Col<int>> >& chain_results)
        : start_edges(start_edges), data(data),
          max_iter_vec(max_iter_vec), seeds(seeds), chain_results(chain_results) {}

    void operator()(std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            // Validated bit-identical to tree_mcmc_cpp_cached_threadsafe
            // (the O(depth) baseline, kept as-is and unused in production
            // from here on) -- see NNI_CACHE_BIDIRECTIONAL_NOTES.md.
            chain_results[i] = tree_mcmc_fast_impl(start_edges[i], data, max_iter_vec[i], seeds[i], false);
        }
    }
};

// All chains share one NNIData (emissions, tip messages), built once here;
// each chain's cache then holds only its own internal-node F/G.
std::vector< std::vector<arma::Col<int>> > tree_mcmc_parallel_seeded_impl(std::vector< arma::Col<int> > start_edges,
    const std::shared_ptr<const NNIData>& data,
    const std::vector<int>& max_iter_vec,
    const std::vector<int>& seeds) {

    const std::size_t nchains = start_edges.size();
    if (max_iter_vec.size() != nchains || seeds.size() != nchains) {
        stop("start_edges, max_iter_vec, and seeds must have the same length");
    }

    for (std::size_t i = 0; i < nchains; ++i) {
        start_edges[i] = reorderRcpp(start_edges[i]);
    }

    std::vector< std::vector<arma::Col<int>> > chain_results(nchains);

    SeededTreeChainWorker worker(start_edges, data, max_iter_vec, seeds, chain_results);
    parallelFor(0, static_cast<std::size_t>(nchains), worker);

    return chain_results;
}

// [[Rcpp::export]]
std::vector< std::vector<arma::Col<int>> > tree_mcmc_parallel_seeded(std::vector< arma::Col<int> > start_edges,
    const Rcpp::List& logP,
    const std::vector<double>& logA,
    const std::vector<int>& max_iter_vec,
    const std::vector<int>& seeds) {
    if (start_edges.empty()) stop("start_edges must be non-empty");
    std::vector<Rcpp::NumericVector> logP_keep;
    const LogPView logP_view(logP, logP_keep);
    const std::shared_ptr<const NNIData> data = make_nni_data(logP_view, logA, start_edges[0]);
    return tree_mcmc_parallel_seeded_impl(std::move(start_edges), data, max_iter_vec, seeds);
}

struct MC3ChainResult {
    std::vector<arma::Col<int>> cold_trace;
    std::vector<arma::Col<int>> final_states;
    std::vector<int> swap_attempts;
    std::vector<int> swap_accepts;
};

MC3ChainResult tree_mc3_cpp_cached_threadsafe(
    const std::vector<arma::Col<int>>& start_edges,
    const std::shared_ptr<const NNIData>& data,
    int max_iter,
    int seed,
    const std::vector<double>& temperatures,
    int swap_interval) {

    const std::size_t ntemps = temperatures.size();
    if (ntemps == 0 || start_edges.size() != ntemps) {
        stop("start_edges and temperatures must have the same positive length");
    }
    if (max_iter < 0) stop("max_iter must be non-negative");
    if (swap_interval < 1) stop("swap_interval must be positive");
    if (std::abs(temperatures[0] - 1.0) > 1e-12) {
        stop("The first MC3 temperature must be 1");
    }
    for (std::size_t t = 0; t < ntemps; ++t) {
        if (!std::isfinite(temperatures[t]) || temperatures[t] < 1.0 ||
            (t > 0 && temperatures[t] <= temperatures[t - 1])) {
            stop("MC3 temperatures must be finite, start at 1, and strictly increase");
        }
    }

    const int n = static_cast<int>(start_edges[0].n_elem / 4) - 1;
    if (n < 1) stop("MC3 requires a tree with at least one internal edge");

    std::vector<std::unique_ptr<NNICache>> caches;
    caches.reserve(ntemps);
    std::vector<double> loglik(ntemps);
    for (std::size_t t = 0; t < ntemps; ++t) {
        caches.emplace_back(new NNICache(start_edges[t], data, false));
        loglik[t] = caches[t]->total_loglik();
    }

    MC3ChainResult result;
    result.cold_trace.resize(static_cast<std::size_t>(max_iter) + 1);
    result.cold_trace[0] = caches[0]->E + 1;
    result.swap_attempts.assign(ntemps > 0 ? ntemps - 1 : 0, 0);
    result.swap_accepts.assign(ntemps > 0 ? ntemps - 1 : 0, 0);

    std::mt19937 gen;
    if (seed == -1) {
        std::random_device rd;
        gen.seed(rd());
    } else {
        gen.seed(seed);
    }
    std::uniform_int_distribution<> edge_dist(1, n);
    std::uniform_int_distribution<> move_dist(0, 1);
    std::uniform_real_distribution<> uniform(0.0, 1.0);
    std::uniform_int_distribution<> pair_dist(0, ntemps > 1 ? static_cast<int>(ntemps) - 2 : 0);

    for (int iter = 0; iter < max_iter; ++iter) {
        for (std::size_t t = 0; t < ntemps; ++t) {
            const int edge_n = edge_dist(gen);
            const int which = move_dist(gen);
            const double new_ll = caches[t]->compute_new_loglik(edge_n, which, true);
            double delta;
            if (loglik[t] == -std::numeric_limits<double>::infinity()) {
                delta = new_ll > -std::numeric_limits<double>::infinity()
                    ? std::numeric_limits<double>::infinity() : 0.0;
            } else {
                delta = (new_ll - loglik[t]) / temperatures[t];
            }
            if (std::log(uniform(gen)) < delta) {
                caches[t]->commit_staged_nni();
                loglik[t] = new_ll;
            } else {
                caches[t]->discard_staged_nni();
            }
        }

        if (ntemps > 1 && (iter + 1) % swap_interval == 0) {
            const int pair = pair_dist(gen);
            const int next = pair + 1;
            const double beta_i = 1.0 / temperatures[static_cast<std::size_t>(pair)];
            const double beta_j = 1.0 / temperatures[static_cast<std::size_t>(next)];
            const double log_alpha = (beta_i - beta_j) *
                (loglik[static_cast<std::size_t>(next)] - loglik[static_cast<std::size_t>(pair)]);
            result.swap_attempts[static_cast<std::size_t>(pair)]++;
            if (std::log(uniform(gen)) < log_alpha) {
                std::swap(caches[static_cast<std::size_t>(pair)], caches[static_cast<std::size_t>(next)]);
                std::swap(loglik[static_cast<std::size_t>(pair)], loglik[static_cast<std::size_t>(next)]);
                result.swap_accepts[static_cast<std::size_t>(pair)]++;
            }
        }
        result.cold_trace[static_cast<std::size_t>(iter) + 1] = caches[0]->E + 1;
    }

    result.final_states.resize(ntemps);
    for (std::size_t t = 0; t < ntemps; ++t) {
        result.final_states[t] = caches[t]->E + 1;
    }
    return result;
}

struct SeededMC3Worker : public Worker {
    const std::vector<std::vector<arma::Col<int>>>& start_edges;
    const std::shared_ptr<const NNIData>& data;
    const std::vector<int>& max_iter_vec;
    const std::vector<int>& seeds;
    const std::vector<double>& temperatures;
    int swap_interval;
    std::vector<MC3ChainResult>& results;

    SeededMC3Worker(
        const std::vector<std::vector<arma::Col<int>>>& start_edges,
        const std::shared_ptr<const NNIData>& data,
        const std::vector<int>& max_iter_vec,
        const std::vector<int>& seeds,
        const std::vector<double>& temperatures,
        int swap_interval,
        std::vector<MC3ChainResult>& results)
        : start_edges(start_edges), data(data), max_iter_vec(max_iter_vec),
          seeds(seeds), temperatures(temperatures), swap_interval(swap_interval), results(results) {}

    void operator()(std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            results[i] = tree_mc3_cpp_cached_threadsafe(
                start_edges[i], data, max_iter_vec[i], seeds[i], temperatures, swap_interval);
        }
    }
};

// [[Rcpp::export]]
List tree_mc3_parallel_seeded_serial(
    std::vector<std::vector<arma::Col<int>>> start_edges,
    const Rcpp::List& logP,
    const std::vector<double>& logA,
    const std::vector<int>& max_iter_vec,
    const std::vector<int>& seeds,
    const std::vector<double>& temperatures,
    int swap_interval = 10) {

    const std::size_t nchains = start_edges.size();
    if (nchains == 0 || max_iter_vec.size() != nchains || seeds.size() != nchains) {
        stop("start_edges, max_iter_vec, and seeds must have the same positive length");
    }
    if (temperatures.empty() || std::abs(temperatures[0] - 1.0) > 1e-12) {
        stop("MC3 temperatures must start at 1");
    }
    if (swap_interval < 1) stop("swap_interval must be positive");
    for (std::size_t t = 0; t < temperatures.size(); ++t) {
        if (!std::isfinite(temperatures[t]) || temperatures[t] < 1.0 ||
            (t > 0 && temperatures[t] <= temperatures[t - 1])) {
            stop("MC3 temperatures must be finite, start at 1, and strictly increase");
        }
    }
    for (std::size_t i = 0; i < nchains; ++i) {
        if (max_iter_vec[i] < 0) stop("max_iter_vec values must be non-negative");
        if (start_edges[i].size() != temperatures.size()) {
            stop("Each MC3 ensemble must have one start state per temperature");
        }
        for (std::size_t t = 0; t < start_edges[i].size(); ++t) {
            start_edges[i][t] = reorderRcpp(start_edges[i][t]);
        }
    }

    std::vector<Rcpp::NumericVector> logP_keep;
    const LogPView logP_view(logP, logP_keep);
    const std::shared_ptr<const NNIData> data = make_nni_data(logP_view, logA, start_edges[0][0]);
    std::vector<MC3ChainResult> results(nchains);
    SeededMC3Worker worker(
        start_edges, data, max_iter_vec, seeds, temperatures, swap_interval, results);
    parallelFor(0, nchains, worker);

    List traces(nchains);
    List final_states(nchains);
    IntegerMatrix attempts(nchains, temperatures.size() > 0 ? temperatures.size() - 1 : 0);
    IntegerMatrix accepts(nchains, temperatures.size() > 0 ? temperatures.size() - 1 : 0);
    for (std::size_t i = 0; i < nchains; ++i) {
        traces[i] = wrap(results[i].cold_trace);
        final_states[i] = wrap(results[i].final_states);
        for (std::size_t p = 0; p < results[i].swap_attempts.size(); ++p) {
            attempts(i, p) = results[i].swap_attempts[p];
            accepts(i, p) = results[i].swap_accepts[p];
        }
    }
    return List::create(
        _["traces"] = traces,
        _["final_states"] = final_states,
        _["swap_attempts"] = attempts,
        _["swap_accepts"] = accepts,
        _["temperatures"] = temperatures);
}

struct MC3CacheInitWorker : public Worker {
    const std::vector<std::vector<arma::Col<int>>>& start_edges;
    const std::shared_ptr<const NNIData>& data;
    std::size_t ntemps;
    std::vector<std::unique_ptr<NNICache>>& caches;
    std::vector<double>& loglik;

    MC3CacheInitWorker(
        const std::vector<std::vector<arma::Col<int>>>& start_edges,
        const std::shared_ptr<const NNIData>& data,
        std::size_t ntemps,
        std::vector<std::unique_ptr<NNICache>>& caches,
        std::vector<double>& loglik)
        : start_edges(start_edges), data(data), ntemps(ntemps),
          caches(caches), loglik(loglik) {}

    void operator()(std::size_t begin, std::size_t end) {
        for (std::size_t task = begin; task < end; ++task) {
            const std::size_t ensemble = task / ntemps;
            const std::size_t temperature = task % ntemps;
            caches[task].reset(new NNICache(
                start_edges[ensemble][temperature], data, false));
            loglik[task] = caches[task]->total_loglik();
        }
    }
};

struct MC3UpdateWorker : public Worker {
    std::size_t ntemps;
    int n_internal_edges;
    int block_start;
    int block_end;
    const std::vector<int>& max_iter_vec;
    const std::vector<double>& temperatures;
    std::vector<std::unique_ptr<NNICache>>& caches;
    std::vector<double>& loglik;
    std::vector<std::mt19937>& rngs;
    std::vector<std::vector<arma::Col<int>>>& cold_traces;

    MC3UpdateWorker(
        std::size_t ntemps,
        int n_internal_edges,
        int block_start,
        int block_end,
        const std::vector<int>& max_iter_vec,
        const std::vector<double>& temperatures,
        std::vector<std::unique_ptr<NNICache>>& caches,
        std::vector<double>& loglik,
        std::vector<std::mt19937>& rngs,
        std::vector<std::vector<arma::Col<int>>>& cold_traces)
        : ntemps(ntemps), n_internal_edges(n_internal_edges),
          block_start(block_start), block_end(block_end),
          max_iter_vec(max_iter_vec), temperatures(temperatures), caches(caches),
          loglik(loglik), rngs(rngs), cold_traces(cold_traces) {}

    void operator()(std::size_t begin, std::size_t end) {
        for (std::size_t task = begin; task < end; ++task) {
            const std::size_t ensemble = task / ntemps;
            const std::size_t temperature = task % ntemps;
            const int final_iter = std::min(block_end, max_iter_vec[ensemble]);
            if (block_start >= final_iter) continue;

            std::mt19937& gen = rngs[task];
            std::uniform_int_distribution<> edge_dist(1, n_internal_edges);
            std::uniform_int_distribution<> move_dist(0, 1);
            std::uniform_real_distribution<> uniform(0.0, 1.0);
            for (int iter = block_start; iter < final_iter; ++iter) {
                const int edge_n = edge_dist(gen);
                const int which = move_dist(gen);
                // Validated bit-identical to the O(depth)
                // compute_new_loglik/commit_staged_nni baseline this
                // replaces -- see NNI_CACHE_BIDIRECTIONAL_NOTES.md.
                const double new_ll = caches[task]->compute_new_loglik_fast(edge_n, which);
                double delta;
                if (loglik[task] == -std::numeric_limits<double>::infinity()) {
                    delta = new_ll > -std::numeric_limits<double>::infinity()
                        ? std::numeric_limits<double>::infinity() : 0.0;
                } else {
                    delta = (new_ll - loglik[task]) / temperatures[temperature];
                }
                if (std::log(uniform(gen)) < delta) {
                    caches[task]->commit_fast(new_ll);
                    loglik[task] = new_ll;
                } else {
                    // compute_new_loglik_fast doesn't stage anything
                    // requiring cleanup on reject.
                }
                if (temperature == 0) {
                    cold_traces[ensemble][static_cast<std::size_t>(iter) + 1] =
                        caches[task]->E + 1;
                }
            }
        }
    }
};

List tree_mc3_parallel_seeded_impl(
    std::vector<std::vector<arma::Col<int>>> start_edges,
    const Rcpp::List& logP,
    const std::vector<double>& logA,
    const std::vector<int>& max_iter_vec,
    const std::vector<int>& seeds,
    const std::vector<double>& temperatures,
    int swap_interval,
    bool deterministic_even_odd,
    int deo_phase) {

    const std::size_t nchains = start_edges.size();
    const std::size_t ntemps = temperatures.size();
    if (nchains == 0 || max_iter_vec.size() != nchains || seeds.size() != nchains) {
        stop("start_edges, max_iter_vec, and seeds must have the same positive length");
    }
    if (ntemps == 0 || std::abs(temperatures[0] - 1.0) > 1e-12) {
        stop("MC3 temperatures must start at 1");
    }
    if (swap_interval < 1) stop("swap_interval must be positive");
    if (deo_phase != 0 && deo_phase != 1) stop("deo_phase must be 0 or 1");
    for (std::size_t temperature = 0; temperature < ntemps; ++temperature) {
        if (!std::isfinite(temperatures[temperature]) || temperatures[temperature] < 1.0 ||
            (temperature > 0 && temperatures[temperature] <= temperatures[temperature - 1])) {
            stop("MC3 temperatures must be finite, start at 1, and strictly increase");
        }
    }
    for (std::size_t ensemble = 0; ensemble < nchains; ++ensemble) {
        if (max_iter_vec[ensemble] < 0) stop("max_iter_vec values must be non-negative");
        if (start_edges[ensemble].size() != ntemps) {
            stop("Each MC3 ensemble must have one start state per temperature");
        }
    }

    // One shared NNIData for every (ensemble, temperature) cache.
    std::vector<Rcpp::NumericVector> logP_keep;
    const LogPView logP_view(logP, logP_keep);
    const std::shared_ptr<const NNIData> data = make_nni_data(logP_view, logA, start_edges[0][0]);

    // A one-temperature ensemble is ordinary MCMC, including its exact seed
    // stream and output, rather than a special coupled-sampler approximation.
    if (ntemps == 1) {
        std::vector<arma::Col<int>> ordinary_starts(nchains);
        for (std::size_t ensemble = 0; ensemble < nchains; ++ensemble) {
            ordinary_starts[ensemble] = start_edges[ensemble][0];
        }
        const std::vector<std::vector<arma::Col<int>>> ordinary_traces =
            tree_mcmc_parallel_seeded_impl(ordinary_starts, data, max_iter_vec, seeds);
        List traces(nchains);
        List final_states(nchains);
        for (std::size_t ensemble = 0; ensemble < nchains; ++ensemble) {
            traces[ensemble] = wrap(ordinary_traces[ensemble]);
            final_states[ensemble] = List::create(wrap(ordinary_traces[ensemble].back()));
        }
        return List::create(
            _["traces"] = traces,
            _["final_states"] = final_states,
            _["swap_attempts"] = IntegerMatrix(nchains, 0),
            _["swap_accepts"] = IntegerMatrix(nchains, 0),
            _["temperatures"] = temperatures);
    }

    for (std::size_t ensemble = 0; ensemble < nchains; ++ensemble) {
        for (std::size_t temperature = 0; temperature < ntemps; ++temperature) {
            start_edges[ensemble][temperature] = reorderRcpp(start_edges[ensemble][temperature]);
        }
    }
    const int n_internal_edges = static_cast<int>(start_edges[0][0].n_elem / 4) - 1;
    if (n_internal_edges < 1) stop("MC3 requires a tree with at least one internal edge");

    const std::size_t ntasks = nchains * ntemps;
    std::vector<std::unique_ptr<NNICache>> caches(ntasks);
    std::vector<double> loglik(ntasks);
    MC3CacheInitWorker init_worker(start_edges, data, ntemps, caches, loglik);
    parallelFor(0, ntasks, init_worker);

    std::vector<std::mt19937> rngs(ntasks);
    std::vector<std::mt19937> swap_rngs(nchains);
    std::random_device random_device;
    for (std::size_t ensemble = 0; ensemble < nchains; ++ensemble) {
        const std::uint32_t base_seed = seeds[ensemble] == -1
            ? random_device() : static_cast<std::uint32_t>(seeds[ensemble]);
        for (std::size_t temperature = 0; temperature < ntemps; ++temperature) {
            std::seed_seq stream_seed{
                base_seed,
                static_cast<std::uint32_t>(ensemble),
                static_cast<std::uint32_t>(temperature),
                UINT32_C(0x4d43334d)};
            rngs[ensemble * ntemps + temperature].seed(stream_seed);
        }
        std::seed_seq swap_seed{
            base_seed,
            static_cast<std::uint32_t>(ensemble),
            static_cast<std::uint32_t>(ntemps),
            UINT32_C(0x53574150)};
        swap_rngs[ensemble].seed(swap_seed);
    }

    std::vector<std::vector<arma::Col<int>>> cold_traces(nchains);
    int longest_chain = 0;
    for (std::size_t ensemble = 0; ensemble < nchains; ++ensemble) {
        cold_traces[ensemble].resize(static_cast<std::size_t>(max_iter_vec[ensemble]) + 1);
        cold_traces[ensemble][0] = caches[ensemble * ntemps]->E + 1;
        longest_chain = std::max(longest_chain, max_iter_vec[ensemble]);
    }
    std::vector<int> swap_attempts(nchains * (ntemps - 1), 0);
    std::vector<int> swap_accepts(nchains * (ntemps - 1), 0);

    for (int block_start = 0; block_start < longest_chain; block_start += swap_interval) {
        const int block_end = std::min(block_start + swap_interval, longest_chain);
        MC3UpdateWorker update_worker(
            ntemps, n_internal_edges, block_start, block_end, max_iter_vec,
            temperatures, caches, loglik, rngs, cold_traces);
        // Synchronous return from parallelFor is the pre-swap barrier.
        parallelFor(0, ntasks, update_worker);

        const int swap_boundary = block_start + swap_interval;
        if (swap_boundary <= longest_chain) {
            // Updates have reached the barrier. Swaps are tiny and ensembles
            // are independent, so handle them directly instead of launching a
            // second task arena at every swap interval.
            for (std::size_t ensemble = 0; ensemble < nchains; ++ensemble) {
                if (max_iter_vec[ensemble] < swap_boundary) continue;
                std::mt19937& gen = swap_rngs[ensemble];
                std::uniform_real_distribution<> uniform(0.0, 1.0);
                const auto attempt_swap = [&](int pair) {
                    const int next = pair + 1;
                    const std::size_t first_task =
                        ensemble * ntemps + static_cast<std::size_t>(pair);
                    const std::size_t second_task = first_task + 1;
                    const double beta_i = 1.0 / temperatures[static_cast<std::size_t>(pair)];
                    const double beta_j = 1.0 / temperatures[static_cast<std::size_t>(next)];
                    const double log_alpha = (beta_i - beta_j) *
                        (loglik[second_task] - loglik[first_task]);
                    const std::size_t stat_index = ensemble * (ntemps - 1) +
                        static_cast<std::size_t>(pair);
                    swap_attempts[stat_index]++;
                    if (std::log(uniform(gen)) < log_alpha) {
                        std::swap(caches[first_task], caches[second_task]);
                        std::swap(loglik[first_task], loglik[second_task]);
                        swap_accepts[stat_index]++;
                    }
                };

                if (deterministic_even_odd) {
                    // Deterministic even-odd (DEO) non-overlapping exchange:
                    // (0,1),(2,3),... at the first barrier, then
                    // (1,2),(3,4),... at the next. Every adjacent pair gets a
                    // regular opportunity without attempting overlapping
                    // swaps within one barrier.
                    const int parity =
                        (deo_phase + block_start / swap_interval) % 2;
                    for (int pair = parity;
                         pair < static_cast<int>(ntemps) - 1;
                         pair += 2) {
                        attempt_swap(pair);
                    }
                } else {
                    std::uniform_int_distribution<> pair_dist(
                        0, static_cast<int>(ntemps) - 2);
                    attempt_swap(pair_dist(gen));
                }
                // The serial implementation records the cold state after a swap.
                cold_traces[ensemble][static_cast<std::size_t>(swap_boundary)] =
                    caches[ensemble * ntemps]->E + 1;
            }
        }
    }

    List traces(nchains);
    List final_states(nchains);
    IntegerMatrix attempts(nchains, ntemps - 1);
    IntegerMatrix accepts(nchains, ntemps - 1);
    for (std::size_t ensemble = 0; ensemble < nchains; ++ensemble) {
        traces[ensemble] = wrap(cold_traces[ensemble]);
        List ensemble_states(ntemps);
        for (std::size_t temperature = 0; temperature < ntemps; ++temperature) {
            ensemble_states[temperature] = wrap(caches[ensemble * ntemps + temperature]->E + 1);
        }
        final_states[ensemble] = ensemble_states;
        for (std::size_t pair = 0; pair < ntemps - 1; ++pair) {
            const std::size_t stat_index = ensemble * (ntemps - 1) + pair;
            attempts(ensemble, pair) = swap_attempts[stat_index];
            accepts(ensemble, pair) = swap_accepts[stat_index];
        }
    }
    return List::create(
        _["traces"] = traces,
        _["final_states"] = final_states,
        _["swap_attempts"] = attempts,
        _["swap_accepts"] = accepts,
        _["temperatures"] = temperatures);
}

// [[Rcpp::export]]
List tree_mc3_parallel_seeded(
    std::vector<std::vector<arma::Col<int>>> start_edges,
    const Rcpp::List& logP,
    const std::vector<double>& logA,
    const std::vector<int>& max_iter_vec,
    const std::vector<int>& seeds,
    const std::vector<double>& temperatures,
    int swap_interval = 10) {

    return tree_mc3_parallel_seeded_impl(
        start_edges, logP, logA, max_iter_vec, seeds, temperatures,
        swap_interval, false, 0);
}

// [[Rcpp::export]]
List tree_mc3_parallel_seeded_deo(
    std::vector<std::vector<arma::Col<int>>> start_edges,
    const Rcpp::List& logP,
    const std::vector<double>& logA,
    const std::vector<int>& max_iter_vec,
    const std::vector<int>& seeds,
    const std::vector<double>& temperatures,
    int swap_interval = 10,
    int deo_phase = 0) {

    return tree_mc3_parallel_seeded_impl(
        start_edges, logP, logA, max_iter_vec, seeds, temperatures,
        swap_interval, true, deo_phase);
}
