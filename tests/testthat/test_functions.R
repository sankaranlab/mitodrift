library(scistreer)

test_that("Small input works", {
    tree = run_scistree(P_small, verbose = F)
    expect_equal(round(tree$likelihood, 3), -1606.497)
})

test_that("Score tree works", {
    l = score_tree(tree_small, P_small)$l_tree
    expect_equal(round(l, 3), -1606.497)
})

test_that("Score tree C++ works", {
    tree_small = reorder(tree_small, order = 'postorder')
    l = score_tree_cpp(tree_small$edge, P_small)
    expect_equal(round(l, 3), -1606.497)
})

# test_that("Conversion between phylo and tree graph works", {
#     tree_small_new = to_phylo(annotate_tree(tree_small, P_small))
#     l0 = score_tree(to_phylo(gtree_small), P_small)$l_tree
#     l1 = score_tree(tree_small, P_small)$l_tree
# })

test_that("trim_tree_exp uses the number of tips as clade size", {
    # caterpillar tree with one clade of every size from 2 to 100
    tree <- ape::stree(100, type = "left")
    clade_sizes <- function(phy) sort(lengths(ape::prop.part(phy)))

    # no support except at the root: only clades of up to n_tip * tol = 5 tips stay
    tree$node.label <- c(1, rep(0, tree$Nnode - 1))
    expect_equal(clade_sizes(trim_tree_exp(tree, tol = 0.05)), c(2:5, 100))

    # support 0.5: clades of up to 10 tips stay
    tree$node.label <- c(1, rep(0.5, tree$Nnode - 1))
    expect_equal(clade_sizes(trim_tree_exp(tree, tol = 0.05)), c(2:10, 100))
})
