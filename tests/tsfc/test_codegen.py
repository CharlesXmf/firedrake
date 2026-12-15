import loopy as lp
import numpy
import pytest

from gem import gem
import tsfc.loopy
from tsfc import impero, impero_utils
from gem.gem import Index, Indexed, IndexSum, Product, Variable


def test_loop_fusion():
    i = Index()
    j = Index()
    Ri = Indexed(Variable('R', (6,)), (i,))

    def make_expression(i, j):
        A = Variable('A', (6,))
        s = IndexSum(Indexed(A, (j,)), (j,))
        return Product(Indexed(A, (i,)), s)

    e1 = make_expression(i, j)
    e2 = make_expression(i, i)

    def gencode(expr):
        impero_c = impero_utils.compile_gem([(Ri, expr)], (i, j))
        return impero_c.tree

    assert len(gencode(e1).children) == len(gencode(e2).children)


def test_jagged_index_codegen():
    n = 4
    extent = n + 1
    npts = 3
    ndof = (n + 1) * (n + 2) // 2

    rng = numpy.random.default_rng(7)
    # Zero the table outside the simplex lattice p + q <= n, and clamp the
    # Morton index table that gathers the coefficient there.
    p_, q_ = numpy.indices((extent, extent))
    inside = p_ + q_ <= n
    B = rng.random((extent, extent, npts)) * inside[..., None]
    morton = numpy.where(inside, (p_ + q_) * (p_ + q_ + 1) // 2 + q_, 0).astype(gem.uint_type)
    c = rng.random(ndof)

    i = Index(name="i", extent=npts)
    p = Index(name="p", extent=extent)
    q = gem.JaggedIndex(name="q", extent=extent, parents=(p,))

    dof = gem.VariableIndex(Indexed(gem.Literal(morton, dtype=gem.uint_type), (p, q)))
    integrand = Product(Indexed(Variable("c", (ndof,)), (dof,)),
                        Indexed(gem.Literal(B), (p, q, i)))
    expr = IndexSum(integrand, (p, q))

    u = Variable("u", (npts,))
    impero_c = impero_utils.compile_gem([(Indexed(u, (i,)), expr)], (i, p, q))
    args = [lp.GlobalArg("u", dtype=numpy.float64, shape=(npts,)),
            lp.GlobalArg("c", dtype=numpy.float64, shape=(ndof,))]
    knl, _ = tsfc.loopy.generate(impero_c, args, numpy.float64)
    knl = knl.copy(target=lp.ExecutableCTarget())

    u_out = numpy.zeros(npts)
    knl(c=c, u=u_out)
    u_ref = numpy.tensordot(c[morton], B, axes=((0, 1), (0, 1)))
    assert numpy.allclose(u_out, u_ref, rtol=1e-14)


def test_componenttensor_on_simplex_lattice():
    # Read a row of the contraction after summing over the last axis.
    p = gem.JaggedIndex(extent=3)
    q = gem.JaggedIndex(extent=3, parents=(p,))
    i, j, k = gem.indices(3)
    values = numpy.arange(3 * 3 * 2 * 2, dtype=float).reshape(3, 3, 2, 2)
    rows = numpy.array([1, 0], dtype=gem.uint_type)
    total = IndexSum(gem.Literal(values)[p, q, i, j], (j,))
    table = gem.ComponentTensor(total, (i,))
    row = gem.VariableIndex(gem.Literal(rows, dtype=gem.uint_type)[k])
    result = Variable("result", (2, 3, 3))
    assignments = [(result[k, p, q], table[row])]
    impero_c = impero_utils.compile_gem(assignments, (k, p, q, i, j))
    args = [lp.GlobalArg("result", dtype=numpy.float64, shape=result.shape)]
    kernel, _ = tsfc.loopy.generate(impero_c, args, numpy.float64)
    kernel = kernel.copy(target=lp.ExecutableCTarget()).executor()

    output = numpy.zeros(result.shape)
    kernel(result=output)
    expected = values.sum(axis=-1).transpose(2, 0, 1)[rows]
    inside = numpy.indices(result.shape[1:]).sum(axis=0) < p.extent
    assert numpy.array_equal(output, inside * expected)


def test_componenttensor_sharing_uses_scalar_temporary():
    """Keep shared work inside a component tensor's value loop."""
    i = gem.Index(extent=3)
    j = gem.Index(extent=3)
    x = gem.Variable("x", (3,))
    result = gem.Variable("result", (3,))
    shared = 2 * gem.Indexed(x, (i,))
    positive = gem.ComponentTensor(shared + 1, (i,))
    negative = gem.ComponentTensor(shared - 1, (i,))
    expression = gem.Indexed(positive, (j,)) \
        + gem.Indexed(negative, (j,))

    impero_c = impero_utils.compile_gem(
        [(gem.Indexed(result, (j,)), expression)], (j,))

    assert shared in impero_c.temporaries
    assert impero_c.indices[shared] == ()


def test_place_declarations_counts_equal_impero_subtrees():
    """Equal Impero nodes are distinct occurrences in the loop tree."""
    expression = gem.Variable("a", ()) * gem.Variable("b", ())
    tree = impero.Block([
        impero.Evaluate(expression),
        impero.Evaluate(expression),
    ])
    temporaries = impero_utils.collect_temporaries(tree)

    indices = impero_utils.place_declarations(
        tree, temporaries, lambda node: node.free_indices)

    assert indices[expression] == ()


if __name__ == "__main__":
    import os
    import sys
    pytest.main(args=[os.path.abspath(__file__)] + sys.argv[1:])
