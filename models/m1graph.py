"""
implementation of 1st order Markov graph (M1Graph)

David Kappel
July 10th, 2025
"""
import torch


def max_depth(x):
    return int(torch.ceil(torch.log2(max(x))))


def get_depth(x, max_d=None):
    if max_d is None:
        max_d = max_depth(x)
    return torch.arange(1, max_d+1, dtype=int) @ torch.vstack([(x % 2**i == 2**(i-1)).to(int) for i in range(1, max_d+1)]) - 1


def get_parents(x, max_d=None):
    d = 2**get_depth(x, max_d)
    return (x - d, x + d)


def get_index(node):
    return node.index


class M1Node:
    """
    1st order Markov graph node.

    Attributes
    ----------
    left_parent : M1Node
        the left parent of the node, must be set through the initializer
    right_parent : M1Node or None
        the right parent of the node, must be set through set_right_parent method
    index : int
        the index of the node, denotes the position within the Markov chain
    depth : int
        the depth of the node within the graph
    children : list of M1Node
        list of child nodes, must be ordered, length must be divisible by two, first
        and last child node must be direct descendant (parent depth = child depth + 1),
        leaf nodes (depth = 0) must not have children
    previous : M1Node
        previous node in the Markov chain (previous index = index -1)
    left_model : neural network or None
        network used to forward input from left parent
    right_model : neural network or None
        network used to forward input from right parent
    """
    def __init__(self, left_parent, index, depth, left_model=None, right_model=None):
        self.left_parent = left_parent
        self.right_parent = None
        self.index = int(index)
        self.depth = int(depth)
        self.children = []
        self.previous = None
        self.left_model = left_model
        self.right_model = right_model
        if left_parent is not None:
            left_parent.add_child(self)
            if left_parent.index == index-1:
                self.previous = left_parent

    def validate(self, validate_children=True):
        """
        assert that node is correclty integrated in the graph, if validate_children is
        True validate will be called on all children of the node
        """
        assert self.left_parent is not None, "no left parent"
        assert self.right_parent is not None, "no right parent"
        assert self.previous is not None, "broken chain, no previous node set"
        assert self.left_parent.index < self.index, "left parent must be ranked before child nodes"
        assert self.right_parent.index > self.index, "right parent must be ranked after child nodes"
        assert self.previous.index == self.index-1, "broken chain, previous node has inconsistent index"
        assert all(self.children[i].index < self.children[i+1].index for i in range(len(self.children) - 1)), "child list not ordered"
        assert len(self.children) == 0 or self.depth != 0, "leaf nodes must not have children"
        if len(self.children) > 0 and validate_children:
            #assert len(self.children) % 2 == 0, "every node must have an even number of children"
            for child in self.children:
                assert child.left_parent == self or child.right_parent == self, "inconsistent child to parent relation"
                child.validate()
            self.children[0].depth == self.depth-1, "first child must be direct descendant"
            self.children[-1].depth == self.depth-1, "last child must be direct descendant"

    def set_right_parent(self, parent):
        """
        set right parent and add self to parent's children
        """
        self.right_parent = parent
        parent.add_child(self)

    def add_child(self, child):
        """
        add child to children list and link
        """
        assert self.depth != 0, "leaf nodes must not have children"
        assert self.depth > child.depth, "child node must be descendant"
        assert not any(c == child for c in self.children), "attempting duplicated child add"
        if child.index == self.index-1:
            self.previous = child
        if child.index > self.index:
            assert child.left_parent == self, "can't add child"
        else:
            child.right_parent = self
        self.children.append(child)
        self.children.sort(key=get_index)


class M1Graph:
    """
    1st order Markov graph. Creates the topology of the Bayesian network and
    initializes the nodes.

    Attributes
    ----------
    depth : int
        the depth of the graph, which will have 2**depth + 1 nodes
    nodes : list of node_class
        the list of nodes that consitutes the graph, ordered by index
    node_class : class
        class of nodes within the graph, must have M1Node signature
    left_leaning : bool
        if True, nodes with higher degree will be placed left
    """
    def __init__(self, depth, num_nodes=None, node_class=M1Node, left_leaning=True):
        assert isinstance(depth, int) and depth > 0, "depth must be an integer > 0"
        if num_nodes is None:
            num_nodes = 2**depth
        index = torch.arange(num_nodes+1)
        node_depth = torch.hstack([torch.IntTensor([depth]), get_depth(index[1:-1], max_d=depth), torch.IntTensor([depth])])
        left_parents, right_parents = get_parents(index[1:-1], max_d=depth)
        left_parents = left_parents.clip(0, num_nodes)
        right_parents = right_parents.clip(0, num_nodes)
        if left_leaning:
            node_depth = node_depth.flip(0)
            lps_flips = num_nodes - left_parents.flip(0)
            left_parents = num_nodes - right_parents.flip(0)
            right_parents = lps_flips
        self.depth = int(depth)
        self.nodes = [None]*len(index)
        self.node_class = node_class
        for i, d, l_pa in zip(index, node_depth, torch.hstack([torch.IntTensor([0]), left_parents, torch.IntTensor([num_nodes])])):
            self.nodes[i] = node_class(self.nodes[l_pa], i, d)

        root_node_id = None
        for i, r_pa in zip(index[1:-1], right_parents):
            if self.nodes[r_pa] is not None:
                self.nodes[i].set_right_parent(self.nodes[r_pa])
            if self.nodes[i].depth == depth-1:
                root_node_id = i
        self.root = self.nodes[root_node_id]
        self.root.validate()

    """
    perform forward pass through the graph
    """
    def forward_q(self, left_input, right_input):
        self.root.forward_q(left_input, right_input)


def test_m1graph(plot=False):
    """
    create and plot test graph
    """
    graph = M1Graph(7, num_nodes=120)

    print("done.")

    if plot:
        import matplotlib.pyplot as plt

        plot_m1graph(graph, plt.plot, "parents")
        plt.show()

        plot_m1graph(graph, plt.plot, "children")
        plt.show()

        plot_m1graph(graph, plt.plot, "chain")
        plt.show()
    else:
        def print_xy(x, y, style):
            if len(x) == 2:
                print("{}({:3d}, {:3d}) -> {}({:3d}, {:3d})".format("  "*(12-y[0]), x[0], y[0], "  "*(abs(y[0]-y[1])), x[1], y[1]))

        print("\nprint by parents:")
        plot_m1graph(graph, print_xy, "parents")
        print("\nprint by children:")
        plot_m1graph(graph, print_xy, "children")
        print("\nprint chain:")
        plot_m1graph(graph, print_xy, "chain")


def plot_m1graph(graph, plot_xy_fcn, mode="", edge_styles=None, node_style=None):
    """
    plot M1 graph
    """
    if edge_styles is None:
        edge_styles = ["b-", "r-", "g-"]

    if node_style is None:
        node_style = "k."

    if mode=="" or mode=="parents":
        for node in graph.nodes:
            if node.right_parent is not None:
                plot_xy_fcn([node.right_parent.index, node.index], [node.right_parent.depth, node.depth], edge_styles[0])
            if node.left_parent is not None:
                plot_xy_fcn([node.left_parent.index, node.index], [node.left_parent.depth, node.depth], edge_styles[1])
            plot_xy_fcn([node.index], [node.depth], node_style)
    elif mode=="children":
        for node in graph.nodes:
            for child in node.children:
                plot_xy_fcn([node.index, child.index], [node.depth, child.depth], edge_styles[node.index % len(edge_styles)])
            plot_xy_fcn([node.index], [node.depth], node_style)
    elif mode=="chain":
        for node in graph.nodes:
            if node.previous is not None:
                plot_xy_fcn([node.previous.index, node.index], [node.previous.depth, node.depth], edge_styles[1])
            plot_xy_fcn([node.index], [node.depth], node_style)
    else:
        assert False, "unexpected plot mode"


if __name__ == "__main__":
    test_m1graph(True)

