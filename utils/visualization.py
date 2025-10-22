from collections import namedtuple

import cv2
import numpy as np
import torch
from kornia.color import rgb_to_grayscale
from pygraphviz import AGraph
from skimage.metrics import structural_similarity as compare_ssim
from torch.autograd import Variable

Node = namedtuple("Node", ("name", "inputs", "attr", "op"))

# Saved attrs for grad_fn (incl. saved variables) begin with `._saved_*`
SAVED_PREFIX = "_saved_"


def get_fn_name(fn, show_attrs, max_attr_chars):
    name = str(type(fn).__name__)
    if not show_attrs:
        return name
    attrs = dict()
    for attr in dir(fn):
        if not attr.startswith(SAVED_PREFIX):
            continue
        val = getattr(fn, attr)
        attr = attr[len(SAVED_PREFIX) :]
        if torch.is_tensor(val):
            attrs[attr] = "[saved tensor]"
        elif isinstance(val, tuple) and any(torch.is_tensor(t) for t in val):
            attrs[attr] = "[saved tensors]"
        else:
            attrs[attr] = str(val)
    if not attrs:
        return name
    max_attr_chars = max(max_attr_chars, 3)
    col1width = max(len(k) for k in attrs.keys())
    col2width = min(max(len(str(v)) for v in attrs.values()), max_attr_chars)
    sep = "-" * max(col1width + col2width + 2, len(name))
    attrstr = "%-" + str(col1width) + "s: %" + str(col2width) + "s"

    def truncate(s):
        return s[: col2width - 3] + "..." if len(s) > col2width else s

    params = "\n".join(attrstr % (k, truncate(str(v))) for (k, v) in attrs.items())
    return name + "\n" + sep + "\n" + params


default_theme = {
    "default": {
        "style": "filled",
        "shape": "box",
        "align": "left",
        "fontsize": "10",
        "ranksep": "0.1",
        "height": "0.2",
        "fontname": "monospace",
        "penwidth": 1.5,
    },
    "is_tensor": {
        "color": "#000000",
        "fillcolor": "#ffffff",
    },
    "grad_accumulator": {
        "color": "#000000",
        "fillcolor": "#ffffff",
    },
    "fn": {
        "color": "#000000",
        "fillcolor": "#ffffff",
    },
    "is_var": {
        "color": "#000000",
        "fillcolor": "#ffffff",
    },
    "is_view": {
        "color": "#000000",
        "fillcolor": "#ffffff",
    },
}


def make_dot(
    var,
    params=None,
    show_attrs=False,
    show_saved=False,
    max_attr_chars=50,
    theme=None,
):
    """Produces Graphviz representation of PyTorch autograd graph.

    If a node represents a backward function, it is gray. Otherwise, the node
    represents a tensor and is either blue, orange, or green:
        - Blue: reachable leaf tensors that requires grad (tensors whose `.grad`
            fields will be populated during `.backward()`)
        - Orange: saved tensors of custom autograd functions as well as those
            saved by built-in backward nodes
        - Green: tensor passed in as outputs
        - Dark green: if any output is a view, we represent its base tensor with
            a dark green node.

    Args:
        var: output tensor
        params: dict of (name, tensor) to add names to node that requires grad
        show_attrs: whether to display non-tensor attributes of backward nodes
            (Requires PyTorch version >= 1.9)
        show_saved: whether to display saved tensor nodes that are not by custom
            autograd functions. Saved tensor nodes for custom functions, if
            present, are always displayed. (Requires PyTorch version >= 1.9)
        max_attr_chars: if show_attrs is `True`, sets max number of characters
            to display for any given attribute.
    """

    if params is not None:
        assert all(isinstance(p, Variable) for p in params.values())
        param_map = {id(v): k for k, v in params.items()}
    else:
        param_map = {}

    if theme is None:
        theme = default_theme
    else:
        for key in default_theme:
            if key not in list(theme):
                theme[key] = default_theme[key]
            else:
                for bkey in list(theme[key]):
                    if bkey not in theme[key][bkey]:
                        theme[key][bkey] = default_theme[key][bkey]

    node_attr = theme["default"]

    dot = AGraph()
    dot.node_attr.update(**node_attr)
    seen = set()

    def size_to_str(size):
        return "(" + (", ").join(["%d" % v for v in size]) + ")"

    def get_var_name(var, name=None):
        if not name:
            name = param_map[id(var)] if id(var) in param_map else ""
        return "%s\n %s" % (name, size_to_str(var.size()))

    def add_nodes(fn):
        assert not torch.is_tensor(fn)
        if fn in seen:
            return
        seen.add(fn)

        if show_saved:
            for attr in dir(fn):
                if not attr.startswith(SAVED_PREFIX):
                    continue
                val = getattr(fn, attr)
                seen.add(val)
                attr = attr[len(SAVED_PREFIX) :]
                if torch.is_tensor(val):
                    dot.add_edge(str(id(fn)), str(id(val)), dir="none")
                    dot.add_node(
                        str(id(val)),
                        label=get_var_name(val, attr),
                        **theme["is_tensor"],
                    )
                if isinstance(val, tuple):
                    for i, t in enumerate(val):
                        if torch.is_tensor(t):
                            name = attr + "[%s]" % str(i)
                            dot.add_edge(str(id(fn)), str(id(t)), dir="none")
                            dot.add_node(
                                str(id(t)),
                                label=get_var_name(t, name),
                                **theme["is_tensor"],
                            )

        if hasattr(fn, "variable"):
            # if grad_accumulator, add the node for `.variable`
            var = fn.variable
            seen.add(var)
            dot.add_node(
                str(id(var)), label=get_var_name(var), **theme["grad_accumulator"]
            )
            dot.add_edge(str(id(var)), str(id(fn)))

        # add the node for this grad_fn
        dot.add_node(
            str(id(fn)),
            label=get_fn_name(fn, show_attrs, max_attr_chars),
            **theme["fn"],
        )

        # recurse
        if hasattr(fn, "next_functions"):
            for u in fn.next_functions:
                if u[0] is not None:
                    dot.add_edge(str(id(u[0])), str(id(fn)))
                    add_nodes(u[0])

        # note: this used to show .saved_tensors in pytorch0.2, but stopped
        # working* as it was moved to ATen and Variable-Tensor merged
        # also note that this still works for custom autograd functions
        if hasattr(fn, "saved_tensors"):
            for t in fn.saved_tensors:
                seen.add(t)
                dot.add_edge(str(id(t)), str(id(fn)), dir="none")
                dot.add_node(str(id(t)), label=get_var_name(t), **theme["is_tensor"])

    def add_base_tensor(var, attrs):
        if var in seen:
            return
        seen.add(var)
        dot.add_node(str(id(var)), label=get_var_name(var), **attrs)
        if var.grad_fn:
            add_nodes(var.grad_fn)
            dot.add_edge(str(id(var.grad_fn)), str(id(var)))
        if var._is_view():
            add_base_tensor(var._base, theme["is_view"])
            dot.add_edge(str(id(var._base)), str(id(var)), style="dotted")

    # handle multiple outputs
    if isinstance(var, tuple):
        for v in var:
            add_base_tensor(v, theme["is_var"])
    else:
        add_base_tensor(var, theme["is_var"])

    # resize_graph(dot)

    return dot


def resize_graph(dot, size_per_element=0.15, min_size=12):
    """Resize the graph according to how much content it contains.

    Modify the graph in place.
    """
    # Get the approximate number of nodes and edges
    num_rows = len(dot.body)
    content_size = num_rows * size_per_element
    size = max(min_size, content_size)
    size_str = str(size) + "," + str(size)
    dot.graph_attr.update(size=size_str)


def diff(img1: torch.Tensor, img2: torch.Tensor, img3: torch.Tensor = None):
    img1 = (rgb_to_grayscale(img1).numpy(force=True) * 255).astype(np.uint8)
    img2 = (rgb_to_grayscale(img2).numpy(force=True) * 255).astype(np.uint8)

    (score, diff) = compare_ssim(img1[0], img2[0], full=True)
    diff = (diff * 255).astype("uint8")

    if img3 is not None:
        img3 = (rgb_to_grayscale(img3).numpy(force=True) * 255).astype(np.uint8)
        diff += (compare_ssim(img1[0], img2[0], full=True)[1] * 255).astype("uint8")
        diff = np.where(diff > 255, 255, diff)
    return (
        (
            torch.from_numpy(
                cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
            )
            / 255
        )
        .unsqueeze(0)
        .expand(3, -1, -1)
    )
