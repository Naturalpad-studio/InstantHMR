#!/usr/bin/env python3
"""Convert the released ONNX graphs to Core ML programs (.mlpackage), for the GPU and Neural Engine of Apple devices.

network  (instanthmr-<size>.onnx): image (S x S RGB pixels, 0-255), cliff_cond (1, 3)
                   -> mhr_params (1, 204), shape_params (1, 45), cam_trans (1, 3),
                      joints_2d (1, 70, 2) in [-1, 1] over the crop
fit      (instanthmr-<size>-fit<1|2>.onnx): image (and image_2, the second crop of a fit2 graph), cliff_cond (N, 3),
                   crop_box (N, 4), cam (1, 3) -> the same four outputs, joints_2d in pixels
body     (mhr-body.onnx): mhr_params (1, 204), shape_params (1, 45) -> joints_3d (1, 70, 3), vertices (1, 18439, 3)

The graphs are read through onnx2torch and traced, so no checkpoint or training code is needed. Every program takes
one person per call and runs in fp16. The images are Core ML image inputs: pass each crop as a pixel buffer, the
ImageNet normalisation is inside the program. --check compares the program with onnxruntime on photos of a person.

    pip install coremltools onnx2torch torch
    python tools/export_coreml.py --model medium --fit 1
    python tools/export_coreml.py --body
    python tools/export_coreml.py --model medium --fit 1 --check photo.jpg --box 290 40 520 400
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from instanthmr.models import BODY, DEFAULT_FIT, DEFAULT_MODEL, MODELS, resolve_body, resolve_model  # noqa: E402

OUTPUTS = ["mhr_params", "shape_params", "cam_trans", "joints_2d"]
NON_COMMERCIAL = ("nano", "tiny", "small", "medium")
# Core ML fuses x * (1 + erf(x / sqrt(2))) / 2 into one GELU operation, which the Neural Engine evaluates less
# precisely than the erf it replaces: left unfused, the worst 3D error against onnxruntime drops from 15 to 4 mm.
SKIPPED_PASSES = {"common::fuse_gelu_exact"}


def load_graph(path: Path) -> onnx.ModelProto:
    """The ONNX model as onnx2torch can read it: float32 throughout (Core ML lowers the program to fp16 itself)."""
    model = onnx.load(str(path))
    graph = model.graph
    half, single = onnx.TensorProto.FLOAT16, onnx.TensorProto.FLOAT
    for tensor in graph.initializer:
        if tensor.data_type == half:
            tensor.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tensor).astype(np.float32), tensor.name))
    nodes = []
    for node in graph.node:
        while node.input and not node.input[-1]:        # ONNX allows omitted trailing inputs; onnx2torch does not
            node.input.pop()
        for attr in node.attribute:
            if node.op_type == "Cast" and attr.name == "to" and attr.i == half:
                attr.i = single
            if node.op_type == "Constant" and attr.name == "value" and attr.t.data_type == half:
                attr.t.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(attr.t).astype(np.float32)))
        if node.op_type in ("LessOrEqual", "GreaterOrEqual"):      # not in onnx2torch: not(a > b), not(a < b)
            strict = node.output[0] + "_strict"
            nodes.append(helper.make_node("Greater" if node.op_type == "LessOrEqual" else "Less", node.input, [strict],
                                          name=node.name + "_strict"))
            node = helper.make_node("Not", [strict], node.output, name=node.name)
        nodes.append(node)
    del graph.node[:], graph.value_info[:]
    graph.node.extend(nodes)
    split_heads_in_4d(graph)
    return model


def split_heads_in_4d(graph: onnx.GraphProto) -> int:
    """The fit graphs split the attention heads as Reshape (S, N*H, D) -> Transpose (1, 0, 2) -> Reshape (N, H, S, D).
    With one crop (N = 1) the Neural Engine returns wrong values for that chain in the cross-attention (a 3D error of
    400 mm against onnxruntime; the GPU and CPU are right). The same split as Reshape (S, N, H, D) ->
    Transpose (1, 2, 0, 3) runs correctly everywhere. Returns the number of chains rewritten."""
    constants = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    readers = {}
    for node in graph.node:
        for name in node.input:
            readers.setdefault(name, []).append(node)

    def only_reader(node, op_type):
        nodes = readers.get(node.output[0], [])
        return nodes[0] if len(nodes) == 1 and nodes[0].op_type == op_type else None

    replaced, dropped = {}, set()
    for first in graph.node:
        transpose = only_reader(first, "Transpose") if first.op_type == "Reshape" else None
        last = only_reader(transpose, "Reshape") if transpose is not None else None
        if last is None or first.input[1] not in constants or last.input[1] not in constants:
            continue
        split, to = constants[first.input[1]].tolist(), constants[last.input[1]].tolist()
        perm = [list(a.ints) for a in transpose.attribute if a.name == "perm"]
        if perm != [[1, 0, 2]] or len(split) != 3 or len(to) != 4:
            continue
        s, nh, d = split
        if to[0] * to[1] != nh or to[2:] != [s, d]:
            continue
        shape = first.output[0] + "_shape"
        graph.initializer.append(numpy_helper.from_array(np.array([s, to[0], to[1], d], np.int64), shape))
        replaced[id(first)] = [helper.make_node("Reshape", [first.input[0], shape], [first.output[0]], name=first.name),
                               helper.make_node("Transpose", [first.output[0]], [last.output[0]], name=transpose.name,
                                                perm=[1, 2, 0, 3])]
        dropped.update((id(transpose), id(last)))
    nodes = [n for node in graph.node if id(node) not in dropped for n in replaced.get(id(node), [node])]
    del graph.node[:]
    graph.node.extend(nodes)
    return len(replaced)


def to_torch(model: onnx.ModelProto) -> torch.nn.Module:
    import onnx2torch
    from onnx2torch.node_converters.comparisons import _TORCH_FUNCTION_FROM_ONNX_TYPE
    from onnx2torch.node_converters.min_max import OnnxMinMax

    # coremltools reads torch.lt / torch.gt, not the torch.less / torch.greater aliases onnx2torch emits.
    _TORCH_FUNCTION_FROM_ONNX_TYPE.update(Less=torch.lt, Greater=torch.gt)

    def pairwise(self, x, y):   # every Min / Max of these graphs has two operands; skips an unsupported broadcast_to
        return (torch.minimum if self._operator is torch.amin else torch.maximum)(x, y)

    OnnxMinMax.apply_reduction = pairwise
    return onnx2torch.convert(model).eval()


class Network(torch.nn.Module):
    """A network graph on one crop given as 0-255 RGB pixels."""

    def __init__(self, net):
        super().__init__()
        self.net = net
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255.0)
        self.register_buffer("istd", 1.0 / (torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255.0))

    def forward(self, image, cliff_cond):
        return tuple(self.net((image - self.mean) * self.istd, cliff_cond))


class Fit(torch.nn.Module):
    """A fit graph on its 1 or 2 crops, each a Core ML image (NCHW; the graph itself takes NHWC and normalises)."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, *inputs):
        *images, cliff_cond, crop_box, cam = inputs
        return tuple(self.net(torch.cat(images, 0).permute(0, 2, 3, 1), cliff_cond, crop_box, cam))


def convert(module, inputs: dict, images: int, outputs: list, path: Path, description: str, licence: str,
            target: str, fp32: bool) -> None:
    import coremltools as ct

    with torch.no_grad():
        traced = torch.jit.trace(module, tuple(inputs.values()), check_trace=False, strict=False)
    specs = [ct.ImageType(name=k, shape=v.shape, color_layout=ct.colorlayout.RGB) if i < images else
             ct.TensorType(name=k, shape=v.shape, dtype=np.float32) for i, (k, v) in enumerate(inputs.items())]
    passes = ct.PassPipeline.DEFAULT
    passes.remove_passes(SKIPPED_PASSES)
    program = ct.convert(traced, inputs=specs, outputs=[ct.TensorType(name=n, dtype=np.float32) for n in outputs],
                         minimum_deployment_target=getattr(ct.target, target), convert_to="mlprogram",
                         compute_precision=ct.precision.FLOAT32 if fp32 else ct.precision.FLOAT16,
                         pass_pipeline=passes, skip_model_load=True)
    program.short_description, program.license = description, licence
    path.parent.mkdir(parents=True, exist_ok=True)
    program.save(str(path))
    size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    print(f"wrote {path} ({size / 1e6:.1f} MB, {'fp32' if fp32 else 'fp16'})")


def export_body(source: Path, path: Path, target: str, fp32: bool) -> None:
    inputs = {"mhr_params": torch.randn(1, 204) * 0.1, "shape_params": torch.zeros(1, 45)}
    convert(to_torch(load_graph(source)), inputs, 0, ["joints_3d", "vertices"], path,
            "MHR body: 70 keypoints and the 18,439-vertex mesh", "SAM License", target, fp32)


def export_model(source: Path, path: Path, target: str, fp32: bool) -> None:
    model = load_graph(source)
    meta = {p.key: p.value for p in model.metadata_props}
    size, crops = int(meta.get("image_size", 288)), int(meta.get("crops", 0))
    name = source.stem.removeprefix("instanthmr-")
    licence = "SAM License" + (", non-commercial use only" if name.split("-fit")[0] in NON_COMMERCIAL else "")
    if not crops:
        inputs = {"image": torch.rand(1, 3, size, size) * 255, "cliff_cond": torch.tensor([[0.0, 0.0, 0.55]])}
        convert(Network(to_torch(model)).eval(), inputs, 1, OUTPUTS, path, f"InstantHMR {name}, one person", licence,
                target, fp32)
        return
    model.graph.input[0].type.tensor_type.elem_type = onnx.TensorProto.FLOAT    # image: uint8 in the ONNX graph
    scales = [float(v) for v in meta["crop_scales"].split(",")]
    side = torch.tensor([600.0 * 1.2 * s for s in scales])                # a person ~600 px tall in a 1280 x 720 frame
    inputs = {k: torch.rand(1, 3, size, size) * 255 for k in ("image", "image_2")[:crops]}
    inputs["cliff_cond"] = torch.stack([torch.zeros(crops), torch.zeros(crops), side / 1.2 / 1100.0], 1)
    inputs["crop_box"] = torch.stack([640 - side / 2, 360 - side / 2, side, side], 1)
    inputs["cam"] = torch.tensor([[1100.0, 640.0, 360.0]])
    convert(Fit(to_torch(model)).eval(), inputs, crops, OUTPUTS, path,
            f"InstantHMR {name}, one person, kinematic fit on {crops} crop{'s' if crops > 1 else ''}", licence,
            target, fp32)


def crops_of(hmr, rgb: np.ndarray, box: np.ndarray):
    """One person box as the ONNX graph and as the Core ML program take it, and crop 0's pixel square."""
    from PIL import Image

    from instanthmr.inference import DETECTOR_TO_GT_BOX, _normalise

    h, w = rgb.shape[:2]
    f = hmr.focal_px(h, w)
    if hmr.n_crops:
        c, half = (box[:2] + box[2:]) / 2, (box[2:] - box[:2]) * DETECTOR_TO_GT_BOX / 2
        box = np.concatenate([c - half, c + half])
    crops, cliffs, squares = zip(*(hmr._crop(rgb, box, s, f) for s in hmr.scales))
    cliff = np.stack(cliffs)
    images = {name: Image.fromarray(crop) for name, crop in zip(("image", "image_2"), crops)}
    if not hmr.n_crops:
        return {"image": _normalise(crops[0])[None], "cliff_cond": cliff}, dict(images, cliff_cond=cliff), squares[0]
    fit = {"cliff_cond": cliff, "crop_box": np.asarray(squares, np.float32),
           "cam": np.array([[f, w / 2.0, h / 2.0]], np.float32)}
    return dict(fit, image=np.stack(crops)), dict(images, **fit), squares[0]


def check(source: Path, package: Path, images: list, box) -> None:
    """Compare the program with onnxruntime (CPU) on the person of each image, on every compute unit: the 2D
    keypoints in pixels of the frame, the camera translation, and the 3D keypoints and mesh the pose decodes to."""
    import coremltools as ct
    import cv2

    from instanthmr.inference import InstantHMR

    hmr = InstantHMR(source, device="cpu")
    inputs = []
    for path in images:
        bgr = cv2.imread(str(path))
        if bgr is None:
            sys.exit(f"cannot read image {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        inputs.append(crops_of(hmr, rgb, np.asarray(box if box else (0, 0, w, h), np.float32)))

    def decode(out, square):
        joints_3d, vertices = hmr.body.run(["joints_3d", "vertices"], {"mhr_params": out["mhr_params"],
                                                                        "shape_params": out["shape_params"]})
        joints_2d = out["joints_2d"][0]
        if not hmr.n_crops:                                # [-1, 1] over the crop -> pixels
            joints_2d = (joints_2d + 1.0) * 0.5 * np.asarray(square[2:]) + np.asarray(square[:2])
        return joints_2d, out["cam_trans"][0] * 1000.0, joints_3d[0] * 1000.0, vertices[0] * 1000.0

    want = [decode(dict(zip(OUTPUTS, hmr.network.run(OUTPUTS, feeds))), square) for feeds, _, square in inputs]
    print(f"{package.name} against onnxruntime on {len(inputs)} image(s), mean (worst):")
    print(f"{'':16}{'2D (px)':>16}{'translation (mm)':>20}{'3D keypoints (mm)':>20}{'mesh (mm)':>16}")
    for label, units in (("CPU", "CPU_ONLY"), ("GPU", "CPU_AND_GPU"), ("Neural Engine", "CPU_AND_NE")):
        program = ct.models.MLModel(str(package), compute_units=getattr(ct.ComputeUnit, units))
        rows = []
        for (_, feeds, square), ref in zip(inputs, want):
            got = decode(program.predict(feeds), square)
            rows.append([float(np.linalg.norm(a - b, axis=-1).mean()) for a, b in zip(got, ref)])
        rows = np.asarray(rows)
        print(f"{label:16}" + "".join(f"{f'{m:.2f} ({x:.2f})':>{n}}" for m, x, n in
                                       zip(rows.mean(0), rows.max(0), (16, 20, 20, 16))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=DEFAULT_MODEL,
                    help=f"{', '.join(MODELS)}, or a path to an .onnx file (default: {DEFAULT_MODEL})")
    ap.add_argument("--fit", type=int, default=DEFAULT_FIT, choices=(0, 1, 2),
                    help="kinematic fit on 1 or 2 crops per person, 0 for the network alone (default: "
                         f"{DEFAULT_FIT}; ignored for an .onnx path)")
    ap.add_argument("--body", action="store_true",
                    help="convert the MHR body graph instead (the one next to a local --model, else downloaded)")
    ap.add_argument("--output", type=Path, default=Path("models/coreml"), help="directory for the .mlpackage")
    ap.add_argument("--target", default="iOS17", help="minimum deployment target (default: iOS17, i.e. macOS 14)")
    ap.add_argument("--fp32", action="store_true",
                    help="float32 instead of float16: more accurate on the CPU, but not for the Neural Engine")
    ap.add_argument("--check", type=Path, nargs="+", metavar="IMAGE",
                    help="after converting, compare the program with onnxruntime on these photos of one person (macOS)")
    ap.add_argument("--box", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"),
                    help="with --check: the person box in the image (default: the whole image)")
    args = ap.parse_args()

    if args.body:
        package = args.output / f"{Path(BODY).stem}.mlpackage"
        export_body(resolve_body(Path(args.model)), package, args.target, args.fp32)
        return
    source = resolve_model(args.model, args.fit)
    package = args.output / f"{source.stem}.mlpackage"
    export_model(source, package, args.target, args.fp32)
    if args.check:
        check(source, package, args.check, args.box)


if __name__ == "__main__":
    main()
